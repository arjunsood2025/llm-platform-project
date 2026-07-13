"""Shared benchmark plumbing: model/engine construction + workload synthesis."""
from __future__ import annotations

import argparse

import numpy as np
import torch

from inference.engine import EngineConfig, LLMEngine
from model.config import PRESETS
from model.transformer import Transformer
from tokenizer.bpe import BPETokenizer
from training.checkpoint import load_checkpoint


def add_common_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--model", default="125m")
    ap.add_argument("--checkpoint", default=None, help="omit => random weights (timing only)")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--num-blocks", type=int, default=4096)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--max-seqs", type=int, default=128)
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--seed", type=int, default=0)


def build_model(args) -> Transformer:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    torch.manual_seed(args.seed)
    model = Transformer(PRESETS[args.model]).to(device=device, dtype=dtype).eval()
    if args.checkpoint:
        load_checkpoint(args.checkpoint, model, restore_rng=False, map_location=device)
    if args.int8:
        from inference.engine.quantize import quantize_model

        quantize_model(model)
    return model


def build_engine(args, model: Transformer, max_seqs: int | None = None) -> LLMEngine:
    dtype = next(model.parameters()).dtype if not args.int8 else (
        torch.bfloat16 if torch.cuda.is_available() else torch.float32)
    tok = BPETokenizer.load(args.tokenizer) if args.tokenizer else None
    return LLMEngine(model, EngineConfig(
        num_blocks=args.num_blocks, block_size=args.block_size,
        max_seqs=max_seqs or args.max_seqs, max_batch_tokens=8192, dtype=dtype,
    ), tokenizer=tok)


def synth_prompts(n: int, vocab_size: int, prompt_len: int, seed: int = 0,
                  jitter: float = 0.3) -> list[list[int]]:
    """Random-token prompts with +/- jitter around prompt_len (realistic mix)."""
    rng = np.random.default_rng(seed)
    lens = rng.integers(int(prompt_len * (1 - jitter)), int(prompt_len * (1 + jitter)) + 1, n)
    return [rng.integers(0, vocab_size, size=int(l)).tolist() for l in lens]


def percentiles(xs: list[float]) -> dict[str, float]:
    a = np.array(xs)
    return {"p50": float(np.percentile(a, 50)), "p90": float(np.percentile(a, 90)),
            "p99": float(np.percentile(a, 99)), "mean": float(a.mean())}
