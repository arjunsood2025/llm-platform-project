"""Held-out perplexity of a checkpoint over a shard directory.

    python -m evals.perplexity --checkpoint checkpoints/125m/final.pt --model 125m \
        --data data/shards/fineweb_val --batches 100
"""
from __future__ import annotations

import argparse
import math

import torch

from data.pipeline.dataset import PretrainDataset
from model.config import PRESETS
from model.transformer import Transformer
from training.checkpoint import load_checkpoint


@torch.inference_mode()
def perplexity(model: Transformer, ds: PretrainDataset, n_batches: int) -> float:
    device = next(model.parameters()).device
    total_nll, total_tok = 0.0, 0
    for _ in range(n_batches):
        x, y = ds.next_batch()
        x, y = x.to(device), y.to(device)
        _, loss = model(x, targets=y)
        total_nll += loss.item() * y.numel()
        total_tok += y.numel()
    return math.exp(total_nll / total_tok)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--model", default="125m")
    ap.add_argument("--data", required=True)
    ap.add_argument("--batches", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Transformer(PRESETS[args.model]).to(device).eval()
    load_checkpoint(args.checkpoint, model, restore_rng=False, map_location=device)
    cfg = PRESETS[args.model]
    ds = PretrainDataset(args.data, cfg.max_seq_len, args.batch_size, seed=0, device=device)
    ppl = perplexity(model, ds, args.batches)
    print(f"{args.checkpoint}: perplexity {ppl:.3f} over "
          f"{args.batches * args.batch_size * cfg.max_seq_len:,} tokens")


if __name__ == "__main__":
    main()
