"""Speculative decoding benchmark: 125M target + 10M draft.

Corrected version of GUIDE §6.4-4E's snippet. The draft is the scaling-grid 10M
checkpoint (trained on FineWeb with the SAME tok32k tokenizer / 32768 vocab as
the target) — NOT the TinyStories `debug` model, which has an 8192 vocab and
therefore cannot share the target's vocabulary (speculative decoding requires
draft and target to agree token-for-token).

Reports, per proposal length k: draft-token acceptance rate and
tokens/target-forward (the decode-speedup proxy — how many output tokens the
engine gets per expensive 125M forward pass; >1 means fewer big-model reads
than plain autoregressive decoding).

    python spec_bench.py
"""
import statistics as st
import time

import torch

from inference.engine.speculative import speculative_generate
from model.config import PRESETS
from model.transformer import Transformer
from tokenizer.bpe import BPETokenizer
from training.checkpoint import load_checkpoint

dev = "cuda"
target = Transformer(PRESETS["125m"]).to(dev).eval()
draft = Transformer(PRESETS["10m"]).to(dev).eval()
load_checkpoint("checkpoints/125m_dpo/dpo_final.pt", target, restore_rng=False, map_location=dev)
load_checkpoint("checkpoints/grid/10m_120M/final.pt", draft, restore_rng=False, map_location=dev)
tok = BPETokenizer.load("tokenizer/tok32k.json")

prompts = [
    "The history of the Roman Empire is",
    "In machine learning, a neural network is a model that",
    "The best way to learn a new programming language is to",
    "Photosynthesis is the process by which plants",
]

for k in (2, 4, 8):
    accs, tpfs, walls = [], [], []
    for p in prompts:
        ids = tok.encode_ordinary(p)
        t0 = time.perf_counter()
        _, stats = speculative_generate(target, draft, ids, max_new_tokens=128, k=k)
        walls.append(time.perf_counter() - t0)
        accs.append(stats.acceptance_rate)
        tpfs.append(stats.tokens_per_target_forward)
    print(f"k={k}: acceptance={st.mean(accs):.0%}  "
          f"tokens/target_forward={st.mean(tpfs):.2f}  wall={st.mean(walls):.2f}s")
