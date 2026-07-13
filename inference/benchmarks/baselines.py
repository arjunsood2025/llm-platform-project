"""Baseline throughput for the comparison table.

  1. our own naive baseline: `Transformer.generate` with a contiguous,
     max_seq_len-preallocated KV cache and static batching (always available).
  2. HF `model.generate` on an equivalent GPT-NeoX config (needs transformers).
  3. vLLM (needs Linux + CUDA + vllm installed).

    python -m inference.benchmarks.baselines --model 125m --batch 32
"""
from __future__ import annotations

import argparse
import time

import torch

from inference.benchmarks.common import add_common_args, build_model, synth_prompts


def bench_naive_static(model, prompts: list[list[int]], gen_len: int) -> float:
    """Static batching with the training model's contiguous cache: pad to the
    longest prompt, run the whole batch to gen_len, no admission/eviction."""
    device = next(model.parameters()).device
    max_len = max(len(p) for p in prompts)
    # left-pad with 0 (attention still sees it; fine for a timing baseline)
    x = torch.zeros(len(prompts), max_len, dtype=torch.long, device=device)
    for i, p in enumerate(prompts):
        x[i, max_len - len(p):] = torch.tensor(p, device=device)
    t0 = time.perf_counter()
    out = model.generate(x, max_new_tokens=gen_len, temperature=1.0, top_k=50)
    dt = time.perf_counter() - t0
    return (out.shape[1] - max_len) * len(prompts) / dt


def bench_hf(model_name_or_cfg, prompts, gen_len) -> float | None:
    try:
        import transformers  # noqa: F401
    except ImportError:
        print("transformers not installed — skipping HF baseline")
        return None
    raise SystemExit(
        "HF baseline: load your converted checkpoint with GPTNeoXForCausalLM and "
        "call generate() with the same sampling params; see reports/REPORT.md for "
        "the conversion script sketch."
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--prompt-len", type=int, default=256)
    ap.add_argument("--gen-len", type=int, default=128)
    args = ap.parse_args()

    model = build_model(args)
    prompts = synth_prompts(args.batch, model.cfg.vocab_size, args.prompt_len, args.seed)
    tps = bench_naive_static(model, prompts, args.gen_len)
    print(f"naive static batching (contiguous KV): {tps:.1f} out tok/s at batch {args.batch}")
    print("run inference.benchmarks.bench_throughput with the same shape for the "
          "paged/continuous number; vLLM comparison requires Linux+CUDA (see README).")


if __name__ == "__main__":
    main()
