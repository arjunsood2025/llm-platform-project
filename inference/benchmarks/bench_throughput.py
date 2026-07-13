"""Offline throughput: tokens/sec at batch sizes 1/8/32/128, plus the
max-concurrency memory comparison vs a naive contiguous KV cache.

    python -m inference.benchmarks.bench_throughput --model 125m
"""
from __future__ import annotations

import argparse
import time

from inference.engine.sampler import SamplingParams
from inference.benchmarks.common import add_common_args, build_engine, build_model, synth_prompts


def run_batch(args, model, batch_size: int, prompt_len: int, gen_len: int) -> dict:
    engine = build_engine(args, model, max_seqs=batch_size)
    prompts = synth_prompts(batch_size, model.cfg.vocab_size, prompt_len, seed=args.seed)
    params = SamplingParams(max_tokens=gen_len, temperature=1.0, top_k=50)

    t0 = time.perf_counter()
    outs = engine.generate(prompts, params)
    dt = time.perf_counter() - t0
    out_tokens = sum(len(o.output_ids) for o in outs)
    total_tokens = out_tokens + sum(len(p) for p in prompts)
    return {
        "batch": batch_size,
        "output_tok_s": out_tokens / dt,
        "total_tok_s": total_tokens / dt,
        "seconds": dt,
        "preemptions": engine.scheduler.n_preemptions,
    }


def max_concurrency_table(args, model) -> None:
    """Paged vs naive contiguous KV: how many sequences fit in the same
    memory? Naive reserves max_model_len per sequence; paged reserves actual
    tokens rounded up to a block."""
    cfg = model.cfg
    kv_bytes_per_tok = 2 * cfg.n_layers * cfg.n_kv_heads * cfg.head_dim * 2  # k+v, bf16
    budget = args.num_blocks * args.block_size * kv_bytes_per_tok  # engine's pool
    avg_len = min(args.prompt_len + args.gen_len, cfg.max_seq_len)  # workload's actual mean
    naive = budget // (cfg.max_seq_len * kv_bytes_per_tok)
    paged = budget // (((avg_len + args.block_size - 1) // args.block_size)
                       * args.block_size * kv_bytes_per_tok)
    print(f"\nKV pool = {budget / 1e9:.2f} GB | avg seq {avg_len} tok, max_model_len {cfg.max_seq_len}")
    print(f"max concurrent sequences: naive contiguous = {naive}, paged = {paged} "
          f"({paged / max(naive, 1):.1f}x)")


def main() -> None:
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32, 128])
    ap.add_argument("--prompt-len", type=int, default=256)
    ap.add_argument("--gen-len", type=int, default=128)
    args = ap.parse_args()

    model = build_model(args)
    print(f"{'batch':>6} {'out tok/s':>12} {'total tok/s':>12} {'seconds':>9} {'preempt':>8}")
    for b in args.batch_sizes:
        r = run_batch(args, model, b, args.prompt_len, args.gen_len)
        print(f"{r['batch']:>6} {r['output_tok_s']:>12.1f} {r['total_tok_s']:>12.1f} "
              f"{r['seconds']:>9.2f} {r['preemptions']:>8}")
    max_concurrency_table(args, model)


if __name__ == "__main__":
    main()
