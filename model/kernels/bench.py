"""Microbenchmark: fused Triton kernels vs eager PyTorch (CUDA required).

    python -m model.kernels.bench --rows 16384 --dim 768 --vocab 32768
"""
from __future__ import annotations

import argparse

import torch

from model.kernels import cross_entropy_ref, rmsnorm_ref


def bench(fn, *args, iters: int = 200, warmup: int = 20) -> float:
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn(*args)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters  # ms


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=16384)
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--vocab", type=int, default=32768)
    args = ap.parse_args()

    assert torch.cuda.is_available(), "microbenchmark needs a GPU"
    from model.kernels.fused_cross_entropy import fused_cross_entropy
    from model.kernels.fused_rmsnorm import fused_rmsnorm

    dev = "cuda"
    x = torch.randn(args.rows, args.dim, device=dev, dtype=torch.bfloat16, requires_grad=True)
    w = torch.ones(args.dim, device=dev, dtype=torch.bfloat16, requires_grad=True)

    t_eager = bench(lambda: rmsnorm_ref(x, w).sum().backward(), )
    t_fused = bench(lambda: fused_rmsnorm(x, w).sum().backward(), )
    print(f"RMSNorm fwd+bwd ({args.rows}x{args.dim}): eager {t_eager:.3f} ms | "
          f"fused {t_fused:.3f} ms | {t_eager / t_fused:.2f}x")

    logits = torch.randn(args.rows, args.vocab, device=dev, dtype=torch.bfloat16, requires_grad=True)
    tgt = torch.randint(0, args.vocab, (args.rows,), device=dev)
    t_eager = bench(lambda: cross_entropy_ref(logits, tgt).backward())
    t_fused = bench(lambda: fused_cross_entropy(logits, tgt).backward())
    print(f"CrossEntropy fwd+bwd ({args.rows}x{args.vocab}): eager {t_eager:.3f} ms | "
          f"fused {t_fused:.3f} ms | {t_eager / t_fused:.2f}x")


if __name__ == "__main__":
    main()
