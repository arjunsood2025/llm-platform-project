"""Fused RMSNorm in Triton.

Eager PyTorch runs RMSNorm as ~5 separate CUDA kernels (square, mean, rsqrt,
mul, mul) with an intermediate fp32 round-trip through HBM each time. This
fuses the whole thing into one memory-bound pass: each program normalizes one
row, keeping the row resident in registers/SMEM.

Backward math (x_hat = x * rstd, dyw = dy * w):
    dx = rstd * dyw - x * rstd^3 / N * sum(dyw * x)
    dw = sum_rows(dy * x * rstd)
dx is computed in Triton (per-row, same fusion win); dw is a cross-row
reduction so we do it as one torch op — it's a single memory-bound matmul-like
reduction that PyTorch already does at peak bandwidth, and it avoids atomics.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_fwd(X, W, Y, RSTD, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / N + eps)
    tl.store(RSTD + row, rstd)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(Y + row * N + cols, (x * rstd * w).to(Y.dtype.element_ty), mask=mask)


@triton.jit
def _rmsnorm_bwd_dx(DY, X, W, RSTD, DX, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    dy = tl.load(DY + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(X + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(RSTD + row)
    dyw = dy * w
    c = tl.sum(dyw * x, axis=0) * rstd * rstd * rstd / N
    dx = dyw * rstd - x * c
    tl.store(DX + row * N + cols, dx.to(DX.dtype.element_ty), mask=mask)


class _FusedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float):
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1]).contiguous()
        M, N = x2d.shape
        y = torch.empty_like(x2d)
        rstd = torch.empty(M, device=x.device, dtype=torch.float32)
        BLOCK = triton.next_power_of_2(N)
        _rmsnorm_fwd[(M,)](x2d, weight, y, rstd, N, eps, BLOCK=BLOCK,
                           num_warps=min(max(BLOCK // 256, 1), 16))
        ctx.save_for_backward(x2d, weight, rstd)
        return y.reshape(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x2d, weight, rstd = ctx.saved_tensors
        M, N = x2d.shape
        dy2d = dy.reshape(M, N).contiguous()
        dx = torch.empty_like(x2d)
        BLOCK = triton.next_power_of_2(N)
        _rmsnorm_bwd_dx[(M,)](dy2d, x2d, weight, rstd, dx, N, BLOCK=BLOCK,
                              num_warps=min(max(BLOCK // 256, 1), 16))
        # dw: cross-row reduction, done in torch (see module docstring)
        dw = (dy2d.float() * x2d.float() * rstd[:, None]).sum(0).to(weight.dtype)
        return dx.reshape(dy.shape), dw, None


def fused_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return _FusedRMSNorm.apply(x, weight, eps)
