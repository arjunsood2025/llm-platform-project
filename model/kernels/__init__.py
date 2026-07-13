"""Custom kernels with eager-PyTorch fallbacks.

`rmsnorm` and `fused_cross_entropy` dispatch to the Triton implementations on
CUDA tensors when Triton is importable; otherwise (CPU, Windows dev boxes,
missing Triton) they fall back to reference PyTorch, so the whole repo stays
runnable and testable anywhere. Correctness tests compare the two paths.
"""
from __future__ import annotations

import importlib.util

import torch
import torch.nn.functional as F

TRITON_AVAILABLE = importlib.util.find_spec("triton") is not None


def rmsnorm_ref(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Reference RMSNorm: normalize in fp32, scale, cast back."""
    dtype = x.dtype
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return (x * weight.float()).to(dtype)


def cross_entropy_ref(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Reference CE in fp32 with ignore_index=-100, mean over valid rows."""
    return F.cross_entropy(logits.float(), targets, ignore_index=-100)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    if TRITON_AVAILABLE and x.is_cuda:
        from model.kernels.fused_rmsnorm import fused_rmsnorm

        return fused_rmsnorm(x, weight, eps)
    return rmsnorm_ref(x, weight, eps)


def fused_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    if TRITON_AVAILABLE and logits.is_cuda:
        from model.kernels.fused_cross_entropy import fused_cross_entropy as fce

        return fce(logits, targets)
    return cross_entropy_ref(logits, targets)
