"""Fused cross-entropy in Triton.

Why fuse: with a 32k vocab, `F.cross_entropy` materializes log-softmax — a
second (B*T, V) fp32 tensor — before reducing. At B*T=524k rows that's ~64 GB
of extra HBM traffic per step. This kernel streams each row once with an
online logsumexp (never materializing probabilities), stores only the scalar
loss + lse per row, and the backward recomputes softmax from (logits, lse) on
the fly while writing dlogits.

Supports ignore_index=-100 (masked SFT prompt tokens): those rows contribute
zero loss and zero grad; the mean is over valid rows only.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

IGNORE_INDEX = -100


@triton.jit
def _ce_fwd(LOGITS, TARGETS, LOSS, LSE, V, stride, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    tgt = tl.load(TARGETS + row)
    base = LOGITS + row * stride

    m = -float("inf")
    s = 0.0
    for off in range(0, V, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        x = tl.load(base + cols, mask=cols < V, other=-float("inf")).to(tl.float32)
        blk_max = tl.max(x, axis=0)
        m_new = tl.maximum(m, blk_max)
        s = s * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
        m = m_new
    lse = m + tl.log(s)
    tl.store(LSE + row, lse)

    if tgt == -100:
        tl.store(LOSS + row, 0.0)
    else:
        tgt_logit = tl.load(base + tgt).to(tl.float32)
        tl.store(LOSS + row, lse - tgt_logit)


@triton.jit
def _ce_bwd(LOGITS, TARGETS, LSE, DLOGITS, dloss, V, stride, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    tgt = tl.load(TARGETS + row)
    lse = tl.load(LSE + row)
    base = LOGITS + row * stride
    dbase = DLOGITS + row * stride
    for off in range(0, V, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < V
        x = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
        p = tl.exp(x - lse)
        g = tl.where(cols == tgt, p - 1.0, p) * dloss
        g = tl.where(tgt == -100, 0.0, g)  # ignored rows: zero grad
        tl.store(dbase + cols, g.to(DLOGITS.dtype.element_ty), mask=mask)


class _FusedCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: torch.Tensor, targets: torch.Tensor):
        assert logits.ndim == 2
        logits = logits.contiguous()
        M, V = logits.shape
        loss = torch.empty(M, device=logits.device, dtype=torch.float32)
        lse = torch.empty(M, device=logits.device, dtype=torch.float32)
        BLOCK = min(triton.next_power_of_2(V), 4096)
        _ce_fwd[(M,)](logits, targets, loss, lse, V, logits.stride(0), BLOCK=BLOCK)
        n_valid = int((targets != IGNORE_INDEX).sum())
        ctx.save_for_backward(logits, targets, lse)
        ctx.n_valid = max(n_valid, 1)
        return loss.sum() / max(n_valid, 1)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        logits, targets, lse = ctx.saved_tensors
        M, V = logits.shape
        dlogits = torch.empty_like(logits)
        dloss = float(grad_out) / ctx.n_valid
        BLOCK = min(triton.next_power_of_2(V), 4096)
        _ce_bwd[(M,)](logits, targets, lse, dlogits, dloss, V, logits.stride(0), BLOCK=BLOCK)
        return dlogits, None


def fused_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return _FusedCE.apply(logits, targets)
