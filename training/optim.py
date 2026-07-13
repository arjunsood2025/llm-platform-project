"""Optimizer construction and LR schedule.

Weight-decay hygiene: decay only the 2D matmul weights. Norm gains and the
(tied) embedding table get no decay — decaying a normalization gain fights the
normalization itself, and decaying embeddings pulls rare-token vectors toward
zero between their infrequent updates.
"""
from __future__ import annotations

import math

import torch


def build_optimizer(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
    fused_ok: bool = True,
) -> torch.optim.AdamW:
    decay, no_decay = [], []
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:  # tied weights appear twice
            continue
        seen.add(id(p))
        # Embeddings are 2D but must not decay; identify by module name.
        if p.ndim >= 2 and "tok_emb" not in name:
            decay.append(p)
        else:
            no_decay.append(p)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    use_fused = fused_ok and torch.cuda.is_available()
    return torch.optim.AdamW(groups, lr=lr, betas=betas, fused=use_fused)


def lr_at(step: int, max_lr: float, warmup: int, total: int, min_lr_ratio: float = 0.1) -> float:
    """Linear warmup then cosine decay to min_lr_ratio * max_lr."""
    if step < warmup:
        return max_lr * (step + 1) / warmup
    if step >= total:
        return max_lr * min_lr_ratio
    progress = (step - warmup) / max(total - warmup, 1)
    cos = 0.5 * (1 + math.cos(math.pi * progress))
    return max_lr * (min_lr_ratio + (1 - min_lr_ratio) * cos)


def set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for g in optimizer.param_groups:
        g["lr"] = lr
