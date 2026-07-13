"""Int8 weight-only quantization (per-output-channel, symmetric).

Weights are stored as int8 plus one fp16 scale per output channel:
    w_int8[o, i] = round(w[o, i] / scale[o]),  scale[o] = max|w[o, :]| / 127

Halves weight memory vs bf16 (4x vs fp32) and, since decode is weight-
bandwidth-bound, buys latency roughly proportional to the size cut. Compute
stays in the activation dtype: dequantize-then-matmul. Activations keep full
precision, so quality loss is small — the eval harness measures the exact
delta (perplexity + benchmark accuracy before/after).

`pack_int4`/`unpack_int4` implement the 2-per-byte packing used for an
optional int4 variant of the same scheme.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from model.transformer import Transformer


def quantize_tensor(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(out, in) fp weight -> (int8 weight, fp16 per-row scale)."""
    scale = w.abs().amax(dim=1).clamp(min=1e-8) / 127.0
    q = torch.round(w / scale[:, None]).clamp(-127, 127).to(torch.int8)
    return q, scale.to(torch.float16)


def dequantize_tensor(q: torch.Tensor, scale: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
    return q.to(dtype) * scale.to(dtype)[:, None]


def pack_int4(q: torch.Tensor) -> torch.Tensor:
    """int8 tensor holding values in [-8, 7] -> uint8, two nibbles per byte."""
    assert q.shape[-1] % 2 == 0
    u = (q + 8).to(torch.uint8)  # [-8,7] -> [0,15]
    return (u[..., 0::2] | (u[..., 1::2] << 4)).contiguous()


def unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    lo = (packed & 0x0F).to(torch.int8) - 8
    hi = (packed >> 4).to(torch.int8) - 8
    out = torch.stack([lo, hi], dim=-1)
    return out.reshape(*packed.shape[:-1], packed.shape[-1] * 2)


class QuantLinear(nn.Module):
    """Drop-in replacement for a bias-free nn.Linear with int8 weights."""

    def __init__(self, weight: torch.Tensor):
        super().__init__()
        q, scale = quantize_tensor(weight.detach().float())
        self.register_buffer("weight_q", q)
        self.register_buffer("scale", scale)
        self.out_features, self.in_features = weight.shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = dequantize_tensor(self.weight_q, self.scale, x.dtype)
        return x @ w.t()

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, int8"


def quantize_model(model: Transformer, quantize_head: bool = False) -> Transformer:
    """Swap every attention/MLP Linear for QuantLinear, in place. The (tied)
    embedding/lm_head stay fp by default — quantizing the tied matrix hits
    both input embeddings and output logits, the two most sensitive spots."""
    for blk in model.blocks:
        a, m = blk.attn, blk.mlp
        for parent, name in ((a, "wq"), (a, "wk"), (a, "wv"), (a, "wo")):
            setattr(parent, name, QuantLinear(getattr(parent, name).weight))
        for name in ("w_gate", "w_up", "w_down"):
            if hasattr(m, name):
                setattr(m, name, QuantLinear(getattr(m, name).weight))
    if quantize_head and not model.cfg.tie_weights:
        model.lm_head = QuantLinear(model.lm_head.weight)
    return model


def weight_bytes(model: nn.Module) -> int:
    total = 0
    seen: set[int] = set()  # tied embedding/lm_head share storage; count once
    for m in model.modules():
        if isinstance(m, QuantLinear):
            total += m.weight_q.numel() + m.scale.numel() * 2
        elif isinstance(m, (nn.Linear, nn.Embedding)):
            if m.weight.data_ptr() not in seen:
                seen.add(m.weight.data_ptr())
                total += m.weight.numel() * m.weight.element_size()
    return total
