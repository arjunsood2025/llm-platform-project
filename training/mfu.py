"""Model FLOPs Utilization.

MFU = achieved FLOPs/sec ÷ peak FLOPs/sec of the hardware. FLOPs per token for
fwd+bwd follow the PaLM appendix accounting: 6N for the parameter matmuls plus
12·L·d·T for attention scores/values (T = sequence length). This is the number
frontier labs quote — it measures how close the training loop runs to the
GPU's theoretical ceiling, independent of batch size tricks.
"""
from __future__ import annotations

from model.config import ModelConfig

PEAK_FLOPS = {
    # bf16 dense (no sparsity), per GPU
    "a100": 312e12,
    "h100": 989e12,
    "4090": 165e12,
    "l4": 121e12,
}


def flops_per_token(cfg: ModelConfig, seq_len: int) -> float:
    return 6 * cfg.n_params() + 12 * cfg.n_layers * cfg.d_model * seq_len


def mfu(cfg: ModelConfig, seq_len: int, tokens_per_sec_per_gpu: float, gpu: str = "a100") -> float:
    return flops_per_token(cfg, seq_len) * tokens_per_sec_per_gpu / PEAK_FLOPS[gpu]
