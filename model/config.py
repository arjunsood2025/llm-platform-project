"""Model configuration and size presets.

Preset names refer to approximate *non-embedding* parameter count; with a 32k
vocab the tied embedding adds vocab_size * d_model on top. Two kv-head groups
per 4 query heads (GQA 2:1 or 4:1) matches the LLaMA-2/3 recipe.
"""
from __future__ import annotations

from dataclasses import dataclass, field


def _ffn_dim(d_model: int) -> int:
    """SwiGLU hidden dim: 2/3 * 4d, rounded up to a multiple of 128 (tensor cores)."""
    hidden = int(8 * d_model / 3)
    return (hidden + 127) // 128 * 128


@dataclass
class ModelConfig:
    vocab_size: int = 32768
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    n_kv_heads: int = 4          # < n_heads => grouped-query attention
    d_ff: int = 0                # 0 => derived from d_model (SwiGLU sizing)
    max_seq_len: int = 1024
    rope_theta: float = 10_000.0
    norm_eps: float = 1e-5
    dropout: float = 0.0
    tie_weights: bool = True
    # Ablation switches (scaling study): defaults are the modern recipe.
    pos_emb: str = "rope"        # "rope" | "learned"
    mlp: str = "swiglu"          # "swiglu" | "gelu"

    def __post_init__(self) -> None:
        if self.d_ff == 0:
            # SwiGLU 8/3·d (3 mats) and GELU 4·d (2 mats) both give ~8·d² per
            # MLP — the ablation is matched-compute by construction.
            self.d_ff = _ffn_dim(self.d_model) if self.mlp == "swiglu" else 4 * self.d_model
        assert self.d_model % self.n_heads == 0
        assert self.n_heads % self.n_kv_heads == 0
        assert self.pos_emb in ("rope", "learned") and self.mlp in ("swiglu", "gelu")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def n_params(self, include_embeddings: bool = True) -> int:
        """Analytic parameter count (matches sum(p.numel()) — tested)."""
        d, L = self.d_model, self.n_layers
        kv_dim = self.n_kv_heads * self.head_dim
        attn = d * d + 2 * d * kv_dim + d * d          # wq, wk, wv, wo
        n_mlp_mats = 3 if self.mlp == "swiglu" else 2  # gate/up/down vs up/down
        mlp = n_mlp_mats * d * self.d_ff
        norms = 2 * d
        per_layer = attn + mlp + norms
        total = L * per_layer + d                      # + final norm
        if include_embeddings:
            total += self.vocab_size * d               # tied: one matrix
            if not self.tie_weights:
                total += self.vocab_size * d
            if self.pos_emb == "learned":
                total += self.max_seq_len * d
        return total

    def flops_per_token(self) -> int:
        """Forward+backward FLOPs/token ≈ 6N + 12·L·T·d (attention term added
        at the call site since it depends on live seq_len). Used for MFU."""
        return 6 * self.n_params(include_embeddings=True)


PRESETS: dict[str, ModelConfig] = {
    # fast CPU debugging / draft model for speculative decoding
    "debug": ModelConfig(d_model=128, n_layers=4, n_heads=4, n_kv_heads=2, max_seq_len=256),
    "10m": ModelConfig(d_model=320, n_layers=6, n_heads=8, n_kv_heads=4, max_seq_len=1024),
    "30m": ModelConfig(d_model=512, n_layers=8, n_heads=8, n_kv_heads=4, max_seq_len=1024),
    "85m": ModelConfig(d_model=640, n_layers=14, n_heads=10, n_kv_heads=5, max_seq_len=1024),
    "125m": ModelConfig(d_model=768, n_layers=12, n_heads=12, n_kv_heads=4, max_seq_len=2048),
    "350m": ModelConfig(d_model=1024, n_layers=24, n_heads=16, n_kv_heads=8, max_seq_len=2048),
}
