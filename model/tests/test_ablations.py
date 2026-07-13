"""The scaling-study ablation variants must be drop-in equivalent in interface
and roughly matched in parameters."""
import torch

from model.config import ModelConfig
from model.transformer import Transformer

BASE = dict(vocab_size=256, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, max_seq_len=64)


def _run(cfg: ModelConfig):
    torch.manual_seed(0)
    m = Transformer(cfg)
    x = torch.randint(0, 256, (2, 16))
    logits, loss = m(x, targets=x)
    assert logits.shape == (2, 16, 256) and torch.isfinite(loss)
    assert sum(p.numel() for p in m.parameters()) == cfg.n_params()
    return m


def test_learned_positions():
    m = _run(ModelConfig(**BASE, pos_emb="learned"))
    assert m.pos_emb is not None
    out = m.generate(torch.randint(0, 256, (1, 4)), max_new_tokens=4, temperature=0.0)
    assert out.shape[1] == 8


def test_gelu_mlp():
    m = _run(ModelConfig(**BASE, mlp="gelu"))
    assert type(m.blocks[0].mlp).__name__ == "GeluMLP"


def test_mha_vs_gqa_param_delta():
    gqa = ModelConfig(**BASE)
    mha = ModelConfig(**{**BASE, "n_kv_heads": 4})
    _run(mha)
    # MHA has strictly more kv params; delta = 2 * L * d * (extra kv dims)
    assert mha.n_params() - gqa.n_params() == 2 * 2 * 64 * (2 * 16)


def test_swiglu_gelu_matched_params():
    # At toy widths the round-to-128 rule skews SwiGLU, so check a real width
    # (the scale the ablation actually runs at).
    base = dict(vocab_size=32768, d_model=512, n_layers=8, n_heads=8, n_kv_heads=4)
    swiglu = ModelConfig(**base, mlp="swiglu")
    gelu = ModelConfig(**base, mlp="gelu")
    ratio = swiglu.n_params() / gelu.n_params()
    assert 0.97 < ratio < 1.03  # matched-compute ablation
