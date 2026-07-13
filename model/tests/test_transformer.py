import pytest
import torch

from model.config import ModelConfig
from model.transformer import KVCache, Transformer, apply_rope, precompute_rope

CFG = ModelConfig(vocab_size=256, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, max_seq_len=64)


@pytest.fixture()
def model() -> Transformer:
    torch.manual_seed(0)
    return Transformer(CFG)


def test_shapes_and_loss(model):
    x = torch.randint(0, 256, (2, 32))
    logits, loss = model(x, targets=x)
    assert logits.shape == (2, 32, 256)
    assert loss.ndim == 0 and torch.isfinite(loss)


def test_param_count_matches_analytic(model):
    assert sum(p.numel() for p in model.parameters()) == CFG.n_params()


def test_weight_tying(model):
    assert model.lm_head.weight.data_ptr() == model.tok_emb.weight.data_ptr()


def test_no_bias_anywhere(model):
    assert all("bias" not in n for n, _ in model.named_parameters())


def test_causal_masking(model):
    """Changing future tokens must not change past logits."""
    torch.manual_seed(1)
    a = torch.randint(0, 256, (1, 16))
    b = a.clone()
    b[0, 10:] = (b[0, 10:] + 1) % 256
    with torch.no_grad():
        la, _ = model(a)
        lb, _ = model(b)
    assert torch.allclose(la[0, :10], lb[0, :10], atol=1e-5)
    assert not torch.allclose(la[0, 10:], lb[0, 10:], atol=1e-5)


def test_kv_cache_matches_full_forward(model):
    """Incremental decoding with the cache must reproduce full-context logits."""
    torch.manual_seed(2)
    seq = torch.randint(0, 256, (1, 12))
    with torch.no_grad():
        full, _ = model(seq)
        cache = KVCache(CFG, 1, seq.device, torch.float32)
        pre, _ = model(seq[:, :8], cache=cache)
        step_logits = [pre[:, -1]]
        for t in range(8, 12):
            out, _ = model(seq[:, t : t + 1], cache=cache)
            step_logits.append(out[:, -1])
    inc = torch.stack(step_logits, dim=1)  # logits at positions 7..11
    assert torch.allclose(full[:, 7:], inc, atol=1e-4)


def test_rope_relative_property():
    """RoPE dot products depend only on relative distance: shifting both q and
    k positions by the same offset leaves q·k unchanged."""
    cos, sin = precompute_rope(16, 64, 10_000.0)
    q = torch.randn(1, 1, 1, 16)
    k = torch.randn(1, 1, 1, 16)
    def dot_at(pos_q, pos_k):
        qr = apply_rope(q, cos[pos_q : pos_q + 1], sin[pos_q : pos_q + 1])
        kr = apply_rope(k, cos[pos_k : pos_k + 1], sin[pos_k : pos_k + 1])
        return (qr * kr).sum()
    assert torch.allclose(dot_at(3, 1), dot_at(23, 21), atol=1e-5)
    assert not torch.allclose(dot_at(3, 1), dot_at(3, 2), atol=1e-3)


def test_overfit_one_batch():
    """The canonical training-loop smoke test: a working model + loss +
    optimizer must drive one small batch to near-zero loss."""
    torch.manual_seed(3)
    cfg = ModelConfig(vocab_size=64, d_model=64, n_layers=2, n_heads=4, n_kv_heads=4, max_seq_len=32)
    model = Transformer(cfg)
    x = torch.randint(0, 64, (4, 16))
    y = torch.randint(0, 64, (4, 16))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(300):
        _, loss = model(x, targets=y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.05, f"failed to overfit: loss={loss.item():.4f}"


def test_generate_greedy_deterministic(model):
    prompt = torch.randint(0, 256, (1, 8))
    out1 = model.generate(prompt.clone(), max_new_tokens=16, temperature=0.0)
    out2 = model.generate(prompt.clone(), max_new_tokens=16, temperature=0.0)
    assert (out1 == out2).all()
    assert out1.shape[1] == 24
