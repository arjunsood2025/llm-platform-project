import torch

from inference.engine.quantize import (
    QuantLinear,
    dequantize_tensor,
    pack_int4,
    quantize_model,
    quantize_tensor,
    unpack_int4,
    weight_bytes,
)
from model.config import ModelConfig
from model.transformer import Transformer

CFG = ModelConfig(vocab_size=128, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2,
                  max_seq_len=64)


def test_quant_round_trip_error():
    torch.manual_seed(0)
    w = torch.randn(32, 64) * 0.02  # realistic init scale
    q, s = quantize_tensor(w)
    assert q.dtype == torch.int8
    err = (dequantize_tensor(q, s) - w).abs().max()
    # max error is bounded by scale/2 per row
    assert err <= s.float().max() / 2 + 1e-6


def test_int4_pack_round_trip():
    q = torch.randint(-8, 8, (16, 32), dtype=torch.int8)
    assert (unpack_int4(pack_int4(q)) == q).all()
    assert pack_int4(q).numel() == q.numel() // 2


def test_quant_linear_close():
    torch.manual_seed(1)
    lin = torch.nn.Linear(64, 32, bias=False)
    ql = QuantLinear(lin.weight)
    x = torch.randn(4, 64)
    rel = (ql(x) - lin(x)).norm() / lin(x).norm()
    assert rel < 0.01  # <1% relative error for int8 weight-only


def test_quantized_model_generates_and_shrinks():
    torch.manual_seed(2)
    model = Transformer(CFG).eval()
    before = weight_bytes(model)
    greedy_before = model.generate(torch.tensor([[1, 2, 3]]), 8, temperature=0.0)

    quantize_model(model)
    after = weight_bytes(model)
    assert after < before * 0.55  # ~4x cut on the quantized fraction (fp32 base)

    greedy_after = model.generate(torch.tensor([[1, 2, 3]]), 8, temperature=0.0)
    assert greedy_after.shape == greedy_before.shape  # runs end-to-end
