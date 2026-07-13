"""Kernel correctness. The Triton paths need CUDA + triton; on CPU-only dev
boxes those tests skip and we still verify the reference implementations the
model falls back to (and that fp32 reference == F.cross_entropy etc.)."""
import pytest
import torch
import torch.nn.functional as F

from model.kernels import TRITON_AVAILABLE, cross_entropy_ref, rmsnorm_ref

CUDA = torch.cuda.is_available()
needs_triton = pytest.mark.skipif(
    not (TRITON_AVAILABLE and CUDA), reason="triton + CUDA required"
)


def test_rmsnorm_ref_matches_manual():
    x = torch.randn(8, 32, dtype=torch.float64)
    w = torch.randn(32, dtype=torch.float64)
    got = rmsnorm_ref(x.float(), w.float(), eps=1e-5)
    want = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * w
    assert torch.allclose(got, want.float(), atol=1e-5)


def test_cross_entropy_ref_ignore_index():
    logits = torch.randn(6, 50)
    tgt = torch.tensor([1, 2, -100, 4, -100, 7])
    got = cross_entropy_ref(logits, tgt)
    want = F.cross_entropy(logits[tgt != -100], tgt[tgt != -100])
    assert torch.allclose(got, want, atol=1e-6)


@needs_triton
def test_fused_rmsnorm_fwd_bwd():
    from model.kernels.fused_rmsnorm import fused_rmsnorm

    x = torch.randn(64, 768, device="cuda", dtype=torch.float32, requires_grad=True)
    w = torch.randn(768, device="cuda", requires_grad=True)
    x2 = x.detach().clone().requires_grad_(True)
    w2 = w.detach().clone().requires_grad_(True)

    y1 = fused_rmsnorm(x, w)
    y2 = rmsnorm_ref(x2, w2)
    assert torch.allclose(y1, y2, atol=1e-4)

    g = torch.randn_like(y1)
    y1.backward(g)
    y2.backward(g)
    assert torch.allclose(x.grad, x2.grad, atol=1e-4)
    assert torch.allclose(w.grad, w2.grad, atol=1e-3)


@needs_triton
def test_fused_cross_entropy_fwd_bwd():
    from model.kernels.fused_cross_entropy import fused_cross_entropy

    logits = torch.randn(128, 32768, device="cuda", requires_grad=True)
    tgt = torch.randint(0, 32768, (128,), device="cuda")
    tgt[::7] = -100  # exercise ignore_index
    l2 = logits.detach().clone().requires_grad_(True)

    loss1 = fused_cross_entropy(logits, tgt)
    loss2 = cross_entropy_ref(l2, tgt)
    assert torch.allclose(loss1, loss2, atol=1e-4)

    loss1.backward()
    loss2.backward()
    assert torch.allclose(logits.grad, l2.grad, atol=1e-4)
