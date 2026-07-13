import torch

from inference.engine.sampler import (
    SamplingParams,
    apply_repetition_penalty,
    apply_top_k,
    apply_top_p,
    sample,
)


def test_greedy():
    logits = torch.tensor([[1.0, 5.0, 2.0]])
    assert int(sample(logits, SamplingParams(temperature=0.0))[0]) == 1


def test_top_k():
    logits = torch.tensor([[1.0, 5.0, 2.0, 4.0]])
    out = apply_top_k(logits, 2)
    assert out[0, 0] == float("-inf") and out[0, 2] == float("-inf")
    assert out[0, 1] == 5.0 and out[0, 3] == 4.0


def test_top_p():
    # probs ~ [0.643, 0.237, 0.087, 0.032]; p=0.7 keeps the top two
    logits = torch.log(torch.tensor([[0.643, 0.237, 0.087, 0.032]]))
    out = apply_top_p(logits, 0.7)
    kept = torch.isfinite(out[0])
    assert kept.tolist() == [True, True, False, False]
    assert torch.isfinite(apply_top_p(logits, 0.0001)[0]).sum() == 1  # top-1 always kept


def test_repetition_penalty():
    logits = torch.tensor([[2.0, -2.0, 1.0]])
    seen = torch.tensor([[0, 1]])
    out = apply_repetition_penalty(logits, seen, 2.0)
    assert out[0, 0] == 1.0      # positive: divided
    assert out[0, 1] == -4.0     # negative: multiplied
    assert out[0, 2] == 1.0      # unseen: untouched


def test_sampling_reproducible():
    g1 = torch.Generator().manual_seed(7)
    g2 = torch.Generator().manual_seed(7)
    logits = torch.randn(4, 100)
    p = SamplingParams(temperature=0.8, top_k=50)
    a = sample(logits, p, generator=g1)
    b = sample(logits, p, generator=g2)
    assert (a == b).all()
