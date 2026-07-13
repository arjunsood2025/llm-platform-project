import torch

from inference.engine.speculative import speculative_generate
from model.config import ModelConfig
from model.transformer import Transformer


def _models():
    torch.manual_seed(0)
    target_cfg = ModelConfig(vocab_size=64, d_model=64, n_layers=2, n_heads=4,
                             n_kv_heads=2, max_seq_len=128)
    draft_cfg = ModelConfig(vocab_size=64, d_model=32, n_layers=1, n_heads=2,
                            n_kv_heads=1, max_seq_len=128)
    return Transformer(target_cfg).eval(), Transformer(draft_cfg).eval()


def test_greedy_parity_with_target():
    """With temperature=0, speculative decoding must equal plain greedy
    decoding of the target model, token for token."""
    target, draft = _models()
    prompt = [1, 2, 3, 4]
    want = target.generate(torch.tensor([prompt]), 20, temperature=0.0)[0, 4:].tolist()
    got, stats = speculative_generate(target, draft, prompt, max_new_tokens=20, k=4)
    assert got == want
    assert stats.proposed > 0 and 0.0 <= stats.acceptance_rate <= 1.0


def test_self_draft_accepts_nearly_everything():
    """Draft == target => proposals should (almost) all be accepted. Not
    exactly 1.0: draft probs come from length-T forwards and target probs from
    a single length-T+k forward, and SDPA reduction order differs by shape, so
    a near-tie argmax can flip. That's inherent to speculative decoding (the
    output is still exact — parity test above); acceptance just measures it."""
    target, _ = _models()
    prompt = [5, 6, 7]
    out, stats = speculative_generate(target, target, prompt, max_new_tokens=16, k=4)
    assert stats.acceptance_rate >= 0.75
    assert stats.tokens_per_target_forward > 2.0


def test_stats_speedup_signal():
    target, draft = _models()
    _, stats = speculative_generate(target, draft, [1, 2, 3], max_new_tokens=24, k=4)
    # tokens_out per target forward is the headline speedup proxy; must be >= 1
    assert stats.tokens_per_target_forward >= 1.0
