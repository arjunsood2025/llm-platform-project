"""End-to-end engine tests on a tiny random-weight model (CPU).

The load-bearing one is logit parity: the engine's paged, continuously-batched
greedy decode must produce exactly the same tokens as the training model's own
contiguous-cache generate() — that single assertion covers the block manager,
paged attention, scheduler bookkeeping, RoPE offsets, and sampler at once.
"""
import pytest
import torch

from inference.engine import EngineConfig, LLMEngine, SamplingParams
from inference.engine.scheduler import Status
from model.config import ModelConfig
from model.transformer import Transformer

CFG = ModelConfig(vocab_size=128, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2,
                  max_seq_len=128)


@pytest.fixture(scope="module")
def model() -> Transformer:
    torch.manual_seed(0)
    return Transformer(CFG).eval()


def _engine(model, **kw) -> LLMEngine:
    cfg = EngineConfig(num_blocks=64, block_size=4, max_seqs=8, max_batch_tokens=256, **kw)
    return LLMEngine(model, cfg)


def test_greedy_parity_with_reference(model):
    torch.manual_seed(1)
    prompts = [torch.randint(0, 128, (1, n)) for n in (5, 9, 13)]
    ref = [model.generate(p, max_new_tokens=12, temperature=0.0)[0, p.shape[1]:].tolist()
           for p in prompts]

    eng = _engine(model)
    params = SamplingParams(max_tokens=12, temperature=0.0)
    outs = eng.generate([p[0].tolist() for p in prompts], params)
    got = {o.seq_id: o.output_ids for o in outs}
    for i, want in enumerate(ref):
        assert got[i] == want, f"seq {i}: engine {got[i]} != reference {want}"


def test_continuous_batching_mixed_lengths(model):
    """Sequences of very different lengths finish independently and all
    blocks are returned when done."""
    eng = _engine(model)
    short = eng.add_request([1, 2, 3], SamplingParams(max_tokens=2, temperature=0.0))
    long_ = eng.add_request([4, 5, 6, 7], SamplingParams(max_tokens=30, temperature=0.0))
    finished = {}
    while eng.has_work():
        for o in eng.step():
            if o.finished:
                finished[o.seq_id] = eng.seqs[o.seq_id].num_generated
    assert finished[short] == 2 and finished[long_] == 30
    assert eng.bm.num_free == eng.bm.num_blocks  # no leaked blocks


def test_preemption_under_memory_pressure(model):
    """More concurrent work than KV blocks: the scheduler must preempt, not
    crash, and every request must still finish with the right token count."""
    cfg = EngineConfig(num_blocks=10, block_size=4, max_seqs=8, max_batch_tokens=64,
                       enable_prefix_cache=False)
    eng = LLMEngine(model, cfg)
    ids = [eng.add_request([i, i + 1, i + 2], SamplingParams(max_tokens=12, temperature=0.0))
           for i in range(4)]
    done = set()
    for _ in range(500):
        for o in eng.step():
            if o.finished:
                done.add(o.seq_id)
        if not eng.has_work():
            break
    assert done == set(ids)
    assert all(eng.seqs[i].num_generated == 12 for i in ids)
    assert eng.scheduler.n_preemptions > 0  # pressure actually happened
    assert eng.bm.num_free == eng.bm.num_blocks


def test_preemption_preserves_greedy_output(model):
    """Recompute-preemption must not change results: greedy tokens with heavy
    memory pressure == greedy tokens with plenty of memory."""
    roomy = _engine(model)
    params = SamplingParams(max_tokens=10, temperature=0.0)
    prompts = [[i, i + 5, i + 9] for i in range(4)]
    want = {o.seq_id: o.output_ids for o in roomy.generate(list(prompts), params)}

    tight = LLMEngine(model, EngineConfig(num_blocks=10, block_size=4, max_seqs=8,
                                          max_batch_tokens=64, enable_prefix_cache=False))
    got = {o.seq_id: o.output_ids for o in tight.generate(list(prompts), params)}
    assert got == want


def test_prefix_cache_hits(model):
    eng = _engine(model)
    params = SamplingParams(max_tokens=4, temperature=0.0)
    prompt = list(range(1, 13))  # 12 tokens = 3 full blocks
    eng.generate([prompt], params)
    out2 = eng.generate([prompt], params)
    assert eng.bm.prefix_hits >= 2  # second request adopted cached blocks
    # and cached-prefix decode still matches: compare against fresh engine
    fresh = _engine(model, enable_prefix_cache=False)
    want = fresh.generate([prompt], params)
    assert out2[0].output_ids == want[0].output_ids


def test_max_model_len_finish(model):
    eng = LLMEngine(model, EngineConfig(num_blocks=64, block_size=4, max_seqs=4,
                                        max_batch_tokens=256, max_model_len=16))
    sid = eng.add_request(list(range(10)), SamplingParams(max_tokens=100, temperature=0.0))
    while eng.has_work():
        eng.step()
    seq = eng.seqs[sid]
    assert seq.finish_reason == "length"
    assert seq.context_len == 16
