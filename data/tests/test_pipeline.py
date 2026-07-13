import numpy as np
import pytest

from data.contamination.ngram_check import build_eval_index, is_contaminated
from data.dedup.minhash import dedup
from data.pipeline.dataset import PretrainDataset
from data.pipeline.shard_writer import ShardWriter


@pytest.fixture()
def shard_dir(tmp_path):
    # 3 small shards: token stream 0..9999 repeated, forced across boundaries.
    w = ShardWriter(tmp_path, vocab_size=32768, shard_tokens=4096)
    rng = np.random.default_rng(0)
    for _ in range(50):
        w.add_document(rng.integers(0, 32768, size=257).tolist())
    w.finalize()
    return tmp_path


def test_shard_round_trip(tmp_path):
    w = ShardWriter(tmp_path, vocab_size=1000, shard_tokens=100)
    doc = list(range(250))
    w.add_document(doc)
    meta = w.finalize()
    assert meta["total_tokens"] == 250
    got = np.concatenate(
        [np.fromfile(tmp_path / s["file"], dtype=np.uint16) for s in meta["shards"]]
    )
    assert got.tolist() == doc  # exact content across 3 shards


def test_dataset_shapes_and_targets(shard_dir):
    ds = PretrainDataset(shard_dir, seq_len=128, batch_size=4)
    x, y = ds.next_batch()
    assert x.shape == y.shape == (4, 128)
    # y must be x shifted by one within the same window
    ds2 = PretrainDataset(shard_dir, seq_len=128, batch_size=1)
    x1, y1 = ds2.next_batch()
    assert (x1[0, 1:] == y1[0, :-1]).all()


def test_deterministic_resume(shard_dir):
    ds = PretrainDataset(shard_dir, seq_len=64, batch_size=2, seed=7)
    for _ in range(5):
        ds.next_batch()
    state = ds.state_dict()
    expected = [ds.next_batch() for _ in range(3)]

    ds2 = PretrainDataset(shard_dir, seq_len=64, batch_size=2, seed=7)
    ds2.load_state_dict(state)
    got = [ds2.next_batch() for _ in range(3)]
    for (ex, ey), (gx, gy) in zip(expected, got):
        assert (ex == gx).all() and (ey == gy).all()


def test_ddp_ranks_disjoint(shard_dir):
    r0 = PretrainDataset(shard_dir, seq_len=64, batch_size=2, rank=0, world_size=2)
    r1 = PretrainDataset(shard_dir, seq_len=64, batch_size=2, rank=1, world_size=2)
    assert set(r0._perm.tolist()).isdisjoint(r1._perm.tolist())


def test_minhash_dedup():
    base = "the cat sat on the mat and looked out the window at the falling rain today " * 5
    near_dup = base.replace("cat", "dog", 1)  # ~identical shingle set
    unique = "completely different text about transformer language models and gpu kernels " * 5
    kept, dropped = dedup([base, near_dup, unique])
    assert kept == [0, 2] and dropped == 1


def test_contamination():
    evals = ["What is the capital of France? Paris is the capital of France."]
    idx = build_eval_index(evals, n=8)
    dirty = "trivia dump: what is the capital of france paris is the capital of france indeed"
    clean = "an unrelated document about byte pair encoding and kv cache paging in llm serving"
    assert is_contaminated(dirty, idx, n=8)
    assert not is_contaminated(clean, idx, n=8)
