import math

import numpy as np
import pytest
import torch

from data.pipeline.dataset import PretrainDataset
from data.pipeline.shard_writer import ShardWriter
from model.config import ModelConfig
from model.transformer import Transformer
from tokenizer.bpe import BPETokenizer
from training.checkpoint import load_checkpoint, save_checkpoint
from training.dpo import dpo_loss
from training.optim import build_optimizer, lr_at
from training.templating import IGNORE, build_sft_example, pack_examples

CFG = ModelConfig(vocab_size=128, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, max_seq_len=64)


def test_lr_schedule():
    assert lr_at(0, 1.0, warmup=10, total=100) == pytest.approx(0.1)
    assert lr_at(9, 1.0, warmup=10, total=100) == pytest.approx(1.0)
    mid = lr_at(55, 1.0, warmup=10, total=100)  # halfway through decay
    assert mid == pytest.approx(0.1 + 0.9 * 0.5, abs=1e-6)
    assert lr_at(100, 1.0, warmup=10, total=100) == pytest.approx(0.1)  # floor


def test_weight_decay_groups():
    model = Transformer(CFG)
    opt = build_optimizer(model, lr=1e-3, weight_decay=0.1, fused_ok=False)
    decay, no_decay = opt.param_groups
    decay_ptrs = {p.data_ptr() for p in decay["params"]}
    emb = model.tok_emb.weight
    norm = model.blocks[0].attn_norm.weight
    assert emb.data_ptr() not in decay_ptrs
    assert norm.data_ptr() not in decay_ptrs
    assert model.blocks[0].attn.wq.weight.data_ptr() in decay_ptrs
    # tied embedding counted once across both groups
    n_opt = sum(p.numel() for g in opt.param_groups for p in g["params"])
    assert n_opt == CFG.n_params()


def test_dpo_loss_math():
    """Check against a hand-computed value and directional properties."""
    pc = torch.tensor([-10.0])  # policy chosen
    pr = torch.tensor([-14.0])  # policy rejected
    rc = torch.tensor([-11.0])  # ref chosen
    rr = torch.tensor([-13.0])  # ref rejected
    beta = 0.1
    loss, cw, rw = dpo_loss(pc, pr, rc, rr, beta)
    # logits = (pc-pr) - (rc-rr) = 4 - 2 = 2; loss = -log sigmoid(0.2)
    assert loss.item() == pytest.approx(-math.log(1 / (1 + math.exp(-0.2))), abs=1e-5)
    assert cw.item() == pytest.approx(0.1 * (-10 + 11), abs=1e-6)
    assert rw.item() == pytest.approx(0.1 * (-14 + 13), abs=1e-6)
    # policy == ref => loss == log 2 (chance) with zero rewards
    loss0, cw0, rw0 = dpo_loss(rc, rr, rc, rr, beta)
    assert loss0.item() == pytest.approx(math.log(2), abs=1e-5)
    assert cw0.item() == 0.0 and rw0.item() == 0.0
    # improving the chosen logprob must reduce the loss
    loss_better, _, _ = dpo_loss(pc + 1.0, pr, rc, rr, beta)
    assert loss_better < loss


@pytest.fixture(scope="module")
def tok() -> BPETokenizer:
    t = BPETokenizer()
    t.train(["hello world how are you today " * 30], vocab_size=300)
    return t


def test_sft_masking(tok):
    messages = [
        {"role": "user", "content": "hello how are you"},
        {"role": "assistant", "content": "world today"},
    ]
    ids, labels = build_sft_example(tok, messages)
    assert len(ids) == len(labels)
    trained = [i for i, l in zip(ids, labels) if l != IGNORE]
    assert trained, "assistant tokens must be trained"
    # the trained ids decode to the assistant content (+ <|im_end|>)
    text = tok.decode(trained)
    assert "world today" in text and "hello how" not in text
    # labels that are trained must equal their input ids (next-token shift
    # happens at batch time, not here)
    assert all(l == i for i, l in zip(ids, labels) if l != IGNORE)


def test_packing(tok):
    ex = build_sft_example(tok, [{"role": "user", "content": "hi"},
                                 {"role": "assistant", "content": "yo"}])
    packed = pack_examples([ex] * 5, seq_len=64, pad_id=tok.pad_id)
    assert all(len(r) == 64 for r in packed.input_ids)
    n_packed_tokens = sum(sum(1 for t in row if t != tok.pad_id) for row in packed.input_ids)
    assert n_packed_tokens == 5 * len(ex[0])  # nothing lost
    assert len(packed.input_ids) < 5  # actually packed multiple per row


def _make_shards(tmp_path):
    w = ShardWriter(tmp_path / "shards", vocab_size=128, shard_tokens=8192)
    rng = np.random.default_rng(0)
    for _ in range(20):
        w.add_document(rng.integers(0, 128, size=513).tolist())
    w.finalize()
    return tmp_path / "shards"


def _train_steps(model, opt, ds, n):
    losses = []
    for _ in range(n):
        x, y = ds.next_batch()
        _, loss = model(x, targets=y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


def test_deterministic_resume(tmp_path):
    """Train 6 straight vs train 3 + checkpoint + restore + train 3: the loss
    sequences must match bitwise."""
    shards = _make_shards(tmp_path)

    def fresh():
        torch.manual_seed(42)
        model = Transformer(CFG)
        opt = build_optimizer(model, lr=1e-3, fused_ok=False)
        ds = PretrainDataset(shards, seq_len=64, batch_size=4, seed=7)
        return model, opt, ds

    model, opt, ds = fresh()
    straight = _train_steps(model, opt, ds, 6)

    model, opt, ds = fresh()
    first = _train_steps(model, opt, ds, 3)
    ckpt = tmp_path / "ck.pt"
    save_checkpoint(ckpt, 3, model, opt, ds.state_dict())

    model2, opt2, ds2 = fresh()
    load_checkpoint(ckpt, model2, opt2, ds2)
    rest = _train_steps(model2, opt2, ds2, 3)

    assert first == straight[:3]
    assert rest == straight[3:], f"resume diverged: {rest} vs {straight[3:]}"
