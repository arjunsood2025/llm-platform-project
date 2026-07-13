"""Paged attention must produce the same numbers as dense SDPA over the
logically-contiguous KV."""
import torch
import torch.nn.functional as F

from inference.engine.paged_attention import (
    paged_decode_attention,
    paged_prefill_attention,
    write_kv,
)

N_KV, N_HEADS, HD, BS = 2, 4, 8, 4


def _cache(num_blocks):
    return (torch.zeros(num_blocks, BS, N_KV, HD), torch.zeros(num_blocks, BS, N_KV, HD))


def _fill(k_cache, v_cache, blocks, T):
    """Write T random KV rows into the given (shuffled) blocks; return dense k/v."""
    k = torch.randn(T, N_KV, HD)
    v = torch.randn(T, N_KV, HD)
    pos = torch.arange(T)
    slots = torch.tensor(blocks)[pos // BS] * BS + pos % BS
    write_kv(k_cache, v_cache, k, v, slots)
    return k, v


def _dense_attn(q, k, v):
    """q: (Tq, H, hd), k/v: (Tk, n_kv, hd) -> (Tq, H, hd), causal from the end."""
    Tq = q.shape[0]
    Tk = k.shape[0]
    rep = N_HEADS // N_KV
    kh = k.permute(1, 0, 2).repeat_interleave(rep, 0)
    vh = v.permute(1, 0, 2).repeat_interleave(rep, 0)
    qh = q.permute(1, 0, 2)
    kp = torch.arange(Tk)
    qp = torch.arange(Tk - Tq, Tk)
    mask = kp[None, :] <= qp[:, None]
    return F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask[None]).permute(1, 0, 2)


def test_decode_matches_dense():
    torch.manual_seed(0)
    k_cache, v_cache = _cache(8)
    # two sequences with different lengths, non-contiguous shuffled blocks
    blocks_a, ctx_a = [3, 0, 5], 11
    blocks_b, ctx_b = [7, 2], 6
    ka, va = _fill(k_cache, v_cache, blocks_a, ctx_a)
    kb, vb = _fill(k_cache, v_cache, blocks_b, ctx_b)

    q = torch.randn(2, N_HEADS, HD)
    bt = torch.zeros(2, 3, dtype=torch.long)
    bt[0, :3] = torch.tensor(blocks_a)
    bt[1, :2] = torch.tensor(blocks_b)
    out = paged_decode_attention(q, k_cache, v_cache, bt, torch.tensor([ctx_a, ctx_b]))

    want_a = _dense_attn(q[0:1], ka, va)[0]
    want_b = _dense_attn(q[1:2], kb, vb)[0]
    assert torch.allclose(out[0], want_a, atol=1e-5)
    assert torch.allclose(out[1], want_b, atol=1e-5)


def test_prefill_matches_dense():
    torch.manual_seed(1)
    k_cache, v_cache = _cache(8)
    blocks, ctx = [6, 1, 4], 10
    k, v = _fill(k_cache, v_cache, blocks, ctx)
    T_new = 6  # last 6 positions are "new" queries (first 4 were cache hits)
    q = torch.randn(T_new, N_HEADS, HD)
    out = paged_prefill_attention(q, k_cache, v_cache, torch.tensor(blocks), ctx)
    want = _dense_attn(q, k, v)
    assert torch.allclose(out, want, atol=1e-5)
