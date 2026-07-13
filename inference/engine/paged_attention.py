"""Attention over a paged KV cache.

Cache layout per layer: (num_blocks, block_size, n_kv_heads, head_dim); a
sequence's KV lives in the blocks named by its BlockTable, in order. Two ops:

  * write_kv:   scatter new K/V rows into their flat slots.
  * decode:     batched single-query attention. For each sequence we gather
                its blocks into a (max_ctx, ...) view via the block table and
                mask positions past its context length — a vectorized
                PyTorch rendition of vLLM's PagedAttention CUDA kernel.
  * prefill:    multi-query attention for the not-yet-cached suffix of a
                prompt, attending over the full context (cached prefix
                included) with an offset causal mask.

This is deliberately readable PyTorch, not a fused kernel; the benchmark
section quantifies the gap vs vLLM and the README discusses what a CUDA
version would change (no gather materialization, no padding to max_ctx).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def write_kv(
    k_cache: torch.Tensor,  # (num_blocks, block_size, n_kv, hd)
    v_cache: torch.Tensor,
    k: torch.Tensor,        # (T, n_kv, hd) new rows
    v: torch.Tensor,
    slots: torch.Tensor,    # (T,) flat slot indices  (block_id * block_size + offset)
) -> None:
    nb, bs, n_kv, hd = k_cache.shape
    k_cache.view(nb * bs, n_kv, hd)[slots] = k
    v_cache.view(nb * bs, n_kv, hd)[slots] = v


def gather_kv(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,   # (B, max_blocks) padded with 0
    context_lens: torch.Tensor,   # (B,)
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (k, v, key_mask): k/v (B, max_ctx, n_kv, hd), mask (B, max_ctx)
    True at valid positions."""
    nb, bs, n_kv, hd = k_cache.shape
    B, max_blocks = block_tables.shape
    max_ctx = max_blocks * bs
    flat = k_cache.view(nb * bs, n_kv, hd)
    flatv = v_cache.view(nb * bs, n_kv, hd)
    # slot index for every (seq, position): block_tables[b, pos//bs]*bs + pos%bs
    pos = torch.arange(max_ctx, device=block_tables.device)
    slot = block_tables[:, pos // bs] * bs + (pos % bs)  # (B, max_ctx)
    k = flat[slot]     # (B, max_ctx, n_kv, hd)
    v = flatv[slot]
    mask = pos[None, :] < context_lens[:, None]
    return k, v, mask


def paged_decode_attention(
    q: torch.Tensor,              # (B, n_heads, hd) one query token per sequence
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
) -> torch.Tensor:
    """Batched decode attention -> (B, n_heads, hd)."""
    B, n_heads, hd = q.shape
    k, v, mask = gather_kv(k_cache, v_cache, block_tables, context_lens)
    n_kv = k.shape[2]
    n_rep = n_heads // n_kv
    k = k.permute(0, 2, 1, 3).repeat_interleave(n_rep, dim=1)  # (B, H, ctx, hd)
    v = v.permute(0, 2, 1, 3).repeat_interleave(n_rep, dim=1)
    attn_mask = mask[:, None, None, :]  # broadcast over heads/query
    out = F.scaled_dot_product_attention(q.unsqueeze(2), k, v, attn_mask=attn_mask)
    return out.squeeze(2)


def paged_prefill_attention(
    q: torch.Tensor,              # (T_new, n_heads, hd) suffix queries, one sequence
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,    # (n_blocks,) this sequence's blocks
    context_len: int,             # total tokens incl. the T_new new ones
) -> torch.Tensor:
    """Prefill for one sequence whose first (context_len - T_new) tokens may be
    cache hits. Queries q are at absolute positions [context_len-T_new, context_len);
    each attends causally to all earlier positions. KV must already be written."""
    T_new, n_heads, hd = q.shape
    dummy_ctx = torch.tensor([context_len], device=q.device)
    k, v, _ = gather_kv(k_cache, v_cache, block_table[None, :], dummy_ctx)
    k, v = k[0, :context_len], v[0, :context_len]  # (ctx, n_kv, hd)
    n_rep = n_heads // k.shape[1]
    k = k.permute(1, 0, 2).repeat_interleave(n_rep, dim=0)  # (H, ctx, hd)
    v = v.permute(1, 0, 2).repeat_interleave(n_rep, dim=0)
    qh = q.permute(1, 0, 2)  # (H, T_new, hd)
    start = context_len - T_new
    key_pos = torch.arange(context_len, device=q.device)
    query_pos = torch.arange(start, context_len, device=q.device)
    causal = key_pos[None, :] <= query_pos[:, None]  # (T_new, ctx)
    out = F.scaled_dot_product_attention(qh, k, v, attn_mask=causal[None])
    return out.permute(1, 0, 2)  # (T_new, H, hd)
