"""Executes the Transformer's weights against the paged KV cache.

The training model owns a contiguous-cache forward; the engine cannot use it
(paged memory, mixed prefill/decode batches), so this runner re-implements the
forward pass functionally over the same modules: same norms, same projections,
same RoPE tables — only the attention/cache plumbing differs. The logit-parity
test (engine greedy == model.generate greedy) pins the two paths together.
"""
from __future__ import annotations

import torch

from inference.engine.paged_attention import (
    paged_decode_attention,
    paged_prefill_attention,
    write_kv,
)
from inference.engine.scheduler import Sequence
from model.transformer import Transformer, apply_rope


class PagedKVCache:
    def __init__(self, n_layers: int, num_blocks: int, block_size: int,
                 n_kv_heads: int, head_dim: int, device, dtype):
        shape = (num_blocks, block_size, n_kv_heads, head_dim)
        self.k = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(n_layers)]
        self.v = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(n_layers)]
        self.block_size = block_size

    def copy_blocks(self, copies: list[tuple[int, int]]) -> None:
        for src, dst in copies:
            for k, v in zip(self.k, self.v):
                k[dst] = k[src]
                v[dst] = v[src]

    def memory_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.k + self.v)


class ModelRunner:
    def __init__(self, model: Transformer, cache: PagedKVCache):
        self.model = model.eval()
        self.cache = cache
        self.cfg = model.cfg
        self.device = next(model.parameters()).device

    def _rope(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model.rope_cos[positions], self.model.rope_sin[positions]

    @torch.inference_mode()
    def run_prefill(self, seq: Sequence) -> torch.Tensor:
        """Compute the uncached suffix of `seq`'s prompt, writing KV into its
        (already-allocated) blocks. Returns last-token logits (V,)."""
        m, cfg = self.model, self.cfg
        start = seq.num_cached
        ids = torch.tensor(seq.all_ids[start:], device=self.device)
        positions = torch.arange(start, seq.context_len, device=self.device)
        T = ids.numel()
        cos, sin = self._rope(positions)

        bt = torch.tensor(seq.table.blocks, device=self.device)
        slots = bt[positions // self.cache.block_size] * self.cache.block_size + (
            positions % self.cache.block_size
        )

        x = m.tok_emb(ids)[None]  # (1, T, d)
        if m.pos_emb is not None:
            x = x + m.pos_emb(positions)[None]
        for li, blk in enumerate(m.blocks):
            h = blk.attn_norm(x)
            a = blk.attn
            q = a.wq(h).view(T, a.n_heads, a.head_dim)
            k = a.wk(h).view(T, a.n_kv_heads, a.head_dim)
            v = a.wv(h).view(T, a.n_kv_heads, a.head_dim)
            if m.pos_emb is None:
                q = apply_rope(q.transpose(0, 1)[None], cos, sin)[0].transpose(0, 1)
                k = apply_rope(k.transpose(0, 1)[None], cos, sin)[0].transpose(0, 1)
            write_kv(self.cache.k[li], self.cache.v[li], k, v, slots)
            out = paged_prefill_attention(q, self.cache.k[li], self.cache.v[li],
                                          bt, seq.context_len)
            x = x + a.wo(out.reshape(T, -1))[None]
            x = x + blk.mlp(blk.mlp_norm(x))
        x = m.final_norm(x[:, -1])
        return m.lm_head(x)[0]

    @torch.inference_mode()
    def run_decode(self, seqs: list[Sequence]) -> torch.Tensor:
        """One-token step for a batch of running sequences -> (B, V) logits.
        The new token's KV slot was already reserved by the scheduler
        (append_slot), so its slot is at position context_len - 1."""
        m, cfg = self.model, self.cfg
        B = len(seqs)
        bs = self.cache.block_size
        ids = torch.tensor([s.all_ids[-1] for s in seqs], device=self.device)
        positions = torch.tensor([s.context_len - 1 for s in seqs], device=self.device)
        cos, sin = self._rope(positions)  # (B, hd/2)

        max_blocks = max(len(s.table.blocks) for s in seqs)
        bt = torch.zeros(B, max_blocks, dtype=torch.long, device=self.device)
        for i, s in enumerate(seqs):
            bt[i, : len(s.table.blocks)] = torch.tensor(s.table.blocks, device=self.device)
        ctx = positions + 1
        slots = bt[torch.arange(B), positions // bs] * bs + positions % bs

        x = m.tok_emb(ids)[:, None]  # (B, 1, d)
        if m.pos_emb is not None:
            x = x + m.pos_emb(positions)[:, None]
        for li, blk in enumerate(m.blocks):
            h = blk.attn_norm(x)
            a = blk.attn
            q = a.wq(h).view(B, a.n_heads, a.head_dim)
            k = a.wk(h).view(B, a.n_kv_heads, a.head_dim)
            v = a.wv(h).view(B, a.n_kv_heads, a.head_dim)
            if m.pos_emb is None:
                # per-sequence positions: treat batch dim as sequence dim for rope
                q = apply_rope(q.transpose(0, 1)[None], cos, sin)[0].transpose(0, 1)
                k = apply_rope(k.transpose(0, 1)[None], cos, sin)[0].transpose(0, 1)
            write_kv(self.cache.k[li], self.cache.v[li], k, v, slots)
            out = paged_decode_attention(q, self.cache.k[li], self.cache.v[li], bt, ctx)
            x = x + a.wo(out.reshape(B, -1))[:, None]
            x = x + blk.mlp(blk.mlp_norm(x))
        x = m.final_norm(x[:, 0])
        return m.lm_head(x)
