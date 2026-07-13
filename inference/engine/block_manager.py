"""Paged KV-cache block manager (the vLLM idea, reimplemented).

Why paging: a naive engine preallocates max_seq_len of contiguous KV per
sequence, so memory = batch × max_len even when sequences are short — and a
long sequence can't use another's slack. Paging chops the KV cache into
fixed-size blocks (default 16 tokens) allocated on demand from a shared pool:
internal fragmentation ≤ one block per sequence, and total concurrency is
bounded by *actual* tokens, not worst-case lengths.

Extras implemented here:
  * reference counting — blocks can be shared by multiple sequences
    (prefix sharing, speculative forks); writes to a shared last block
    trigger copy-on-write.
  * prefix caching — full blocks are content-addressed by a rolling hash of
    (parent hash, block tokens). A new request whose prompt starts with an
    already-cached prefix adopts those blocks instead of recomputing them.
    Blocks whose refcount drops to zero stay adoptable in an LRU until the
    free pool runs dry.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field


@dataclass
class BlockTable:
    """Per-sequence view: ordered physical block ids + how many tokens used."""
    blocks: list[int] = field(default_factory=list)
    num_tokens: int = 0

    def slot(self, pos: int, block_size: int) -> int:
        """Flat cache index for token position `pos`."""
        return self.blocks[pos // block_size] * block_size + pos % block_size


class BlockManager:
    def __init__(self, num_blocks: int, block_size: int = 16, enable_prefix_cache: bool = True):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free: list[int] = list(range(num_blocks - 1, -1, -1))  # pop() from the end
        self.ref: list[int] = [0] * num_blocks
        self.enable_prefix_cache = enable_prefix_cache
        self.hash_of: list[int | None] = [None] * num_blocks  # block id -> content hash
        self.cached: dict[int, int] = {}                      # content hash -> block id
        self.evictable: OrderedDict[int, None] = OrderedDict()  # ref==0 but reusable (LRU)
        self.prefix_hits = 0
        self.prefix_queries = 0

    # -------------------------------------------------------------- low-level

    @property
    def num_free(self) -> int:
        return len(self.free) + len(self.evictable)

    def _pop_free(self) -> int:
        if self.free:
            return self.free.pop()
        if self.evictable:  # evict the least-recently-used cached block
            bid, _ = self.evictable.popitem(last=False)
            h = self.hash_of[bid]
            if h is not None:
                del self.cached[h]
                self.hash_of[bid] = None
            return bid
        raise MemoryError("KV cache out of blocks")

    def _acquire(self) -> int:
        bid = self._pop_free()
        self.ref[bid] = 1
        return bid

    def _release(self, bid: int) -> None:
        self.ref[bid] -= 1
        assert self.ref[bid] >= 0
        if self.ref[bid] == 0:
            if self.hash_of[bid] is not None and self.enable_prefix_cache:
                self.evictable[bid] = None  # stays adoptable
            else:
                self.free.append(bid)

    def _adopt(self, bid: int) -> None:
        """Take a reference on a block that may be sitting in the LRU."""
        if self.ref[bid] == 0:
            self.evictable.pop(bid, None)
        self.ref[bid] += 1

    # ------------------------------------------------------------- allocation

    @staticmethod
    def chain_hash(parent: int | None, tokens: tuple[int, ...]) -> int:
        return hash((parent, tokens))

    def can_allocate(self, n_tokens: int) -> bool:
        need = (n_tokens + self.block_size - 1) // self.block_size
        return self.num_free >= need

    def allocate_prompt(self, prompt_ids: list[int]) -> tuple[BlockTable, int]:
        """Allocate blocks for a prompt. Full leading blocks are looked up in
        the prefix cache first. Returns (table, n_cached_tokens): the first
        n_cached_tokens need no recompute — their KV is already in cache."""
        bs = self.block_size
        table = BlockTable()
        n_cached = 0
        parent: int | None = None
        i = 0
        # 1) adopt cached full blocks while the chain matches
        while self.enable_prefix_cache and i + bs <= len(prompt_ids):
            self.prefix_queries += 1
            h = self.chain_hash(parent, tuple(prompt_ids[i : i + bs]))
            bid = self.cached.get(h)
            if bid is None:
                break
            self.prefix_hits += 1
            self._adopt(bid)
            table.blocks.append(bid)
            parent, i, n_cached = h, i + bs, i + bs
        # 2) fresh blocks for the remainder (registering full ones in the cache)
        while i < len(prompt_ids):
            bid = self._acquire()
            table.blocks.append(bid)
            take = min(bs, len(prompt_ids) - i)
            if take == bs and self.enable_prefix_cache:
                h = self.chain_hash(parent, tuple(prompt_ids[i : i + bs]))
                # another block may already own this hash; last writer wins
                self.hash_of[bid] = h
                self.cached[h] = bid
                parent = h
            i += take
        table.num_tokens = len(prompt_ids)
        return table, n_cached

    def can_append(self, table: BlockTable) -> bool:
        return table.num_tokens % self.block_size != 0 or self.num_free >= 1

    def append_slot(self, table: BlockTable) -> tuple[int, tuple[int, int] | None]:
        """Make room for one more token. Returns (flat slot index, cow):
        `cow=(src_block, dst_block)` when the tail block was shared (e.g. via
        fork()) and had to be copy-on-write'd — the caller must copy the KV
        data for that block before writing. Prefix-cached blocks are always
        full so they are never written, but a forked partial tail is shared
        and must not be mutated in place."""
        cow = None
        if table.num_tokens % self.block_size == 0:
            table.blocks.append(self._acquire())
        else:
            tail = table.blocks[-1]
            if self.ref[tail] > 1:  # shared partial tail -> copy-on-write
                new = self._acquire()
                self._release(tail)
                table.blocks[-1] = new
                cow = (tail, new)
        pos = table.num_tokens
        table.num_tokens += 1
        return table.slot(pos, self.block_size), cow

    def fork(self, table: BlockTable) -> BlockTable:
        """Share all blocks with a new sequence (speculative / n-best)."""
        for bid in table.blocks:
            self._adopt(bid)
        return BlockTable(blocks=list(table.blocks), num_tokens=table.num_tokens)

    def free_table(self, table: BlockTable) -> None:
        for bid in table.blocks:
            self._release(bid)
        table.blocks.clear()
        table.num_tokens = 0
