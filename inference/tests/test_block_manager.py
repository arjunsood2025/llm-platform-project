import pytest

from inference.engine.block_manager import BlockManager


def test_allocate_and_free():
    bm = BlockManager(num_blocks=8, block_size=4, enable_prefix_cache=False)
    t, cached = bm.allocate_prompt(list(range(10)))  # 10 tokens -> 3 blocks
    assert cached == 0 and len(t.blocks) == 3 and bm.num_free == 5
    bm.free_table(t)
    assert bm.num_free == 8


def test_append_slot_extends():
    bm = BlockManager(num_blocks=4, block_size=4, enable_prefix_cache=False)
    t, _ = bm.allocate_prompt([1, 2, 3])       # 1 block, 3/4 used
    slot, cow = bm.append_slot(t)
    assert cow is None and slot == t.blocks[0] * 4 + 3
    slot, cow = bm.append_slot(t)               # rolls into a new block
    assert len(t.blocks) == 2 and slot == t.blocks[1] * 4


def test_oom():
    bm = BlockManager(num_blocks=2, block_size=4, enable_prefix_cache=False)
    assert not bm.can_allocate(9)
    t, _ = bm.allocate_prompt(list(range(8)))
    assert not bm.can_append(t) or t.num_tokens % 4 != 0
    with pytest.raises(MemoryError):
        bm.allocate_prompt([1])


def test_prefix_cache_reuse():
    bm = BlockManager(num_blocks=16, block_size=4)
    prompt = list(range(11))                    # blocks: [0-3][4-7][8-10]
    t1, cached1 = bm.allocate_prompt(prompt)
    assert cached1 == 0
    t2, cached2 = bm.allocate_prompt(prompt)    # same prompt again
    assert cached2 == 8                         # two full blocks adopted
    assert t2.blocks[:2] == t1.blocks[:2]       # physically shared
    assert t2.blocks[2] != t1.blocks[2]         # partial tail is private
    assert bm.ref[t1.blocks[0]] == 2
    # diverging prompt only shares the matching prefix
    t3, cached3 = bm.allocate_prompt(list(range(4)) + [99] * 7)
    assert cached3 == 4 and t3.blocks[0] == t1.blocks[0]


def test_prefix_cache_survives_free_then_evicts():
    bm = BlockManager(num_blocks=4, block_size=4)
    t1, _ = bm.allocate_prompt(list(range(8)))
    bm.free_table(t1)
    assert bm.num_free == 4                      # evictable counts as free
    t2, cached = bm.allocate_prompt(list(range(8)))
    assert cached == 8                           # adopted from the LRU
    bm.free_table(t2)
    # exhaust the pool with an unrelated prompt -> cached blocks get evicted
    t3, _ = bm.allocate_prompt([50 + i for i in range(16)])
    old_hash = bm.chain_hash(None, tuple(range(4)))
    assert old_hash not in bm.cached  # old prefix evicted to make room
    with pytest.raises(MemoryError):  # t3 owns all 4 blocks now
        bm.allocate_prompt(list(range(8)))


def test_cow_on_forked_tail():
    bm = BlockManager(num_blocks=8, block_size=4, enable_prefix_cache=False)
    t1, _ = bm.allocate_prompt([1, 2, 3, 4, 5])  # tail block 1/4 full
    t2 = bm.fork(t1)
    assert bm.ref[t1.blocks[-1]] == 2
    slot, cow = bm.append_slot(t2)
    assert cow is not None and cow[0] == t1.blocks[-1] and cow[1] == t2.blocks[-1]
    assert t2.blocks[-1] != t1.blocks[-1]        # private copy
    assert bm.ref[t1.blocks[-1]] == 1


def test_eviction_pressure_raises():
    bm = BlockManager(num_blocks=2, block_size=4)
    t1, _ = bm.allocate_prompt(list(range(8)))
    with pytest.raises(MemoryError):
        bm.allocate_prompt(list(range(100, 104)))
