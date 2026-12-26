from __future__ import annotations

import pytest

from kvserve._C import BlockExhaustedError, BlockManager
from kvserve.cache import PagedKVCache, fragmentation_report
import torch


def test_allocate_append_free_invariants():
    mgr = BlockManager(8, 4)
    mgr.check_invariants()
    mgr.allocate_sequence(1)
    mgr.append_tokens(1, 5)
    mgr.check_invariants()
    assert mgr.seq_len(1) == 5
    assert len(mgr.block_table(1)) == 2
    phys, off = mgr.locate(1, 4)
    assert off == 0
    assert phys in mgr.block_table(1)
    mgr.free_sequence(1)
    mgr.check_invariants()
    assert mgr.num_free_blocks() == 8
    assert not mgr.has_sequence(1)


def test_exhaustion_does_not_corrupt_pool():
    mgr = BlockManager(2, 4)
    mgr.allocate_sequence(1)
    mgr.append_tokens(1, 8)
    mgr.check_invariants()
    mgr.allocate_sequence(2)
    with pytest.raises(BlockExhaustedError):
        mgr.append_tokens(2, 1)
    mgr.check_invariants()
    assert mgr.seq_len(2) == 0
    assert mgr.num_free_blocks() == 0


def test_fragmentation_and_utilization():
    mgr = BlockManager(16, 4)
    mgr.allocate_sequence(1)
    mgr.append_tokens(1, 5)  # 2 blocks, 8 slots, 5 used
    stats = mgr.stats()
    assert stats.used_slots == 5
    assert stats.allocated_slots == 8
    assert stats.utilization == pytest.approx(5 / 8)
    assert stats.internal_fragmentation == pytest.approx(3 / 8)
    mgr.check_invariants()


def test_preempt_returns_blocks():
    mgr = BlockManager(4, 4)
    mgr.allocate_sequence(7)
    mgr.append_tokens(7, 6)
    length = mgr.preempt(7)
    assert length == 6
    assert mgr.num_free_blocks() == 4
    mgr.check_invariants()


def test_paged_cache_write_gather_roundtrip():
    cache = PagedKVCache(
        num_layers=2,
        num_kv_heads=3,
        head_dim=4,
        num_blocks=8,
        block_size=4,
        dtype=torch.float32,
    )
    cache.allocate(1)
    cache.append_tokens(1, 6)
    k = torch.arange(3 * 6 * 4, dtype=torch.float32).reshape(3, 6, 4)
    v = k + 100
    cache.write(1, 0, k, v, start_pos=0)
    gk, gv = cache.gather(1, 0)
    assert torch.equal(gk, k)
    assert torch.equal(gv, v)
    cache.check_invariants()


def test_fragmentation_report_skewed_lengths():
    report = fragmentation_report([8, 16, 64, 3], block_size=16, max_seq_len=128)
    assert report["paged_slots"] < report["static_slots"]
    assert report["paged_utilization"] > report["static_utilization"]
