from __future__ import annotations

from kvserve import _C


def test_extension_metadata():
    assert _C.cpu_supports_avx2() in (True, False)
    assert _C.openmp_max_threads() >= 1


def test_block_stats_fields():
    mgr = _C.BlockManager(4, 8)
    mgr.allocate_sequence(1)
    mgr.append_tokens(1, 3)
    stats = mgr.stats()
    assert stats.num_blocks == 4
    assert stats.block_size == 8
    assert stats.used_slots == 3
    assert stats.allocated_blocks == 1
