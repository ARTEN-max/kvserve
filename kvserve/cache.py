"""Paged and static KV-cache implementations.

The C++ BlockManager owns allocation metadata (free list, block tables,
invariants). PyTorch owns the dense storage tensor:

    storage[physical_block, layer, 2, kv_head, block_offset, head_dim]

Index 0 of axis 2 is K, index 1 is V. Tokens of one sequence are *not*
contiguous in physical memory; attention gathers them through the block table.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch

from kvserve._C import BlockExhaustedError, BlockManager


@dataclass
class CacheStats:
    used_slots: int
    allocated_slots: int
    reserved_slots: int
    utilization: float
    internal_fragmentation: float
    bytes_allocated: int
    bytes_reserved: int


class PagedKVCache:
    """Block-paged KV cache shared by every live sequence."""

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        num_blocks: int,
        block_size: int,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> None:
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.dtype = dtype
        self.device = torch.device(device)
        self.manager = BlockManager(num_blocks, block_size)
        # One allocation for the whole pool. Shape is chosen so a physical
        # block is a contiguous [layers, 2, kv_heads, block, dim] slab.
        self.storage = torch.zeros(
            num_blocks,
            num_layers,
            2,
            num_kv_heads,
            block_size,
            head_dim,
            dtype=dtype,
            device=self.device,
        )

    def bytes_per_slot(self) -> int:
        # K and V, every layer, every KV head.
        return (
            self.num_layers
            * 2
            * self.num_kv_heads
            * self.head_dim
            * self.storage.element_size()
        )

    def allocate(self, seq_id: int) -> None:
        self.manager.allocate_sequence(seq_id)

    def free(self, seq_id: int) -> None:
        self.manager.free_sequence(seq_id)

    def preempt(self, seq_id: int) -> int:
        return int(self.manager.preempt(seq_id))

    def has(self, seq_id: int) -> bool:
        return bool(self.manager.has_sequence(seq_id))

    def seq_len(self, seq_id: int) -> int:
        return int(self.manager.seq_len(seq_id))

    def can_allocate(self, num_tokens: int) -> bool:
        return bool(self.manager.can_allocate(num_tokens))

    def can_grow(self, seq_id: int, extra_tokens: int) -> bool:
        return bool(self.manager.can_grow(seq_id, extra_tokens))

    def append_tokens(self, seq_id: int, num_tokens: int) -> None:
        self.manager.append_tokens(seq_id, num_tokens)

    def write(
        self,
        seq_id: int,
        layer_idx: int,
        key: torch.Tensor,
        value: torch.Tensor,
        start_pos: int,
    ) -> None:
        """Write K/V for tokens [start_pos, start_pos + T).

        key/value: [num_kv_heads, T, head_dim]
        The slots must already have been reserved with append_tokens.
        """
        if key.shape != value.shape:
            raise ValueError("key/value shape mismatch")
        _, t, _ = key.shape
        table = self.manager.block_table(seq_id)
        for i in range(t):
            pos = start_pos + i
            logical = pos // self.block_size
            offset = pos % self.block_size
            physical = int(table[logical])
            self.storage[physical, layer_idx, 0, :, offset, :] = key[:, i, :]
            self.storage[physical, layer_idx, 1, :, offset, :] = value[:, i, :]

    def gather(self, seq_id: int, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return contiguous K, V of shape [num_kv_heads, seq_len, head_dim]."""
        length = self.seq_len(seq_id)
        table = self.manager.block_table(seq_id)
        if length == 0:
            empty = torch.zeros(
                self.num_kv_heads, 0, self.head_dim, dtype=self.dtype, device=self.device
            )
            return empty, empty.clone()
        blocks = torch.tensor(table, dtype=torch.long, device=self.device)
        # [n_blocks, kv_heads, block, dim]
        k_blocks = self.storage[blocks, layer_idx, 0]
        v_blocks = self.storage[blocks, layer_idx, 1]
        # -> [kv_heads, n_blocks * block, dim] then trim to length
        k = k_blocks.permute(1, 0, 2, 3).reshape(self.num_kv_heads, -1, self.head_dim)
        v = v_blocks.permute(1, 0, 2, 3).reshape(self.num_kv_heads, -1, self.head_dim)
        return k[:, :length, :].contiguous(), v[:, :length, :].contiguous()

    def stats(self) -> CacheStats:
        s = self.manager.stats()
        slot_bytes = self.bytes_per_slot()
        return CacheStats(
            used_slots=int(s.used_slots),
            allocated_slots=int(s.allocated_slots),
            reserved_slots=int(s.num_blocks * s.block_size),
            utilization=float(s.utilization),
            internal_fragmentation=float(s.internal_fragmentation),
            bytes_allocated=int(s.allocated_slots) * slot_bytes,
            bytes_reserved=int(s.num_blocks * s.block_size) * slot_bytes,
        )

    def check_invariants(self) -> None:
        self.manager.check_invariants()


class StaticKVCache:
    """Contiguous per-sequence reservation of `max_seq_len` slots.

    This is the textbook KV cache: simple indexing, no block table, but every
    live sequence pins `max_seq_len` slots even if it only uses a handful.
    Used as the memory/fragmentation baseline against paged allocation.
    """

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        max_seqs: int,
        max_seq_len: int,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> None:
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.max_seqs = max_seqs
        self.max_seq_len = max_seq_len
        self.dtype = dtype
        self.device = torch.device(device)
        self.storage = torch.zeros(
            max_seqs,
            num_layers,
            2,
            num_kv_heads,
            max_seq_len,
            head_dim,
            dtype=dtype,
            device=self.device,
        )
        self._slot_of: dict[int, int] = {}
        self._free_slots = list(range(max_seqs - 1, -1, -1))
        self._len: dict[int, int] = {}

    def bytes_per_slot(self) -> int:
        return (
            self.num_layers
            * 2
            * self.num_kv_heads
            * self.head_dim
            * self.storage.element_size()
        )

    def allocate(self, seq_id: int) -> None:
        if seq_id in self._slot_of:
            raise ValueError("sequence already allocated")
        if not self._free_slots:
            raise BlockExhaustedError("static KV cache has no free sequence slots")
        self._slot_of[seq_id] = self._free_slots.pop()
        self._len[seq_id] = 0

    def free(self, seq_id: int) -> None:
        slot = self._slot_of.pop(seq_id, None)
        if slot is None:
            return
        self._len.pop(seq_id, None)
        self._free_slots.append(slot)

    def has(self, seq_id: int) -> bool:
        return seq_id in self._slot_of

    def seq_len(self, seq_id: int) -> int:
        return self._len[seq_id]

    def can_allocate(self, num_tokens: int) -> bool:
        return bool(self._free_slots) and num_tokens <= self.max_seq_len

    def can_grow(self, seq_id: int, extra_tokens: int) -> bool:
        return self._len[seq_id] + extra_tokens <= self.max_seq_len

    def append_tokens(self, seq_id: int, num_tokens: int) -> None:
        new_len = self._len[seq_id] + num_tokens
        if new_len > self.max_seq_len:
            raise BlockExhaustedError("static KV cache sequence length exceeded")
        self._len[seq_id] = new_len

    def write(
        self,
        seq_id: int,
        layer_idx: int,
        key: torch.Tensor,
        value: torch.Tensor,
        start_pos: int,
    ) -> None:
        slot = self._slot_of[seq_id]
        t = key.shape[1]
        self.storage[slot, layer_idx, 0, :, start_pos : start_pos + t, :] = key
        self.storage[slot, layer_idx, 1, :, start_pos : start_pos + t, :] = value

    def gather(self, seq_id: int, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        slot = self._slot_of[seq_id]
        length = self._len[seq_id]
        k = self.storage[slot, layer_idx, 0, :, :length, :]
        v = self.storage[slot, layer_idx, 1, :, :length, :]
        return k, v

    def stats(self) -> CacheStats:
        used = sum(self._len.values())
        reserved = len(self._slot_of) * self.max_seq_len
        util = 0.0 if reserved == 0 else used / reserved
        slot_bytes = self.bytes_per_slot()
        return CacheStats(
            used_slots=used,
            allocated_slots=reserved,
            reserved_slots=self.max_seqs * self.max_seq_len,
            utilization=util,
            internal_fragmentation=0.0 if reserved == 0 else 1.0 - util,
            bytes_allocated=reserved * slot_bytes,
            bytes_reserved=self.max_seqs * self.max_seq_len * slot_bytes,
        )


def fragmentation_report(
    lengths: Iterable[int],
    block_size: int,
    max_seq_len: int,
) -> dict[str, float]:
    """Closed-form comparison of paged vs static reservation for given lengths."""
    lengths = list(lengths)
    used = sum(lengths)
    paged_blocks = sum((n + block_size - 1) // block_size for n in lengths)
    paged_slots = paged_blocks * block_size
    static_slots = len(lengths) * max_seq_len
    return {
        "used_slots": float(used),
        "paged_slots": float(paged_slots),
        "static_slots": float(static_slots),
        "paged_utilization": 0.0 if paged_slots == 0 else used / paged_slots,
        "static_utilization": 0.0 if static_slots == 0 else used / static_slots,
        "paged_internal_fragmentation": 0.0
        if paged_slots == 0
        else 1.0 - used / paged_slots,
        "static_waste_fraction": 0.0
        if static_slots == 0
        else 1.0 - used / static_slots,
        "slot_savings_vs_static": 0.0
        if static_slots == 0
        else 1.0 - paged_slots / static_slots,
    }
