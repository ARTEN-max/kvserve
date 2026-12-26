"""Iteration-level continuous batching scheduler.

Each engine step:
  1. Retire finished / cancelled sequences and free their KV blocks.
  2. If a running sequence cannot grow by one token, preempt (recompute)
     the longest running sequence and put it back on the waiting queue.
  3. Admit waiting requests while batch slots and KV blocks remain.
  4. Return the prefill set (newly admitted) and the decode set (already
     running sequences that still need tokens).

This is the Orca / vLLM scheduling idea: the batch composition can change
every decode iteration instead of waiting for a static batch to finish.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Deque

from kvserve.cache import PagedKVCache


class SeqStatus(str, Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


@dataclass
class Sequence:
    seq_id: int
    prompt_token_ids: list[int]
    max_new_tokens: int
    temperature: float = 0.0
    top_k: int = 0
    eos_token_id: int = 2
    ignore_eos: bool = False
    status: SeqStatus = SeqStatus.WAITING
    output_token_ids: list[int] = field(default_factory=list)
    arrival_time: float = field(default_factory=time.perf_counter)
    first_token_time: float | None = None
    token_times: list[float] = field(default_factory=list)
    finish_time: float | None = None
    error: str | None = None
    preempt_count: int = 0

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def num_generated(self) -> int:
        return len(self.output_token_ids)

    def all_token_ids(self) -> list[int]:
        return self.prompt_token_ids + self.output_token_ids

    def done(self) -> bool:
        return self.status in (SeqStatus.FINISHED, SeqStatus.CANCELLED, SeqStatus.REJECTED)


@dataclass
class ScheduleStep:
    prefill: list[Sequence]
    decode: list[Sequence]
    preempted: list[int]


class Scheduler:
    def __init__(
        self,
        cache: PagedKVCache,
        max_batch_size: int,
        max_queue_size: int,
        max_seq_len: int,
    ) -> None:
        self.cache = cache
        self.max_batch_size = max_batch_size
        self.max_queue_size = max_queue_size
        self.max_seq_len = max_seq_len
        self.waiting: Deque[Sequence] = deque()
        self.running: dict[int, Sequence] = {}
        self.finished: dict[int, Sequence] = {}
        self._next_id = 1

    def queue_depth(self) -> int:
        return len(self.waiting)

    def active_count(self) -> int:
        return len(self.running)

    def add_request(self, seq: Sequence) -> bool:
        """Enqueue a request. Returns False if the waiting queue is saturated."""
        live = len(self.waiting) + len(self.running)
        if live >= self.max_queue_size:
            seq.status = SeqStatus.REJECTED
            seq.error = "queue_saturated"
            return False
        if seq.prompt_len == 0:
            seq.status = SeqStatus.REJECTED
            seq.error = "empty_prompt"
            return False
        if seq.prompt_len + seq.max_new_tokens > self.max_seq_len:
            seq.status = SeqStatus.REJECTED
            seq.error = "sequence_too_long"
            return False
        seq.seq_id = self._next_id
        self._next_id += 1
        seq.status = SeqStatus.WAITING
        self.waiting.append(seq)
        return True

    def cancel(self, seq_id: int) -> bool:
        for seq in list(self.waiting):
            if seq.seq_id == seq_id:
                self.waiting.remove(seq)
                seq.status = SeqStatus.CANCELLED
                seq.finish_time = time.perf_counter()
                self.finished[seq_id] = seq
                return True
        seq = self.running.get(seq_id)
        if seq is not None:
            seq.status = SeqStatus.CANCELLED
            return True
        return False

    def _retire(self) -> None:
        done_ids = [
            sid
            for sid, seq in self.running.items()
            if seq.status in (SeqStatus.FINISHED, SeqStatus.CANCELLED)
        ]
        for sid in done_ids:
            seq = self.running.pop(sid)
            if self.cache.has(sid):
                self.cache.free(sid)
            seq.finish_time = seq.finish_time or time.perf_counter()
            self.finished[sid] = seq

    def _needed_blocks_for_admit(self, seq: Sequence) -> int:
        # Recompute after preemption re-prefills prompt + already generated tokens.
        return seq.prompt_len + seq.num_generated

    def _preempt_one(self) -> int | None:
        if not self.running:
            return None
        # Preempt the running sequence with the most generated tokens, then
        # the longest prompt. It keeps its output tokens and will re-prefill.
        victim = max(
            self.running.values(),
            key=lambda s: (s.num_generated, s.prompt_len, s.seq_id),
        )
        if self.cache.has(victim.seq_id):
            self.cache.preempt(victim.seq_id)
        victim.status = SeqStatus.WAITING
        victim.preempt_count += 1
        self.running.pop(victim.seq_id)
        self.waiting.appendleft(victim)
        return victim.seq_id

    def schedule(self) -> ScheduleStep:
        self._retire()
        preempted: list[int] = []

        # Ensure every running sequence can take one more decode token.
        progress = True
        while progress:
            progress = False
            for seq in list(self.running.values()):
                if seq.num_generated == 0:
                    continue  # still needs first decode after prefill this step
                if not self.cache.has(seq.seq_id):
                    continue
                if not self.cache.can_grow(seq.seq_id, 1):
                    victim = self._preempt_one()
                    if victim is None:
                        break
                    preempted.append(victim)
                    progress = True
                    break

        # Admit waiting requests.
        while self.waiting and len(self.running) < self.max_batch_size:
            seq = self.waiting[0]
            need_tokens = self._needed_blocks_for_admit(seq)
            if need_tokens > self.max_seq_len:
                self.waiting.popleft()
                seq.status = SeqStatus.REJECTED
                seq.error = "sequence_too_long"
                seq.finish_time = time.perf_counter()
                self.finished[seq.seq_id] = seq
                continue
            if not self.cache.can_allocate(need_tokens):
                break  # backpressure: leave the request waiting
            self.waiting.popleft()
            seq.status = SeqStatus.RUNNING
            self.running[seq.seq_id] = seq

        prefill = [s for s in self.running.values() if s.num_generated == 0 or not self.cache.has(s.seq_id)]
        decode = [
            s
            for s in self.running.values()
            if s.num_generated > 0 and self.cache.has(s.seq_id)
        ]
        return ScheduleStep(prefill=prefill, decode=decode, preempted=preempted)

    def on_token(self, seq: Sequence, token_id: int) -> None:
        now = time.perf_counter()
        if seq.first_token_time is None:
            seq.first_token_time = now
        seq.token_times.append(now)
        seq.output_token_ids.append(int(token_id))
        hit_eos = (not seq.ignore_eos) and int(token_id) == seq.eos_token_id
        hit_max = seq.num_generated >= seq.max_new_tokens
        hit_ctx = seq.prompt_len + seq.num_generated >= self.max_seq_len
        if hit_eos or hit_max or hit_ctx:
            seq.status = SeqStatus.FINISHED
            seq.finish_time = now

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)
