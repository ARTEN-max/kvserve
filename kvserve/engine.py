"""Inference engine: model + paged cache + continuous-batching loop."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Iterator

import torch
from transformers import AutoTokenizer

from kvserve.cache import PagedKVCache
from kvserve.config import EngineConfig
from kvserve.metrics import ACTIVE, ITL, KV_FREE_BLOCKS, KV_UTIL, QUEUE_DEPTH, THROUGHPUT, TOKENS, TTFT, WAITING
from kvserve.model import LlamaEngineModel
from kvserve.sampling import sample_logits
from kvserve.scheduler import Scheduler, SeqStatus, Sequence


@dataclass
class GenerationResult:
    text: str
    token_ids: list[int]
    prompt_token_ids: list[int]
    ttft_s: float | None
    itl_s: list[float]
    finish_reason: str


class InferenceEngine:
    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()
        self.config.validate()
        if self.config.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        torch.manual_seed(self.config.seed)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_id, revision=self.config.revision
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = LlamaEngineModel(self.config)
        self.cache = PagedKVCache(
            num_layers=self.model.num_layers,
            num_kv_heads=self.model.num_kv_heads,
            head_dim=self.model.head_dim,
            num_blocks=self.config.num_kv_blocks,
            block_size=self.config.block_size,
            dtype=torch.float32,
            device=self.config.device,
        )
        self.scheduler = Scheduler(
            cache=self.cache,
            max_batch_size=self.config.max_batch_size,
            max_queue_size=self.config.max_queue_size,
            max_seq_len=self.config.max_seq_len,
        )
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._stop = False
        self._worker: threading.Thread | None = None
        self._token_listeners: dict[int, list] = {}
        self._tokens_window = 0
        self._window_t0 = time.perf_counter()
        self.ready = True

    def start(self) -> None:
        if self._worker is not None:
            return
        self._stop = False
        self._worker = threading.Thread(target=self._loop, name="kvserve-engine", daemon=True)
        self._worker.start()

    def stop(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify_all()
        if self._worker is not None:
            self._worker.join(timeout=5)
            self._worker = None

    def encode_prompt(self, prompt: str, use_chat_template: bool = True) -> list[int]:
        if use_chat_template and getattr(self.tokenizer, "chat_template", None):
            text = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            ids = self.tokenizer.encode(text, add_special_tokens=False)
        else:
            ids = self.tokenizer.encode(prompt, add_special_tokens=True)
        return list(ids)

    def decode_tokens(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)

    def submit(
        self,
        prompt: str,
        max_new_tokens: int | None = None,
        temperature: float = 0.0,
        top_k: int = 0,
        use_chat_template: bool = True,
        ignore_eos: bool = False,
    ) -> Sequence | None:
        token_ids = self.encode_prompt(prompt, use_chat_template=use_chat_template)
        seq = Sequence(
            seq_id=-1,
            prompt_token_ids=token_ids,
            max_new_tokens=max_new_tokens or self.config.max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            eos_token_id=self.config.eos_token_id,
            ignore_eos=ignore_eos,
        )
        with self._cv:
            ok = self.scheduler.add_request(seq)
            self._cv.notify_all()
        return seq if ok else None

    def cancel(self, seq_id: int) -> None:
        with self._cv:
            self.scheduler.cancel(seq_id)
            self._cv.notify_all()

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        use_chat_template: bool = True,
    ) -> GenerationResult:
        tokens: list[int] = []
        for tok in self.generate_stream(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            use_chat_template=use_chat_template,
        ):
            tokens.append(tok)
        # Reconstruct timing from the finished sequence if still available.
        return GenerationResult(
            text=self.decode_tokens(tokens),
            token_ids=tokens,
            prompt_token_ids=self.encode_prompt(prompt, use_chat_template),
            ttft_s=None,
            itl_s=[],
            finish_reason="stop",
        )

    def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        use_chat_template: bool = True,
        timeout_s: float | None = None,
    ) -> Iterator[int]:
        self.start()
        seq = self.submit(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            use_chat_template=use_chat_template,
        )
        if seq is None:
            raise RuntimeError("queue_saturated")
        deadline = time.perf_counter() + (timeout_s or self.config.request_timeout_s)
        seen = 0
        while True:
            if time.perf_counter() > deadline:
                self.cancel(seq.seq_id)
                raise TimeoutError("request timed out")
            if seq.num_generated > seen:
                for tok in seq.output_token_ids[seen:]:
                    yield tok
                seen = seq.num_generated
            if seq.done() or seq.status == SeqStatus.FINISHED:
                # Drain any last tokens.
                if seq.num_generated > seen:
                    for tok in seq.output_token_ids[seen:]:
                        yield tok
                return
            time.sleep(0.001)

    def generate_ids_offline(
        self,
        prompt_ids: list[int],
        max_new_tokens: int,
        temperature: float = 0.0,
    ) -> list[int]:
        """Single-sequence greedy/sampled decode without the worker thread.

        Used by correctness tests and the benchmark harness so timings are
        not mixed with server scheduling.
        """
        cache = self.cache
        seq_id = 10_000_000
        if cache.has(seq_id):
            cache.free(seq_id)
        input_ids = torch.tensor(prompt_ids, dtype=torch.long)
        logits = self.model.prefill(seq_id, input_ids, cache)
        out: list[int] = []
        for _ in range(max_new_tokens):
            token = int(sample_logits(logits, temperature=temperature).item())
            out.append(token)
            if token == self.config.eos_token_id:
                break
            logits = self.model.decode(
                [seq_id], torch.tensor([token], dtype=torch.long), cache
            )[0]
        cache.free(seq_id)
        return out

    def _publish_gauges(self) -> None:
        stats = self.cache.stats()
        QUEUE_DEPTH.set(self.scheduler.queue_depth())
        WAITING.set(self.scheduler.queue_depth())
        ACTIVE.set(self.scheduler.active_count())
        KV_UTIL.set(stats.utilization)
        KV_FREE_BLOCKS.set(self.cache.manager.num_free_blocks())
        now = time.perf_counter()
        dt = now - self._window_t0
        if dt >= 1.0:
            THROUGHPUT.set(self._tokens_window / dt)
            self._tokens_window = 0
            self._window_t0 = now

    def _step(self) -> bool:
        plan = self.scheduler.schedule()
        if not plan.prefill and not plan.decode:
            return False

        for seq in plan.prefill:
            # Fresh request: prefill the prompt and sample the first token.
            # Recompute after preemption: rebuild KV for prompt + generated[:-1]
            # and do not sample again; the next decode step consumes the last
            # generated token.
            if seq.num_generated == 0:
                ids = list(seq.prompt_token_ids)
            else:
                ids = seq.prompt_token_ids + seq.output_token_ids[:-1]
                if not ids:
                    ids = list(seq.prompt_token_ids)
            if self.cache.has(seq.seq_id):
                self.cache.free(seq.seq_id)
            if not self.cache.can_allocate(len(ids)):
                # Lost the race for blocks after schedule(); put it back.
                seq.status = SeqStatus.WAITING
                self.scheduler.running.pop(seq.seq_id, None)
                self.scheduler.waiting.appendleft(seq)
                continue
            logits = self.model.prefill(
                seq.seq_id, torch.tensor(ids, dtype=torch.long), self.cache
            )
            if seq.num_generated > 0:
                continue
            token = int(
                sample_logits(logits, temperature=seq.temperature, top_k=seq.top_k).item()
            )
            self.scheduler.on_token(seq, token)
            TOKENS.inc()
            self._tokens_window += 1
            if seq.first_token_time is not None:
                TTFT.observe(seq.first_token_time - seq.arrival_time)

        if plan.decode:
            seq_ids = [s.seq_id for s in plan.decode]
            last_tokens = torch.tensor(
                [s.output_token_ids[-1] for s in plan.decode], dtype=torch.long
            )
            logits = self.model.decode(seq_ids, last_tokens, self.cache)
            for i, seq in enumerate(plan.decode):
                token = int(
                    sample_logits(
                        logits[i], temperature=seq.temperature, top_k=seq.top_k
                    ).item()
                )
                prev = seq.token_times[-1] if seq.token_times else None
                self.scheduler.on_token(seq, token)
                TOKENS.inc()
                self._tokens_window += 1
                if prev is not None:
                    ITL.observe(seq.token_times[-1] - prev)

        self.scheduler._retire()
        self._publish_gauges()
        return True

    def _loop(self) -> None:
        while True:
            with self._cv:
                while not self._stop and not self.scheduler.has_work():
                    self._cv.wait(timeout=0.05)
                if self._stop:
                    return
            try:
                self._step()
            except Exception as exc:  # noqa: BLE001 — keep the worker alive
                # Fail running sequences rather than killing the server.
                with self._cv:
                    for seq in list(self.scheduler.running.values()):
                        seq.status = SeqStatus.CANCELLED
                        seq.error = str(exc)
                    self.scheduler._retire()
                time.sleep(0.01)
