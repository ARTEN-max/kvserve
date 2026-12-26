"""Engine and model configuration.

The default checkpoint is HuggingFaceTB/SmolLM2-135M-Instruct, pinned to a
specific revision so benchmarks and correctness checks are reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
# Snapshot resolved on first download in this environment. Loading always
# passes revision= so a later Hub update cannot silently change numbers.
MODEL_REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"

DeviceName = Literal["cpu", "cuda"]
QuantMode = Literal["none", "int8", "int4"]


@dataclass
class EngineConfig:
    model_id: str = MODEL_ID
    revision: str = MODEL_REVISION
    device: DeviceName = "cpu"
    dtype: str = "float32"
    block_size: int = 16
    num_kv_blocks: int = 512
    max_batch_size: int = 8
    max_queue_size: int = 32
    max_seq_len: int = 512
    max_new_tokens: int = 64
    quantization: QuantMode = "none"
    int4_group_size: int = 32
    use_cpp_kernels: bool = False
    attn_impl: Literal["eager", "sdpa"] = "sdpa"
    seed: int = 0
    request_timeout_s: float = 120.0
    eos_token_id: int = 2
    pad_token_id: int = 2
    extra: dict = field(default_factory=dict)

    def validate(self) -> None:
        if self.device not in ("cpu", "cuda"):
            raise ValueError(f"unsupported device: {self.device}")
        if self.block_size <= 0:
            raise ValueError("block_size must be positive")
        if self.num_kv_blocks <= 0:
            raise ValueError("num_kv_blocks must be positive")
        if self.max_batch_size <= 0:
            raise ValueError("max_batch_size must be positive")
        if self.quantization not in ("none", "int8", "int4"):
            raise ValueError(f"unsupported quantization: {self.quantization}")
