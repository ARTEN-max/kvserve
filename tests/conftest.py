from __future__ import annotations

import pytest

from kvserve.config import EngineConfig
from kvserve.engine import InferenceEngine


@pytest.fixture(scope="session")
def engine() -> InferenceEngine:
    cfg = EngineConfig(
        num_kv_blocks=256,
        block_size=16,
        max_batch_size=4,
        max_queue_size=8,
        max_seq_len=256,
        attn_impl="eager",
    )
    return InferenceEngine(cfg)
