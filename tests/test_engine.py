from __future__ import annotations

import time

from kvserve.config import EngineConfig
from kvserve.engine import InferenceEngine


def test_offline_generate_returns_tokens(engine):
    ids = engine.encode_prompt("Hello", use_chat_template=True)
    out = engine.generate_ids_offline(ids, max_new_tokens=6)
    assert 1 <= len(out) <= 6
    assert all(isinstance(t, int) for t in out)


def test_continuous_batching_two_requests(engine):
    engine.start()
    try:
        a = engine.submit("Say hi.", max_new_tokens=4)
        b = engine.submit("Say bye.", max_new_tokens=4)
        assert a is not None and b is not None
        deadline = time.time() + 60
        while time.time() < deadline:
            if a.num_generated >= 4 or a.done():
                if b.num_generated >= 4 or b.done():
                    break
            time.sleep(0.01)
        assert a.num_generated > 0
        assert b.num_generated > 0
    finally:
        engine.stop()


def test_cuda_flag_errors_cleanly_without_gpu():
    import torch

    if torch.cuda.is_available():
        return
    cfg = EngineConfig(device="cuda")
    try:
        InferenceEngine(cfg)
        raised = False
    except RuntimeError as exc:
        raised = True
        assert "cuda" in str(exc).lower() or "CUDA" in str(exc)
    assert raised
