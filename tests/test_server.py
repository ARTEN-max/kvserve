from __future__ import annotations

import json

from fastapi.testclient import TestClient

from kvserve.server import create_app


def test_health_ready_metrics_and_completion(engine):
    app = create_app(engine=engine)
    with TestClient(app) as client:
        h = client.get("/healthz")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"
        r = client.get("/readyz")
        assert r.status_code == 200
        m = client.get("/metrics")
        assert m.status_code == 200
        body = m.text
        assert "kvserve_queue_depth" in body
        assert "kvserve_kv_block_utilization" in body
        resp = client.post(
            "/v1/completions",
            json={"prompt": "Say hello.", "max_tokens": 4, "stream": False},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["choices"][0]["text"] is not None
        assert len(data["choices"][0]["token_ids"]) >= 1


def test_sse_stream(engine):
    app = create_app(engine=engine)
    with TestClient(app) as client:
        with client.stream(
            "POST",
            "/v1/completions",
            json={"prompt": "Count to three.", "max_tokens": 4, "stream": True},
        ) as resp:
            assert resp.status_code == 200
            chunks = []
            for line in resp.iter_lines():
                if not line:
                    continue
                chunks.append(line)
                if line.strip() == "data: [DONE]":
                    break
        assert any(c.startswith("data: ") for c in chunks)
        assert chunks[-1].strip() == "data: [DONE]"


def test_queue_saturation_returns_429(engine):
    # Fill the waiting+running budget. max_queue_size is 8 on the fixture.
    app = create_app(engine=engine)
    with TestClient(app) as client:
        # Submit more concurrent requests than the queue allows by saturating
        # the scheduler directly, then hitting the endpoint.
        engine.scheduler.max_queue_size = 0
        resp = client.post(
            "/v1/completions",
            json={"prompt": "Hi", "max_tokens": 2, "stream": False},
        )
        engine.scheduler.max_queue_size = 8
        assert resp.status_code == 429
