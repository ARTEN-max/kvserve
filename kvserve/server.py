"""Async FastAPI serving layer with SSE completions, health, and metrics."""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from kvserve.config import EngineConfig
from kvserve.engine import InferenceEngine
from kvserve.metrics import REQUESTS, render_metrics
from kvserve.scheduler import SeqStatus

ENGINE: InferenceEngine | None = None


class CompletionRequest(BaseModel):
    prompt: str
    max_tokens: int = Field(default=32, ge=1, le=512)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    stream: bool = False
    use_chat_template: bool = True


def get_engine() -> InferenceEngine:
    if ENGINE is None:
        raise HTTPException(status_code=503, detail="engine not loaded")
    return ENGINE


def create_app(config: EngineConfig | None = None, engine: InferenceEngine | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        global ENGINE
        ENGINE = engine or InferenceEngine(config or EngineConfig())
        ENGINE.start()
        yield
        ENGINE.stop()
        ENGINE = None

    app = FastAPI(title="kvserve", version="0.1.0", lifespan=lifespan)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        eng = ENGINE
        if eng is None or not eng.ready:
            return JSONResponse({"status": "not_ready"}, status_code=503)
        return JSONResponse({"status": "ready", "model": eng.config.model_id})

    @app.get("/metrics")
    async def metrics() -> PlainTextResponse:
        eng = ENGINE
        if eng is not None:
            eng._publish_gauges()
        return PlainTextResponse(render_metrics().decode("utf-8"), media_type="text/plain")

    @app.post("/v1/completions")
    async def completions(body: CompletionRequest, request: Request) -> Any:
        eng = get_engine()
        seq = eng.submit(
            body.prompt,
            max_new_tokens=body.max_tokens,
            temperature=body.temperature,
            use_chat_template=body.use_chat_template,
        )
        if seq is None:
            REQUESTS.labels(status="rejected").inc()
            raise HTTPException(status_code=429, detail="queue saturated")

        timeout_s = eng.config.request_timeout_s
        deadline = time.perf_counter() + timeout_s

        async def wait_until_done() -> None:
            while not (seq.done() or seq.status == SeqStatus.FINISHED):
                if await request.is_disconnected():
                    eng.cancel(seq.seq_id)
                    REQUESTS.labels(status="cancelled").inc()
                    raise HTTPException(status_code=499, detail="client disconnected")
                if time.perf_counter() > deadline:
                    eng.cancel(seq.seq_id)
                    REQUESTS.labels(status="timeout").inc()
                    raise HTTPException(status_code=504, detail="request timed out")
                await asyncio.sleep(0.005)

        if not body.stream:
            await wait_until_done()
            text = eng.decode_tokens(seq.output_token_ids)
            REQUESTS.labels(status="ok").inc()
            return {
                "id": f"cmpl-{seq.seq_id}",
                "object": "text_completion",
                "model": eng.config.model_id,
                "choices": [
                    {
                        "index": 0,
                        "text": text,
                        "finish_reason": "stop"
                        if seq.status == SeqStatus.FINISHED
                        else seq.status.value,
                        "token_ids": seq.output_token_ids,
                    }
                ],
            }

        async def event_stream() -> AsyncIterator[bytes]:
            seen = 0
            try:
                while True:
                    if await request.is_disconnected():
                        eng.cancel(seq.seq_id)
                        REQUESTS.labels(status="cancelled").inc()
                        return
                    if time.perf_counter() > deadline:
                        eng.cancel(seq.seq_id)
                        REQUESTS.labels(status="timeout").inc()
                        yield b"data: {\"error\": \"timeout\"}\n\n"
                        return
                    if seq.num_generated > seen:
                        new_tokens = seq.output_token_ids[seen:]
                        seen = seq.num_generated
                        piece = eng.decode_tokens(new_tokens)
                        payload = {
                            "id": f"cmpl-{seq.seq_id}",
                            "object": "text_completion.chunk",
                            "choices": [{"index": 0, "text": piece, "token_ids": new_tokens}],
                        }
                        yield f"data: {json.dumps(payload)}\n\n".encode("utf-8")
                    if seq.done() or seq.status == SeqStatus.FINISHED:
                        yield b"data: [DONE]\n\n"
                        REQUESTS.labels(status="ok").inc()
                        return
                    await asyncio.sleep(0.005)
            except asyncio.CancelledError:
                eng.cancel(seq.seq_id)
                raise

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    return app


def app_factory() -> FastAPI:
    return create_app()
