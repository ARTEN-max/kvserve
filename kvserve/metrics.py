"""Prometheus metrics for the serving layer."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

REGISTRY = CollectorRegistry()

TTFT = Histogram(
    "kvserve_ttft_seconds",
    "Time to first token",
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
    registry=REGISTRY,
)
ITL = Histogram(
    "kvserve_itl_seconds",
    "Inter-token latency",
    buckets=(0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28),
    registry=REGISTRY,
)
QUEUE_DEPTH = Gauge("kvserve_queue_depth", "Waiting requests", registry=REGISTRY)
ACTIVE = Gauge("kvserve_active_sequences", "Running sequences", registry=REGISTRY)
WAITING = Gauge("kvserve_waiting_sequences", "Waiting sequences", registry=REGISTRY)
KV_UTIL = Gauge(
    "kvserve_kv_block_utilization",
    "Used KV slots / allocated KV slots",
    registry=REGISTRY,
)
KV_FREE_BLOCKS = Gauge("kvserve_kv_free_blocks", "Free KV blocks", registry=REGISTRY)
TOKENS = Counter("kvserve_generated_tokens_total", "Generated tokens", registry=REGISTRY)
REQUESTS = Counter(
    "kvserve_requests_total",
    "Requests by outcome",
    ["status"],
    registry=REGISTRY,
)
THROUGHPUT = Gauge(
    "kvserve_throughput_tokens_per_second",
    "Recent generated-token throughput",
    registry=REGISTRY,
)


def render_metrics() -> bytes:
    return generate_latest(REGISTRY)
