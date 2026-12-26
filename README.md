# kvserve

**A readable C++/Python Transformer inference engine** for [`HuggingFaceTB/SmolLM2-135M-Instruct`](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct): paged KV cache, continuous batching, INT8/INT4 AVX2/OpenMP quantization, and an async FastAPI SSE server with Prometheus metrics.

Author: **Abdul Rahman**

Default checkpoint: `HuggingFaceTB/SmolLM2-135M-Instruct` @ `12fd25f77366fa6b3b4b768ec3050bf629380bac` · 134,515,008 parameters · Llama architecture · FP32 inference on CPU.

---

## Highlights

Measured on **2026-12-24** with `python -m benchmarks.run`. Hardware: Intel Xeon, 4 cores, AVX2/AVX-512, 16,780,632,064 bytes RAM (~15.6 GiB), **CPU only** (no GPU). Software: Python 3.12.3, PyTorch 2.16.0+cpu, 4 threads.

| Result | Measured value |
|---|---|
| FP32 logits vs HuggingFace | max abs **0.0**; 16-token greedy decode **exact match** |
| Paged KV utilization (skewed lengths) | **90.6%** vs **25.5%** static · reserved slots **1,024 → 288** |
| Continuous batching throughput | **37.88 → 86.62 tok/s** as concurrency rises **1 → 8** |
| INT8 weights | **538 MB → 220 MB** · WikiText-2 slice perplexity **24.99 → 25.16** |
| C++ INT8 GEMM vs dequant + FP32 matmul | **62.59 vs 15.00 tok/s** (**4.2×** faster decode) |

Raw JSON/CSV and charts: [`docs/benchmarks/`](docs/benchmarks/) · methodology: [`docs/benchmarks.md`](docs/benchmarks.md)

---

## Why this engine exists

LLM decode is usually **memory-bound** and **batch-hostile**. A naive server either:

1. reserves a contiguous KV buffer of `max_seq_len` for every request, wasting most of that RAM on short sequences, or
2. waits for a static batch to finish before admitting new work, which inflates tail latency.

`kvserve` implements the two systems ideas production engines (Orca, vLLM) actually use:

1. **Paged KV cache** — fixed-size 16-token blocks plus a per-sequence block table, so memory grows with tokens actually generated.
2. **Continuous (iteration-level) batching** — the running batch can change every decode step.

It also ships post-training INT8/INT4 weight quantization with C++ AVX2/OpenMP kernels, a custom Llama forward path verified against HuggingFace, and a FastAPI SSE server.

---

## Architecture

```mermaid
flowchart LR
  Client["Client / curl"] --> API["FastAPI\n/v1/completions SSE\n/healthz /readyz /metrics"]
  API --> Sched["Continuous batching\nscheduler"]
  Sched --> Eng["LlamaEngineModel\nprefill + decode"]
  Eng --> KV["Paged KV cache\nC++ BlockManager\n+ PyTorch storage"]
  Eng --> Q["Optional INT8/INT4\nC++ quant kernels"]
  Eng --> HF["HF tokenizer\n+ weight load"]
```

| Layer | Path | Role |
|---|---|---|
| C++ core | `cpp/` | Free-list block allocator, INT8/INT4 quant + GEMM, pybind11 |
| Engine | `kvserve/model.py`, `cache.py`, `scheduler.py`, `engine.py` | Forward path, paged cache, iteration-level scheduler |
| Serving | `kvserve/server.py` | Async SSE, HTTP 429 backpressure, Prometheus metrics |
| Eval | `benchmarks/` | Correctness, throughput, memory, ablation, charts |

The C++ `BlockManager` owns metadata only (free list, block tables, invariants). PyTorch owns the dense KV pool:

```
storage[physical_block, layer, {K=0,V=1}, kv_head, block_offset, head_dim]
shape = [num_blocks, 30, 2, 3, 16, 64]   # default block_size=16
```

Bytes per token slot, FP32: `30 × 2 × 3 × 64 × 4 = 46,080`.

Deep dive: [`docs/architecture.md`](docs/architecture.md)

---

## Measured results

All figures below come from the same CPU run. CUDA was **not** available and is **not** claimed. `--device cuda` is accepted by the engine config and raises a clean error when no GPU is present.

### Headline table

| Metric | Value |
|---|---|
| HF eager generate, 32 new tokens, concurrency 1 | **46.04 tok/s** |
| kvserve offline paged decode, same prompt | **51.28 tok/s** |
| Continuous batching, concurrency 1 | **37.88 tok/s** |
| Continuous batching, concurrency 8 | **86.62 tok/s** |
| TTFT p50 / p95 / p99 at concurrency 1 | **45.1 / 45.1 / 45.1 ms** |
| TTFT p50 / p95 / p99 at concurrency 8 | **195.5 / 321.2 / 332.3 ms** |
| ITL p50 / p95 / p99 at concurrency 1 | **24.8 / 26.4 / 26.7 ms** |
| ITL p50 / p95 / p99 at concurrency 8 | **52.6 / 138.3 / 310.2 ms** |
| Paged vs static KV slots, skewed lengths | **288 vs 1,024** (71.9% fewer reserved slots) |
| Uncached logits vs HuggingFace | max abs **0.0** |
| Cached decode logits vs HuggingFace | max abs **1.84e-5** |
| Greedy 16-token match vs HuggingFace | **exact** |
| WikiText-2 slice perplexity FP32 / INT8 / INT4 | **24.99 / 25.16 / 29.00** |
| Accounted weight bytes FP32 / INT8 / INT4 | **538 MB / 220 MB / 180 MB** |

### Throughput vs concurrency

![Throughput vs concurrency](docs/benchmarks/throughput_vs_concurrency.png)

Aggregate decode throughput rose from **37.88 tok/s** at concurrency 1 to **86.62 tok/s** at concurrency 8. HuggingFace eager generate on the same 32-token prompt measured **46.04 tok/s**; kvserve offline paged decode measured **51.28 tok/s**.

### Latency percentiles

![Latency percentiles](docs/benchmarks/latency_percentiles.png)

Continuous batching raises aggregate tok/s and tail latency together. TTFT p99 grew from **45.1 ms** to **332.3 ms**. ITL p99 at concurrency 8 (**310.2 ms**) is much higher than ITL p50 (**52.6 ms**): a newly admitted prefill stalls the decode batch on 4 CPU cores.

### KV fragmentation

![KV fragmentation](docs/benchmarks/kv_fragmentation.png)

On lengths `[7, 16, 31, 64, 3, 48, 12, 80]` (261 live tokens, `max_seq_len=128`, block size 16):

| Allocator | Reserved slots | Utilization | Live KV bytes |
|---|---|---|---|
| Paged, block=16 | **288** | **90.6%** | 13,271,040 |
| Static contiguous | **1,024** | **25.5%** | 47,185,920 |

Paged allocation reserved **71.9% fewer slots**. Internal fragmentation is the unused tail of each sequence's last block: `(288 − 261) / 288 = 9.375%`.

### Quantization and perplexity

![Quantization perplexity](docs/benchmarks/quant_perplexity.png)

Eval slice: WikiText-2 raw test, first 256 tokens, 255 next-token predictions. Embeddings, RMSNorm, and the tied LM head stay FP32.

| Mode | Perplexity | Accounted weight bytes | Decode path |
|---|---|---|---|
| FP32 | **24.99** | 538,060,032 | PyTorch matmul |
| INT8 + dequant | **25.16** | 220,177,152 | dequant then FP32 matmul, **15.00 tok/s** |
| INT8 + C++ GEMM | **25.16** | 220,177,152 | AVX2/OpenMP, **62.59 tok/s** |
| INT4 | **29.00** | 179,741,952 | dequant then FP32 matmul |

INT8 is nearly free in perplexity on this slice (`+0.17`). INT4 is not: perplexity rises by **4.01** and logit cosine vs HuggingFace falls to **0.949**.

On a `[4, 576]` INT8 linear microbenchmark, the C++ kernel took **0.060 ms** vs **0.195 ms** for dequant + matmul, with max abs diff **1.24e-5**.

### Ablation

![Ablation throughput](docs/benchmarks/ablation_throughput.png)

Same prompt `"The capital of France is"`, 16 new tokens, one change per row:

| Step | Configuration | tok/s |
|---|---|---|
| 1 | HF eager baseline | 47.04 |
| 2 | kvserve uncached recompute | 33.95 |
| 3 | kvserve paged KV cache | 51.18 |
| 4 | continuous batching, concurrency 4 | 61.67 |
| 5 | INT8 weights, dequant + FP32 matmul | 15.00 |
| 6 | INT8 weights, C++ AVX2/OpenMP GEMM | 62.59 |

### Honest tradeoffs from this run

- **Paged KV helps memory capacity.** Decode speed is still dominated by weight traffic on CPU.
- **Continuous batching raises aggregate tok/s and tail latency together.**
- **INT8 without a fused kernel is a memory win and a latency loss.** The C++ AVX2 INT8 GEMM recovered decode to 62.59 tok/s. The CLI `--quantization int8` path uses dequant + FP32 matmul unless `EngineConfig.use_cpp_kernels=True`.
- **The serving loop is slower than offline decode** (37.88 tok/s at concurrency 1 vs 51.28 tok/s offline) because of scheduler/thread handoff. That overhead amortizes as concurrency grows.

These numbers are **not** GPU results, **not** a claim that kvserve beats vLLM or TensorRT-LLM, and **not** a full WikiText-2 test-set perplexity.

---

## Quickstart

### Local build

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,bench]"

# C++ unit tests + pytest
make test

# Download the pinned checkpoint
python -m kvserve download

# Generate
python -m kvserve generate "What is a paged KV cache?" --max-new-tokens 48

# Serve
python -m kvserve serve --port 8000
```

Optional serve flags: `--quantization {none,int8,int4}`, `--max-batch-size`, `--num-kv-blocks`, `--device {cpu,cuda}`.

### Docker

```bash
docker build -t kvserve:cpu .
docker run --rm -p 8000:8000 kvserve:cpu

# or
docker compose up --build
```

The image is CPU-only (`Dockerfile`, `docker-compose.yml`). `docker build -t kvserve:cpu .` completed in the measurement environment.

---

## API

Start the server, then:

```bash
curl -s localhost:8000/healthz
curl -s localhost:8000/readyz
```

Non-streaming completion:

```bash
curl -s localhost:8000/v1/completions \
  -H 'content-type: application/json' \
  -d '{"prompt":"Name three primary colors.","max_tokens":24,"stream":false}'
```

Streaming SSE (`data:` chunks, then `data: [DONE]`):

```bash
curl -N localhost:8000/v1/completions \
  -H 'content-type: application/json' \
  -d '{"prompt":"Name three primary colors.","max_tokens":24,"stream":true}'
```

Prometheus metrics:

```bash
curl -s localhost:8000/metrics
```

`/metrics` exports TTFT/ITL histograms, queue depth, active/waiting sequences, KV block utilization, free KV blocks, generated tokens, and recent throughput. Queue saturation returns **HTTP 429**. Request timeout returns **504**. Client disconnect cancels the sequence and frees KV blocks on retire.

---

## Testing and benchmarks

```bash
source .venv/bin/activate

# 27 pytest checks + C++ BlockManager invariant tests
make test

# Full measured suite: writes docs/benchmarks/*.json, *.csv, *.svg, *.png
make bench
# equivalent:
python -m benchmarks.run

# Rebuild charts from existing artifacts
make charts
```

Correctness tests compare uncached logits, cached prefill/decode, and greedy tokens against HuggingFace. Scheduler tests cover admission, HTTP-facing backpressure, cancellation, and KV exhaustion.

---

## Repository map

```
cpp/                  C++ BlockManager, quant kernels, pybind11, C++ tests
kvserve/              Python engine, scheduler, FastAPI server
benchmarks/           Reproducible eval + chart generation
tests/                pytest: allocator, quant, scheduler, numerics, HTTP
docs/architecture.md  Memory math, block tables, scheduler loop, quantization
docs/benchmarks.md    Hardware, methodology, full tables, candid analysis
docs/benchmarks/      Raw JSON/CSV + SVG/PNG charts from the measured run
```

## Documentation

- [`docs/architecture.md`](docs/architecture.md) — memory math, block tables, scheduler loop, quantization, GIL boundary
- [`docs/benchmarks.md`](docs/benchmarks.md) — hardware, methodology, full tables, candid analysis

## License

MIT. See [`LICENSE`](LICENSE).
