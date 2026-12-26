# Benchmarks

Every figure in this document was produced by `python -m benchmarks.run` in this repository. Raw artifacts live in [`docs/benchmarks/`](benchmarks/). Nothing here is extrapolated from a different machine or a GPU.

## Hardware and software

| Item | Value |
|---|---|
| Timestamp (UTC) | 2026-12-24T03:16:02Z |
| CPU | Intel Xeon Processor, 4 physical / 4 logical cores |
| SIMD | AVX2, AVX-512F (from `/proc/cpuinfo`) |
| RAM | 16,780,632,064 bytes (~15.6 GiB) reported by the guest |
| GPU | none (`torch.cuda.is_available() == False`) |
| OS | Linux 6.12.120, glibc 2.39 |
| Python | 3.12.3 |
| PyTorch | 2.16.0+cpu, 4 threads |
| OpenMP | `OMP_NUM_THREADS=4` |
| Device benchmarked | **CPU only** |

`--device cuda` exists on the engine config and is unbenchmarked. No GPU throughput, latency, or memory number is claimed.

## Model

| Item | Value |
|---|---|
| ID | `HuggingFaceTB/SmolLM2-135M-Instruct` |
| Revision | `12fd25f77366fa6b3b4b768ec3050bf629380bac` |
| Parameters | 134,515,008 |
| Inference dtype | FP32 |
| HF reference attention | `eager` |

The Hub download succeeded in this environment.

## Reproduction

```bash
source .venv/bin/activate
make bench
# equivalent:
python -m benchmarks.run
```

The runner writes JSON/CSV under `docs/benchmarks/` and regenerates the SVG/PNG charts.

## Methodology

- **Correctness.** Same prompt `"The capital of France is"`, FP32, eager attention. Compare uncached kvserve logits to HuggingFace, cached prefill/decode logits to uncached and to HuggingFace, and 16 greedy tokens.
- **Single-stream throughput.** Warmup, then 32 greedy new tokens. HuggingFace `generate` vs kvserve offline paged decode. Same prompt, seed unused (greedy).
- **Continuous batching.** Concurrency `{1,2,4,8}`. Mixed output lengths `{8,16,24,12}` cycled across requests. `ignore_eos=True` so every request emits the requested number of tokens; otherwise early EOS would make concurrency points incomparable. Production serving still stops on EOS.
- **TTFT.** `first_token_time - arrival_time` per request.
- **ITL.** Successive `token_times` deltas, pooled across requests.
- **Percentiles.** Linear interpolation on the sorted sample (`benchmarks.run.percentile`).
- **Memory.** Eight live sequences with lengths `[7, 16, 31, 64, 3, 48, 12, 80]`, block size 16, static `max_seq_len=128`. Report reserved slots, utilization, and tensor bytes.
- **Quantization.** Per-channel INT8 and group-size-32 INT4 on attention/MLP linears. Embeddings stay FP32.
- **Perplexity.** `Salesforce/wikitext`, config `wikitext-2-raw-v1`, split `test`. Slice = first 256 tokens of concatenated non-empty test rows. Preview starts with `= Robert Boulter =`. Perplexity = `exp(mean NLL)` over 255 next-token predictions.
- **Ablation.** Same prompt, 16 new tokens, one change per row.

Peak process RSS recorded at the end of the throughput sweep: **3,480,928,256 bytes** (`throughput.json` → `peak_rss_bytes`).

## Correctness

Source: [`correctness.json`](benchmarks/correctness.json)

| Comparison | Max abs | Mean abs | Cosine |
|---|---|---|---|
| Uncached kvserve vs HF | 0.0 | 0.0 | 0.99999994 |
| Cached prefill vs uncached | 0.0 | 0.0 | 1.00000024 |
| Cached decode vs uncached | 1.84e-5 | 6.36e-6 | 1.0 |
| Cached decode vs HF | 1.84e-5 | 6.36e-6 | 1.0 |

Greedy 16-token continuations matched exactly:

> ` Paris. Paris is the largest city in France and the capital of the French department`

## Single-stream throughput

Source: [`throughput.json`](benchmarks/throughput.json)

| System | New tokens | Wall (s) | tok/s |
|---|---|---|---|
| HuggingFace eager `generate` | 32 | 0.695 | **46.04** |
| kvserve offline paged decode | 32 | 0.624 | **51.28** |

kvserve is slightly faster than HuggingFace on this CPU for single-stream greedy decode. The gap is small; both paths are weight-bandwidth bound.

## Continuous batching

Source: [`throughput.csv`](benchmarks/throughput.csv)

| Concurrency | tok/s | TTFT p50 | TTFT p95 | TTFT p99 | ITL p50 | ITL p95 | ITL p99 | Tokens | Wall (s) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 37.88 | 45.1 ms | 45.1 ms | 45.1 ms | 24.8 ms | 26.4 ms | 26.7 ms | 16 | 0.422 |
| 2 | 47.36 | 61.4 ms | 79.8 ms | 81.4 ms | 29.2 ms | 51.7 ms | 62.3 ms | 24 | 0.507 |
| 4 | 56.48 | 105.6 ms | 181.5 ms | 189.1 ms | 40.6 ms | 105.8 ms | 189.1 ms | 60 | 1.062 |
| 8 | 86.62 | 195.5 ms | 321.2 ms | 332.3 ms | 52.6 ms | 138.3 ms | 310.2 ms | 120 | 1.385 |

![Throughput vs concurrency](benchmarks/throughput_vs_concurrency.png)

![Latency percentiles](benchmarks/latency_percentiles.png)

**Wins.** Aggregate throughput rose from 37.88 tok/s at concurrency 1 to 86.62 tok/s at concurrency 8. Batching decode GEMMs across live sequences improves CPU utilization.

**Regressions / tails.** TTFT p99 grew from 45 ms to 332 ms. Later arrivals wait while the engine prefills earlier prompts and then shares decode steps. ITL p99 at concurrency 8 (310 ms) is much worse than p50 (53 ms): a prefill of a newly admitted request stalls the decode batch. That is the classic continuous-batching tradeoff on a small CPU.

**Serving overhead.** Concurrency-1 continuous batching (37.88 tok/s) is slower than offline decode (51.28 tok/s) because of the worker thread, 1–5 ms polling, and scheduler bookkeeping.

## Memory and fragmentation

Source: [`memory.json`](benchmarks/memory.json)

Lengths: `[7, 16, 31, 64, 3, 48, 12, 80]` · used slots = 261 · bytes/slot = 46,080

| Allocator | Reserved slots | Utilization | Waste | Live KV bytes |
|---|---|---|---|---|
| Paged, block=16 | 288 | 90.625% | 9.375% internal fragmentation | 13,271,040 |
| Static, max_seq_len=128 | 1024 | 25.488% | 74.512% unused reservation | 47,185,920 |

Paged allocation reserved **71.875% fewer slots** than static contiguous reservation.

![KV fragmentation](benchmarks/kv_fragmentation.png)

The paged *pool tensor* is larger than the live allocation (188.7 MiB for 256 preallocated blocks) because the pool is reserved up front. The operational win is how many sequences fit in a fixed RAM budget, not the size of the empty pool.

RSS barely moved after constructing the static cache (`rss_after_paged == rss_after_static` on this run) because the process already held model weights and allocator arenas. Slot accounting is the reliable fragmentation metric here; RSS is reported for completeness.

## Quantization and perplexity

Source: [`quantization.json`](benchmarks/quantization.json)

Eval slice: WikiText-2 raw test, first 256 tokens, 255 predictions.

| Mode | Perplexity | Δ vs FP32 | Logit max abs vs HF | Logit cosine vs HF | Accounted weight bytes |
|---|---|---|---|---|---|
| FP32 | 24.992 | — | 0.0 | 0.99999994 | 538,060,032 |
| INT8 | 25.165 | +0.173 | 1.029 | 0.99944 | 220,177,152 |
| INT4 | 28.998 | +4.005 | 11.065 | 0.94857 | 179,741,952 |

Layer-0 `q_proj` reconstruction: INT8 cosine 0.99995, INT4 cosine 0.99364.

C++ INT8 linear vs PyTorch dequant+matmul on a `[4, 576]` activation: max abs diff **1.24e-5**. Mean kernel time **0.060 ms** (C++) vs **0.195 ms** (dequant + matmul) on that microbenchmark.

![Quantization perplexity](benchmarks/quant_perplexity.png)

INT8 is nearly free in perplexity on this slice. INT4 is not: cosine vs HF logits drops to 0.949 and perplexity rises by 4.0. Embeddings remain FP32, so total bytes do not fall by 4× or 8×.

## Ablation

Source: [`ablation.csv`](benchmarks/ablation.csv) · prompt `"The capital of France is"` · 16 new tokens

| Step | Configuration | tok/s | Wall (s) |
|---|---|---|---|
| 1 | HF eager baseline | 47.04 | 0.340 |
| 2 | kvserve uncached recompute | 33.95 | 0.471 |
| 3 | kvserve paged KV cache | 51.18 | 0.313 |
| 4 | continuous batching, concurrency 4 | 61.67 | 0.973 |
| 5 | INT8 weights, dequant + FP32 matmul | 15.00 | 1.066 |
| 6 | INT8 weights, C++ AVX2/OpenMP GEMM | 62.59 | 0.256 |

![Ablation](benchmarks/ablation_throughput.png)

Reading the table:

1. HuggingFace is a strong CPU baseline; matching it is the correctness bar.
2. Dropping the KV cache costs ~17 tok/s on a 16-token decode.
3. Paged KV recovers and slightly exceeds the HF baseline on this prompt.
4. Continuous batching at concurrency 4 raises *aggregate* tok/s; wall time is longer because four requests run.
5. Naive INT8 is slower: dequant writes a full FP32 matrix every call.
6. The C++ INT8 GEMM is the fastest single-stream path in this ablation **and** uses less weight memory. That result is specific to this 135M model, 4-core CPU, and the current kernel; it is not a claim about GPU INT8 Tensor Cores.

## Roofline reading

Decode of one token rereads the linear weights. FP32 linears are 424,673,280 bytes. At 51 tok/s the engine streams on the order of 20+ GB/s of weight traffic if every step misses cache — comparable to a laptop/server DRAM roof, which is why decode does not look compute-bound. INT8 reduces that traffic, but only if the kernel does not first expand weights back to FP32.

Prefill of long prompts would move toward compute-bound GEMM. This suite keeps prompts short, so the reported numbers are decode-dominated.

## Docker

Docker 29.1.3 was available in the measurement environment. `docker build -t kvserve:cpu .` completed successfully (image id `f2de61cbe3f1`). A container smoke test imported `kvserve._C` and ran the block manager. The image is CPU-only (`Dockerfile`, `docker-compose.yml`). GPU serving is not part of this image.

## What these numbers are not

- Not GPU numbers.
- Not a claim that kvserve beats vLLM or TensorRT-LLM.
- Not a full WikiText-2 test-set perplexity; the slice is 256 tokens so the eval finishes on CPU.
- Not a substitute for a multi-minute soak test. The concurrency sweep is short by design so it can be re-run on a laptop-class CPU VM.
