# Architecture

This document is the component-level map of `kvserve`. Every shape and default below matches the code in this repository and the pinned SmolLM2-135M-Instruct checkpoint.

## 1. Model and tensor shapes

| Field | Value |
|---|---|
| Hub ID | `HuggingFaceTB/SmolLM2-135M-Instruct` |
| Revision | `12fd25f77366fa6b3b4b768ec3050bf629380bac` |
| Architecture | `LlamaForCausalLM` |
| Parameters | 134,515,008 |
| Layers | 30 |
| Hidden size | 576 |
| Intermediate (SwiGLU) | 1536 |
| Query heads / KV heads | 9 / 3 (GQA, 3 query heads share one KV head) |
| Head dim | 64 |
| Vocab | 49,152 |
| RoPE θ | 100,000 |
| RMSNorm ε | 1e-5 |
| Inference dtype | FP32 (checkpoint is stored as BF16; we upcast for CPU numerics) |
| Tied embeddings | yes (`lm_head.weight` is `embed_tokens.weight`) |

Weights are loaded with HuggingFace, then copied into `LlamaEngineModel`. The forward path in `kvserve/model.py` reimplements RMSNorm, RoPE, GQA attention, and SwiGLU so the KV cache and quantization hooks are explicit.

On the measured run, uncached logits matched HuggingFace eager FP32 with **max abs diff 0.0**. Cached decode vs HuggingFace differed by at most **1.84e-5**, which is ordinary FP32 accumulation noise. Greedy 16-token continuations matched exactly.

## 2. Prefill vs decode

**Prefill** consumes the whole prompt in one forward:

- GEMMs are `[T, H] × [H, H]` — compute grows with prompt length `T`.
- Causal attention is `O(T²)` in the prompt.
- Every layer writes `T` K/V vectors into the cache.

**Decode** consumes one new token:

- GEMMs are `[1, H] × [H, H]` — arithmetic intensity collapses; the step is weight-bandwidth bound on CPU.
- Attention reads the entire cached prefix: `O(T)` per layer.
- One new K/V slot is appended.

That is why a KV cache exists: without it, decode step `t` recomputes the prefix and costs `O(t²)` extra work. The ablation measured **33.95 tok/s** for uncached recompute versus **51.18 tok/s** for paged KV on the same 16-token prompt.

## 3. Paged KV-cache

### 3.1 Why paging

A static cache reserves `max_seq_len` slots per live sequence. If `max_seq_len=128` and eight sequences have lengths `[7, 16, 31, 64, 3, 48, 12, 80]`, the engine pins `8 × 128 = 1024` slots to hold 261 live tokens (25.5% utilization).

Paging splits the cache into fixed blocks of `B = 16` tokens. Sequence length `n` needs `ceil(n / B)` blocks. The same mix needs 288 slots (90.6% utilization). Internal fragmentation is only the unused tail of each sequence's last block: `(288 - 261) / 288 = 9.375%`.

External fragmentation does not appear: every free block is interchangeable.

### 3.2 Memory layout

C++ `BlockManager` owns metadata only:

- free list of physical block IDs
- `seq_id → {block_table, length}`
- used-slot counter and invariant checker

PyTorch owns the dense pool:

```
storage[physical_block, layer, {K=0,V=1}, kv_head, block_offset, head_dim]
shape = [num_blocks, 30, 2, 3, 16, 64]   # default block_size=16
```

Bytes per token slot, FP32:

```
30 layers × 2 (K,V) × 3 KV heads × 64 dim × 4 bytes = 46,080 bytes
```

Default pool: 512 blocks × 16 tokens × 46,080 ≈ 360 MiB reserved up front. The memory benchmark used a 256-block pool (188.7 MiB tensor) so the comparison stayed inside RAM.

### 3.3 Block-table indexing

Logical token `i` of a sequence maps to:

```
logical_block = i // block_size
offset        = i %  block_size
physical      = block_table[logical_block]
storage[physical, layer, :, :, offset, :]
```

`BlockManager::locate` implements this. Attention does **not** run a fused paged kernel on CPU. `PagedKVCache.gather` index-selects the sequence's physical blocks, concatenates them, and trims to `seq_len`. That gather is the CPU analogue of vLLM's block table walk; the subsequent attention is ordinary dense math.

### 3.4 Allocator invariants

`check_invariants()` asserts:

1. Free-list IDs are unique and in range.
2. Every allocated block belongs to exactly one sequence.
3. `len(block_table) == ceil(length / block_size)`.
4. `used_slots == sum(sequence lengths)`.
5. `allocated_blocks + free_blocks == num_blocks`.

`append_tokens` is transactional: if the free list cannot satisfy the new blocks, it throws `BlockExhaustedError` and leaves the sequence unchanged.

### 3.5 Exhaustion and preemption

When a decode step needs a new block and the free list is empty, the scheduler **preempts** the running sequence with the most generated tokens, returns its blocks, and puts it back on the waiting queue. Resume is **recompute**: prefill `prompt + generated[:-1]` to rebuild KV, then continue decode. That is the same recovery strategy vLLM uses when swap space is not configured.

## 4. Continuous batching

Static batching waits for the slowest sequence in the batch. Iteration-level scheduling (`kvserve/scheduler.py`) rebuilds the batch every step:

```
retire finished / cancelled
while a running sequence cannot grow by 1 token:
    preempt one victim
admit waiting requests while batch slots and KV blocks remain
prefill newly admitted (or recomputed) sequences
decode one token for sequences that already have a first token
sample, append, maybe finish on EOS / max_tokens / context limit
```

Backpressure:

- `max_queue_size` bounds waiting + running. `submit` returns `None` and the HTTP layer answers **429**.
- If KV blocks are insufficient, the request stays `WAITING` rather than crashing.
- Client disconnect calls `cancel`, which marks the sequence and frees blocks on the next retire.

Prefill and decode are **not** mixed inside one fused kernel. A step may prefill new arrivals and then decode the rest. That is simpler to verify and matches the "iteration-level" contract: admission happens between tokens, not between whole requests.

## 5. Quantization

Linear weights stay in FP32 for the quality baseline. Optional post-training quantization applies to every `nn.Linear` weight in attention and MLP. Embeddings, RMSNorm, and the tied LM head stay FP32.

### 5.1 INT8, per-output-channel, symmetric absmax

For row `o` of `W[out, in]`:

```
scale[o] = max( max_i |W[o,i]| / 127 , 1e-8 )
Q[o,i]   = clip( round(W[o,i] / scale[o]) , -127, 127 )
W_hat    = Q * scale[o]
```

Zero is exact. Per-row reconstruction error is at most `scale[o] / 2` plus rounding. On layer-0 `q_proj` the measured reconstruction cosine was **0.99995**.

GEMM:

```
Y[b,o] = scale[o] * sum_i X[b,i] * Q[o,i]
```

The C++ kernel uses AVX2 FMA over the inner dimension and OpenMP over output channels. The GIL is released for the duration of the kernel.

### 5.2 INT4, group-wise

Groups of 32 consecutive input features share a scale. Values live in `[-7, 7]` and pack two signed nibbles per byte. This halves weight storage versus INT8 again, at a larger accuracy cost.

### 5.3 What the CPU run actually showed

| Mode | Accounted weight bytes | WikiText-2 slice PPL | Decode path |
|---|---|---|---|
| FP32 | 538,060,032 | 24.99 | PyTorch matmul |
| INT8 + dequant | 220,177,152 | 25.16 | dequant then FP32 matmul, **15.00 tok/s** |
| INT8 + C++ GEMM | 220,177,152 | 25.16 | AVX2/OpenMP, **62.59 tok/s** |
| INT4 | 179,741,952 | 29.00 | dequant then FP32 matmul |

INT8 is a memory optimization first. Without a kernel that consumes INT8 weights directly, the extra dequant pass loses to FP32 BLAS. The C++ path exists so the ablation can show that distinction.

Accounted bytes still include the FP32 embedding table (113 MB). Quantizing only the linear layers is why INT4 total memory does not drop by 8×.

## 6. Serving, asyncio, and the GIL

`kvserve/server.py` is asyncio FastAPI. The model step is synchronous PyTorch/C++ and runs on a dedicated engine thread (`InferenceEngine._loop`).

```
HTTP coroutine  --submit-->  scheduler queues
engine thread   --step---->  prefill/decode, writes tokens onto Sequence
HTTP coroutine  --poll---->  SSE chunks or JSON body
```

Why a thread: a decode step holds the GIL only while Python bytecode runs. C++ quant kernels release the GIL. PyTorch CPU kernels also release the GIL during the heavy ops. The event loop stays free to accept `/healthz`, `/metrics`, and disconnects.

`/metrics` is Prometheus text:

- `kvserve_ttft_seconds`, `kvserve_itl_seconds`
- `kvserve_queue_depth`, `kvserve_active_sequences`, `kvserve_waiting_sequences`
- `kvserve_kv_block_utilization`, `kvserve_kv_free_blocks`
- `kvserve_generated_tokens_total`, `kvserve_throughput_tokens_per_second`

Timeouts return 504. Queue saturation returns 429. Disconnects cancel the sequence.

## 7. Complexity summary

| Operation | Time | Extra memory |
|---|---|---|
| Prefill length T | `O(L · T · H² + L · T² · H)` | `O(T)` KV slots |
| Decode one token, cache length T | `O(L · H² + L · T · H)` | +1 slot |
| Uncached decode step t | same as prefill of length t | no persistent KV |
| Block allocate / free | `O(blocks needed)` | O(1) metadata |
| Gather one sequence | `O(T · KV_heads · D)` copy | temporary dense K/V |
| INT8 quantize | `O(out · in)` | INT8 weights + FP32 scales |

`L=30`, `H=576`. On this 4-core CPU the decode roofline is weight bandwidth: each step rereads the linear weights (~425 MB FP32, ~107 MB INT8 linears) to produce one token per sequence.

## 8. CUDA

`EngineConfig.device` accepts `"cuda"`. If `torch.cuda.is_available()` is false, construction raises `RuntimeError`. No GPU numbers are reported in this repository. A CUDA port would replace the gather-then-attend path with a paged attention kernel (FlashAttention / Triton) and move the block pool onto device memory.

## 9. File-level map

| File | Responsibility |
|---|---|
| `cpp/src/block_manager.cpp` | Free list, block tables, invariants |
| `cpp/src/quant.cpp` | INT8/INT4 quant, dequant, GEMM |
| `cpp/src/bindings.cpp` | pybind11 module `kvserve._C` |
| `kvserve/cache.py` | Paged and static KV storage |
| `kvserve/model.py` | Llama forward, prefill, decode |
| `kvserve/scheduler.py` | Iteration-level state machine |
| `kvserve/engine.py` | Worker thread, sampling, metrics |
| `kvserve/server.py` | FastAPI routes |
| `benchmarks/run.py` | Measured eval harness |
