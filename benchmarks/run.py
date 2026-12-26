"""One-command benchmark and correctness suite.

Every number written under docs/benchmarks/ comes from a real run of this
module on the current machine. Nothing is mocked or extrapolated.
"""

from __future__ import annotations

import csv
import json
import math
import os
import statistics
import time
from pathlib import Path

import psutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmarks.hardware import collect_hardware
from kvserve.cache import StaticKVCache, fragmentation_report
from kvserve.config import MODEL_ID, MODEL_REVISION, EngineConfig
from kvserve.engine import InferenceEngine
from kvserve.quant import quantize_weight, reconstruction_error

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "benchmarks"

PROMPTS = [
    "The capital of France is",
    "Write one sentence about photosynthesis.",
    "List three uses of a hash table.",
    "Explain what a mutex is in one sentence.",
    "What is 17 * 19?",
    "Name the largest ocean on Earth.",
    "Give a short definition of gradient descent.",
    "Why do transformers use residual connections?",
]

MIXED = [
    ("Hi", 8),
    ("The capital of France is", 16),
    ("Write a short paragraph about how paged attention reduces KV-cache waste.", 24),
    ("Explain continuous batching.", 12),
]


def percentile(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return xs[lo]
    return xs[lo] * (hi - k) + xs[hi] * (k - lo)


def rss_bytes() -> int:
    return int(psutil.Process().memory_info().rss)


def save_json(name: str, payload: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")


def save_csv(name: str, rows: list[dict]) -> None:
    if not rows:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def load_hf():
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        dtype=torch.float32,
        attn_implementation="eager",
    )
    model.eval()
    return tok, model


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        torch.nn.functional.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1)).item()
    )


@torch.inference_mode()
def run_correctness(engine: InferenceEngine, tok, hf) -> dict:
    prompt = "The capital of France is"
    ids = tok(prompt, return_tensors="pt").input_ids
    ref = hf(ids).logits
    uncached = engine.model.forward_uncached(ids)
    cache = engine.cache
    seq = 900001
    if cache.has(seq):
        cache.free(seq)
    last = engine.model.prefill(seq, ids[0], cache)
    # Compare last-token logits of cached prefill vs uncached.
    cached_last = last
    uncached_last = uncached[0, -1]
    ref_last = ref[0, -1]
    # One decode step vs full recompute.
    nxt = int(torch.argmax(cached_last).item())
    decode_logits = engine.model.decode([seq], torch.tensor([nxt]), cache)[0]
    full_ids = torch.cat([ids[0], torch.tensor([nxt])])
    uncached_decode = engine.model.forward_uncached(full_ids)[0, -1]
    hf_decode = hf(full_ids.unsqueeze(0)).logits[0, -1]
    cache.free(seq)

    greedy_ids = ids[0].tolist()
    kv_tokens = engine.generate_ids_offline(greedy_ids, max_new_tokens=16)
    hf_out = hf.generate(ids, max_new_tokens=16, do_sample=False)
    hf_tokens = hf_out[0, ids.shape[1] :].tolist()

    return {
        "prompt": prompt,
        "uncached_vs_hf": {
            "max_abs": float((uncached - ref).abs().max().item()),
            "mean_abs": float((uncached - ref).abs().mean().item()),
            "cosine": cosine(uncached, ref),
        },
        "cached_prefill_vs_uncached": {
            "max_abs": float((cached_last - uncached_last).abs().max().item()),
            "mean_abs": float((cached_last - uncached_last).abs().mean().item()),
            "cosine": cosine(cached_last, uncached_last),
        },
        "cached_decode_vs_uncached": {
            "max_abs": float((decode_logits - uncached_decode).abs().max().item()),
            "mean_abs": float((decode_logits - uncached_decode).abs().mean().item()),
            "cosine": cosine(decode_logits, uncached_decode),
        },
        "cached_decode_vs_hf": {
            "max_abs": float((decode_logits - hf_decode).abs().max().item()),
            "mean_abs": float((decode_logits - hf_decode).abs().mean().item()),
            "cosine": cosine(decode_logits, hf_decode),
        },
        "greedy_tokens_kvserve": kv_tokens,
        "greedy_tokens_hf": hf_tokens,
        "greedy_match": kv_tokens == hf_tokens,
        "kvserve_text": engine.decode_tokens(kv_tokens),
        "hf_text": tok.decode(hf_tokens, skip_special_tokens=True),
    }


@torch.inference_mode()
def sequence_nll(logits_fn, token_ids: list[int]) -> tuple[float, int]:
    ids = torch.tensor(token_ids, dtype=torch.long)
    logits = logits_fn(ids)  # [T, vocab] or [1, T, vocab]
    if logits.ndim == 3:
        logits = logits[0]
    logp = torch.log_softmax(logits[:-1].float(), dim=-1)
    target = ids[1:]
    nll = -logp.gather(1, target.unsqueeze(1)).squeeze(1)
    return float(nll.sum().item()), int(target.numel())


def load_wikitext_slice(tok, max_tokens: int = 512) -> dict:
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    texts = [t for t in ds["text"] if t and not t.isspace()]
    ids: list[int] = []
    for text in texts:
        ids.extend(tok.encode(text + "\n", add_special_tokens=False))
        if len(ids) >= max_tokens:
            break
    ids = ids[:max_tokens]
    return {
        "dataset": "Salesforce/wikitext",
        "config": "wikitext-2-raw-v1",
        "split": "test",
        "slice": f"first {max_tokens} tokens of concatenated non-empty test rows",
        "num_tokens": len(ids),
        "token_ids": ids,
        "preview": tok.decode(ids[:40]),
    }


def run_quantization(engine_fp32: InferenceEngine, tok, hf, wiki: dict) -> dict:
    prompt = "The capital of France is"
    ids = tok(prompt, return_tensors="pt").input_ids
    ref = hf(ids).logits
    rows = []
    # Weight reconstruction on one representative matrix.
    w = engine_fp32.model.layers[0].q_proj.fp32_weight
    recon = {}
    for mode in ("int8", "int4"):
        q = quantize_weight(w, mode, group_size=32)
        recon[mode] = reconstruction_error(w, q)

    def ppl_for(engine: InferenceEngine) -> dict:
        nll, n = sequence_nll(lambda x: engine.model.forward_uncached(x), wiki["token_ids"])
        return {"nll_sum": nll, "tokens": n, "perplexity": math.exp(nll / n)}

    fp32_ppl = ppl_for(engine_fp32)
    rows.append(
        {
            "mode": "fp32",
            "perplexity": fp32_ppl["perplexity"],
            "logit_max_abs_vs_hf": float(
                (engine_fp32.model.forward_uncached(ids) - ref).abs().max().item()
            ),
            "logit_mean_abs_vs_hf": float(
                (engine_fp32.model.forward_uncached(ids) - ref).abs().mean().item()
            ),
            "logit_cosine_vs_hf": cosine(engine_fp32.model.forward_uncached(ids), ref),
            "weight_bytes": engine_fp32.model.weight_bytes(),
        }
    )

    engines = {"fp32": engine_fp32}
    for mode in ("int8", "int4"):
        cfg = EngineConfig(quantization=mode, attn_impl="eager", use_cpp_kernels=False)
        eng = InferenceEngine(cfg)
        engines[mode] = eng
        logits = eng.model.forward_uncached(ids)
        ppl = ppl_for(eng)
        rows.append(
            {
                "mode": mode,
                "perplexity": ppl["perplexity"],
                "logit_max_abs_vs_hf": float((logits - ref).abs().max().item()),
                "logit_mean_abs_vs_hf": float((logits - ref).abs().mean().item()),
                "logit_cosine_vs_hf": cosine(logits, ref),
                "weight_bytes": eng.model.weight_bytes(),
                "layer0_q_proj_reconstruction": recon[mode],
            }
        )

    # C++ kernel vs PyTorch dequant path on INT8.
    cfg_cpp = EngineConfig(quantization="int8", attn_impl="eager", use_cpp_kernels=True)
    eng_cpp = InferenceEngine(cfg_cpp)
    x = torch.randn(4, engine_fp32.model.hidden_size)
    layer = engines["int8"].model.layers[0].q_proj
    t0 = time.perf_counter()
    for _ in range(50):
        layer.use_cpp_kernels = False
        _ = layer.forward(x)
    torch_path_s = (time.perf_counter() - t0) / 50
    cpp_layer = eng_cpp.model.layers[0].q_proj
    t0 = time.perf_counter()
    for _ in range(50):
        _ = cpp_layer.forward(x)
    cpp_path_s = (time.perf_counter() - t0) / 50
    y_torch = layer.forward(x)
    y_cpp = cpp_layer.forward(x)

    return {
        "dataset": {k: v for k, v in wiki.items() if k != "token_ids"},
        "rows": rows,
        "cpp_vs_torch_int8_linear": {
            "torch_dequant_matmul_s": torch_path_s,
            "cpp_gemm_int8_s": cpp_path_s,
            "max_abs_diff": float((y_torch - y_cpp).abs().max().item()),
            "mean_abs_diff": float((y_torch - y_cpp).abs().mean().item()),
        },
        "fp32_perplexity": fp32_ppl,
    }


def time_hf_generate(tok, hf, prompt: str, max_new: int) -> dict:
    ids = tok(prompt, return_tensors="pt")
    # warmup
    hf.generate(**ids, max_new_tokens=2, do_sample=False)
    t0 = time.perf_counter()
    out = hf.generate(**ids, max_new_tokens=max_new, do_sample=False)
    dt = time.perf_counter() - t0
    n = int(out.shape[1] - ids.input_ids.shape[1])
    return {
        "prompt": prompt,
        "max_new_tokens": max_new,
        "generated_tokens": n,
        "wall_s": dt,
        "throughput_tok_s": n / dt if dt > 0 else float("nan"),
        "text": tok.decode(out[0], skip_special_tokens=True),
    }


def time_kvserve_offline(engine: InferenceEngine, prompt: str, max_new: int) -> dict:
    ids = engine.tokenizer.encode(prompt, add_special_tokens=True)
    engine.generate_ids_offline(ids, max_new_tokens=2)
    rss0 = rss_bytes()
    t0 = time.perf_counter()
    out = engine.generate_ids_offline(ids, max_new_tokens=max_new)
    dt = time.perf_counter() - t0
    rss1 = rss_bytes()
    return {
        "prompt": prompt,
        "generated_tokens": len(out),
        "wall_s": dt,
        "throughput_tok_s": len(out) / dt if dt > 0 else float("nan"),
        "rss_before": rss0,
        "rss_after": rss1,
        "text": engine.decode_tokens(out),
    }


def run_continuous(engine: InferenceEngine, concurrency: int, max_new: int) -> dict:
    engine.start()
    prompts = [PROMPTS[i % len(PROMPTS)] for i in range(concurrency)]
    # Mixed lengths: override max_new per request using MIXED cycle when possible.
    reqs = []
    t_submit = time.perf_counter()
    for i, prompt in enumerate(prompts):
        n = MIXED[i % len(MIXED)][1] if concurrency > 1 else max_new
        n = min(n, max_new) if concurrency == 1 else n
        seq = engine.submit(
            prompt, max_new_tokens=n, use_chat_template=False, ignore_eos=True
        )
        if seq is None:
            raise RuntimeError("request rejected during benchmark")
        reqs.append(seq)
    deadline = time.perf_counter() + 180
    while time.perf_counter() < deadline:
        if all(s.done() or s.status.value == "finished" for s in reqs):
            break
        time.sleep(0.002)
    t_end = time.perf_counter()
    engine.stop()

    ttfts = []
    itls = []
    gen = 0
    per_req = []
    for s in reqs:
        gen += s.num_generated
        ttft = None
        if s.first_token_time is not None:
            ttft = s.first_token_time - s.arrival_time
            ttfts.append(ttft)
        req_itl = []
        for a, b in zip(s.token_times, s.token_times[1:]):
            req_itl.append(b - a)
            itls.append(b - a)
        per_req.append(
            {
                "seq_id": s.seq_id,
                "prompt_len": s.prompt_len,
                "generated": s.num_generated,
                "ttft_s": ttft,
                "status": s.status.value,
            }
        )
    wall = t_end - t_submit
    return {
        "concurrency": concurrency,
        "requests": len(reqs),
        "generated_tokens": gen,
        "wall_s": wall,
        "throughput_tok_s": gen / wall if wall > 0 else float("nan"),
        "ttft_p50_s": percentile(ttfts, 50),
        "ttft_p95_s": percentile(ttfts, 95),
        "ttft_p99_s": percentile(ttfts, 99),
        "itl_p50_s": percentile(itls, 50),
        "itl_p95_s": percentile(itls, 95),
        "itl_p99_s": percentile(itls, 99),
        "ttft_mean_s": statistics.mean(ttfts) if ttfts else float("nan"),
        "itl_mean_s": statistics.mean(itls) if itls else float("nan"),
        "per_request": per_req,
    }


def run_memory(engine: InferenceEngine) -> dict:
    lengths = [7, 16, 31, 64, 3, 48, 12, 80]
    block_size = engine.config.block_size
    max_seq_len = 128
    report = fragmentation_report(lengths, block_size=block_size, max_seq_len=max_seq_len)

    # Materialize both caches and record actual tensor bytes + RSS delta.
    rss_before = rss_bytes()
    paged = engine.cache
    # Use a fresh paged pool sized for the experiment.
    from kvserve.cache import PagedKVCache

    paged = PagedKVCache(
        engine.model.num_layers,
        engine.model.num_kv_heads,
        engine.model.head_dim,
        num_blocks=256,
        block_size=block_size,
    )
    for i, n in enumerate(lengths):
        paged.allocate(i)
        paged.append_tokens(i, n)
    paged_stats = paged.stats()
    rss_paged = rss_bytes()

    static = StaticKVCache(
        engine.model.num_layers,
        engine.model.num_kv_heads,
        engine.model.head_dim,
        max_seqs=len(lengths),
        max_seq_len=max_seq_len,
    )
    for i, n in enumerate(lengths):
        static.allocate(i)
        static.append_tokens(i, n)
    static_stats = static.stats()
    rss_static = rss_bytes()

    return {
        "lengths": lengths,
        "block_size": block_size,
        "max_seq_len_static": max_seq_len,
        "closed_form": report,
        "paged": {
            "used_slots": paged_stats.used_slots,
            "allocated_slots": paged_stats.allocated_slots,
            "utilization": paged_stats.utilization,
            "internal_fragmentation": paged_stats.internal_fragmentation,
            "bytes_allocated": paged_stats.bytes_allocated,
            "tensor_bytes": int(paged.storage.numel() * paged.storage.element_size()),
        },
        "static": {
            "used_slots": static_stats.used_slots,
            "allocated_slots": static_stats.allocated_slots,
            "utilization": static_stats.utilization,
            "waste_fraction": static_stats.internal_fragmentation,
            "bytes_allocated": static_stats.bytes_allocated,
            "tensor_bytes": int(static.storage.numel() * static.storage.element_size()),
        },
        "rss_before": rss_before,
        "rss_after_paged": rss_paged,
        "rss_after_static": rss_static,
        "bytes_per_slot": paged.bytes_per_slot(),
    }


def run_ablation(tok, hf, wiki_unused=None) -> dict:
    prompt = "The capital of France is"
    max_new = 16
    rows = []

    hf_t = time_hf_generate(tok, hf, prompt, max_new)
    rows.append(
        {
            "step": 1,
            "name": "1. HF eager baseline",
            "throughput_tok_s": hf_t["throughput_tok_s"],
            "wall_s": hf_t["wall_s"],
            "notes": "HuggingFace generate, eager attention, FP32, KV cache on",
        }
    )

    # Uncached kvserve: recompute full prefix every token.
    eng = InferenceEngine(EngineConfig(attn_impl="eager"))
    ids = tok(prompt, return_tensors="pt").input_ids[0].tolist()
    # warmup
    _ = eng.model.forward_uncached(torch.tensor(ids))
    t0 = time.perf_counter()
    tokens = list(ids)
    generated = []
    for _ in range(max_new):
        logits = eng.model.forward_uncached(torch.tensor(tokens))[0, -1]
        nxt = int(torch.argmax(logits).item())
        generated.append(nxt)
        tokens.append(nxt)
        if nxt == eng.config.eos_token_id:
            break
    wall = time.perf_counter() - t0
    rows.append(
        {
            "step": 2,
            "name": "2. kvserve uncached recompute",
            "throughput_tok_s": len(generated) / wall,
            "wall_s": wall,
            "notes": "Full prefix recompute every decode step, no KV cache",
        }
    )

    cached = time_kvserve_offline(eng, prompt, max_new)
    rows.append(
        {
            "step": 3,
            "name": "3. kvserve paged KV cache",
            "throughput_tok_s": cached["throughput_tok_s"],
            "wall_s": cached["wall_s"],
            "notes": "Paged block manager + custom forward, single sequence",
        }
    )

    # Continuous batching at concurrency 4.
    eng_cb = InferenceEngine(EngineConfig(attn_impl="sdpa", max_batch_size=4, max_queue_size=16))
    cb = run_continuous(eng_cb, concurrency=4, max_new=16)
    rows.append(
        {
            "step": 4,
            "name": "4. continuous batching (c=4)",
            "throughput_tok_s": cb["throughput_tok_s"],
            "wall_s": cb["wall_s"],
            "notes": "Iteration-level scheduler, 4 concurrent requests",
        }
    )

    eng8 = InferenceEngine(EngineConfig(quantization="int8", attn_impl="eager"))
    q8 = time_kvserve_offline(eng8, prompt, max_new)
    rows.append(
        {
            "step": 5,
            "name": "5. INT8 weight quantization",
            "throughput_tok_s": q8["throughput_tok_s"],
            "wall_s": q8["wall_s"],
            "notes": "Per-channel INT8 weights, dequant + FP32 matmul",
        }
    )

    eng8c = InferenceEngine(
        EngineConfig(quantization="int8", attn_impl="eager", use_cpp_kernels=True)
    )
    q8c = time_kvserve_offline(eng8c, prompt, max_new)
    rows.append(
        {
            "step": 6,
            "name": "6. INT8 + C++ GEMM kernels",
            "throughput_tok_s": q8c["throughput_tok_s"],
            "wall_s": q8c["wall_s"],
            "notes": "Same INT8 weights, C++ AVX2/OpenMP GEMM instead of dequant+matmul",
        }
    )
    return {"prompt": prompt, "max_new_tokens": max_new, "rows": rows}


def main() -> None:
    torch.set_num_threads(os.cpu_count() or 4)
    OUT.mkdir(parents=True, exist_ok=True)
    hardware = collect_hardware()
    save_json("hardware.json", hardware)

    print("loading HF reference and kvserve FP32 engine...")
    tok, hf = load_hf()
    engine = InferenceEngine(EngineConfig(attn_impl="eager", max_batch_size=8, max_queue_size=32))

    print("correctness...")
    correctness = run_correctness(engine, tok, hf)
    save_json("correctness.json", correctness)

    print("wikitext slice + quantization / perplexity...")
    wiki = load_wikitext_slice(tok, max_tokens=256)
    save_json("wikitext_slice.json", {k: v for k, v in wiki.items() if k != "token_ids"})
    quant = run_quantization(engine, tok, hf, wiki)
    save_json("quantization.json", quant)
    save_csv(
        "quantization.csv",
        [
            {
                "mode": r["mode"],
                "perplexity": r["perplexity"],
                "logit_max_abs_vs_hf": r["logit_max_abs_vs_hf"],
                "logit_mean_abs_vs_hf": r["logit_mean_abs_vs_hf"],
                "logit_cosine_vs_hf": r["logit_cosine_vs_hf"],
                "total_weight_bytes": r["weight_bytes"]["total_bytes"],
            }
            for r in quant["rows"]
        ],
    )

    print("single-stream throughput...")
    hf_single = time_hf_generate(tok, hf, PROMPTS[0], 32)
    kv_single = time_kvserve_offline(engine, PROMPTS[0], 32)

    print("continuous batching concurrency sweep...")
    cb_rows = []
    for c in (1, 2, 4, 8):
        eng_c = InferenceEngine(
            EngineConfig(attn_impl="sdpa", max_batch_size=c, max_queue_size=32)
        )
        row = run_continuous(eng_c, concurrency=c, max_new=16)
        cb_rows.append(row)
        print(f"  c={c} tok/s={row['throughput_tok_s']:.2f} ttft_p50={row['ttft_p50_s']:.3f}s")

    throughput = {
        "hf_single": hf_single,
        "kvserve_single": kv_single,
        "continuous_batching": cb_rows,
        "peak_rss_bytes": rss_bytes(),
    }
    save_json("throughput.json", throughput)
    save_csv(
        "throughput.csv",
        [
            {
                "concurrency": r["concurrency"],
                "throughput_tok_s": r["throughput_tok_s"],
                "ttft_p50_s": r["ttft_p50_s"],
                "ttft_p95_s": r["ttft_p95_s"],
                "ttft_p99_s": r["ttft_p99_s"],
                "itl_p50_s": r["itl_p50_s"],
                "itl_p95_s": r["itl_p95_s"],
                "itl_p99_s": r["itl_p99_s"],
                "generated_tokens": r["generated_tokens"],
                "wall_s": r["wall_s"],
            }
            for r in cb_rows
        ],
    )

    print("memory / fragmentation...")
    memory = run_memory(engine)
    save_json("memory.json", memory)

    print("ablation...")
    ablation = run_ablation(tok, hf)
    save_json("ablation.json", ablation)
    save_csv("ablation.csv", ablation["rows"])

    print("charts...")
    from benchmarks.charts import main as chart_main

    chart_main()
    print("done. results in", OUT)


if __name__ == "__main__":
    main()
