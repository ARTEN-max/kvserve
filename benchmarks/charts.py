"""Generate publication-quality charts from raw benchmark JSON."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "benchmarks"


def _load(name: str) -> dict:
    with open(DATA / name, encoding="utf-8") as f:
        return json.load(f)


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.3,
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
        }
    )


def plot_throughput(tp: dict) -> None:
    conc = [row["concurrency"] for row in tp["continuous_batching"]]
    kv = [row["throughput_tok_s"] for row in tp["continuous_batching"]]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(conc, kv, marker="o", linewidth=2, label="kvserve continuous batching")
    if tp.get("hf_single"):
        ax.axhline(
            tp["hf_single"]["throughput_tok_s"],
            linestyle="--",
            color="tab:orange",
            label="HF eager generate (concurrency 1)",
        )
    if tp.get("kvserve_single"):
        ax.axhline(
            tp["kvserve_single"]["throughput_tok_s"],
            linestyle=":",
            color="tab:green",
            label="kvserve offline decode (concurrency 1)",
        )
    ax.set_xlabel("Concurrency (in-flight requests)")
    ax.set_ylabel("Throughput (generated tokens / s)")
    ax.set_title("Decode throughput vs concurrency (CPU)")
    ax.set_xticks(conc)
    ax.legend()
    fig.tight_layout()
    fig.savefig(DATA / "throughput_vs_concurrency.png", dpi=160)
    fig.savefig(DATA / "throughput_vs_concurrency.svg")
    plt.close(fig)


def plot_latency(tp: dict) -> None:
    rows = tp["continuous_batching"]
    conc = [r["concurrency"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
    for key, label in (("ttft_p50_s", "p50"), ("ttft_p95_s", "p95"), ("ttft_p99_s", "p99")):
        axes[0].plot(conc, [r[key] * 1000 for r in rows], marker="o", label=label)
    axes[0].set_title("Time to first token")
    axes[0].set_xlabel("Concurrency")
    axes[0].set_ylabel("TTFT (ms)")
    axes[0].legend()
    for key, label in (("itl_p50_s", "p50"), ("itl_p95_s", "p95"), ("itl_p99_s", "p99")):
        axes[1].plot(conc, [r[key] * 1000 for r in rows], marker="o", label=label)
    axes[1].set_title("Inter-token latency")
    axes[1].set_xlabel("Concurrency")
    axes[1].set_ylabel("ITL (ms)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(DATA / "latency_percentiles.png", dpi=160)
    fig.savefig(DATA / "latency_percentiles.svg")
    plt.close(fig)


def plot_memory(mem: dict) -> None:
    labels = ["Paged KV", "Static contiguous"]
    slots = [mem["paged"]["allocated_slots"], mem["static"]["allocated_slots"]]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    bars = ax.bar(labels, slots, color=["#2a6f97", "#bc4749"])
    ax.set_ylabel("Reserved KV slots")
    ax.set_title("KV reservation under skewed sequence lengths")
    for b, v in zip(bars, slots):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{int(v)}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(DATA / "kv_fragmentation.png", dpi=160)
    fig.savefig(DATA / "kv_fragmentation.svg")
    plt.close(fig)


def plot_ablation(ab: dict) -> None:
    names = [row["name"] for row in ab["rows"]]
    vals = [row["throughput_tok_s"] for row in ab["rows"]]
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    ax.barh(names[::-1], vals[::-1], color="#386641")
    ax.set_xlabel("Throughput (tok/s)")
    ax.set_title("Ablation: decode throughput on CPU")
    fig.tight_layout()
    fig.savefig(DATA / "ablation_throughput.png", dpi=160)
    fig.savefig(DATA / "ablation_throughput.svg")
    plt.close(fig)


def plot_quant(q: dict) -> None:
    modes = [row["mode"] for row in q["rows"]]
    ppl = [row["perplexity"] for row in q["rows"]]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.bar(modes, ppl, color=["#2a6f97", "#e09f3e", "#9b2226"][: len(modes)])
    ax.set_ylabel("Perplexity")
    ax.set_title("WikiText-2 slice perplexity by weight dtype")
    fig.tight_layout()
    fig.savefig(DATA / "quant_perplexity.png", dpi=160)
    fig.savefig(DATA / "quant_perplexity.svg")
    plt.close(fig)


def main() -> None:
    _style()
    plot_throughput(_load("throughput.json"))
    plot_latency(_load("throughput.json"))
    plot_memory(_load("memory.json"))
    plot_ablation(_load("ablation.json"))
    plot_quant(_load("quantization.json"))
    print(f"wrote charts to {DATA}")


if __name__ == "__main__":
    main()
