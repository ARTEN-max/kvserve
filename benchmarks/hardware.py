"""Collect hardware and software metadata for a benchmark run."""

from __future__ import annotations

import os
import platform
import sys
from datetime import datetime, timezone

import psutil
import torch


def collect_hardware() -> dict:
    vm = psutil.virtual_memory()
    cpu_model = platform.processor() or "unknown"
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    flags = ""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("flags"):
                    flags = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_model": cpu_model,
        "cpu_count_logical": os.cpu_count(),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "avx2": "avx2" in flags,
        "avx512f": "avx512f" in flags,
        "ram_total_bytes": int(vm.total),
        "ram_available_bytes": int(vm.available),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "cuda_available": bool(torch.cuda.is_available()),
        "device_benchmarked": "cpu",
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
    }
