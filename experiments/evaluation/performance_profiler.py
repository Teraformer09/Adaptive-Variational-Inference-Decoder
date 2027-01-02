"""High-Resolution Layer Performance & Memory Profiler (AVID V4.2)."""

from __future__ import annotations

import os
import platform
import time
import tracemalloc
from contextlib import contextmanager
from typing import Dict, Iterator, List

import numpy as np


class PerformanceProfiler:
    def __init__(self) -> None:
        self.samples_ms: Dict[str, List[float]] = {}
        self.peak_bytes: Dict[str, int] = {}

    @contextmanager
    def measure(self, label: str, *, track_memory: bool = False) -> Iterator[None]:
        if track_memory:
            tracemalloc.start()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.samples_ms.setdefault(label, []).append(elapsed_ms)
            if track_memory:
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                self.peak_bytes[label] = max(self.peak_bytes.get(label, 0), int(peak))

    def summary(self) -> Dict[str, object]:
        stats_out: Dict[str, Dict[str, float]] = {}
        for label, vals in sorted(self.samples_ms.items()):
            arr = np.asarray(vals, dtype=np.float64)
            stats_out[label] = {
                "n": float(arr.size),
                "median_ms": float(np.median(arr)),
                "iqr_ms": float(np.quantile(arr, 0.75) - np.quantile(arr, 0.25)),
                "p95_ms": float(np.quantile(arr, 0.95)),
                "p99_ms": float(np.quantile(arr, 0.99)),
                "mean_ms": float(np.mean(arr)),
                "peak_bytes": float(self.peak_bytes.get(label, 0)),
            }
        return {
            "host": {"platform": platform.platform(), "arch": platform.machine(), "cpus": os.cpu_count()},
            "layers": stats_out,
        }
