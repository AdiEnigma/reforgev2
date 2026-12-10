"""Category J: Per-stage runtime and resource profiling utilities."""
from __future__ import annotations

from contextlib import contextmanager
import time
from typing import Any, Iterator

import numpy as np


class StageTimer:
    """Lightweight wall-clock profiler for pipeline stages."""

    def __init__(self) -> None:
        self.stages: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.stages[name] = self.stages.get(name, 0.0) + (time.perf_counter() - t0)

    def total(self) -> float:
        return float(sum(self.stages.values()))


def get_process_memory_mb() -> float | None:
    """Return current process RSS memory in MiB if psutil is installed."""
    try:
        import psutil
        return float(psutil.Process().memory_info().rss / (1024 * 1024))
    except Exception:
        return None


def summarize_timings(records: list[dict[str, float]]) -> dict[str, Any]:
    """Aggregate per-stage durations with mean, median, std, and p95."""
    keys = sorted({k for r in records for k in r})
    summary: dict[str, Any] = {"n": len(records), "stages": {}}
    for k in keys:
        vals = np.asarray([r[k] for r in records if k in r], dtype=float)
        if not len(vals):
            continue
        summary["stages"][k] = {
            "n": int(len(vals)),
            "mean_s": float(vals.mean()),
            "median_s": float(np.median(vals)),
            "std_s": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            "p95_s": float(np.percentile(vals, 95)),
        }
    return summary
