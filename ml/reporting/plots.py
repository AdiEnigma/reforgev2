"""Publication-quality matplotlib figures with units, sample counts, and uncertainty."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_metric_with_ci(
    group_stats: dict[str, dict[str, Any]],
    title: str,
    ylabel: str,
    out_path: str | Path,
) -> Path | None:
    """Plot group means with 95% bootstrap CI error bars and sample counts."""
    items = [(k, v) for k, v in group_stats.items() if v.get("mean") is not None]
    if not items:
        return None
    labels = [f"{k}\n(n={v['n']})" for k, v in items]
    means = np.array([v["mean"] for _, v in items], dtype=float)
    yerr_lo = [max(0.0, v["mean"] - (v["ci_mean"][0] if v.get("ci_mean") else v["mean"])) for _, v in items]
    yerr_hi = [max(0.0, (v["ci_mean"][1] if v.get("ci_mean") else v["mean"]) - v["mean"]) for _, v in items]

    fig, ax = plt.subplots(figsize=(max(5, 1.4 * len(items)), 4.2))
    x = np.arange(len(items))
    ax.bar(x, means, yerr=[yerr_lo, yerr_hi], capsize=4, color="#3b7ea1", edgecolor="#1e3d59", alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=180)
    plt.close(fig)
    return dest


def plot_failure_distribution(failure_summary: dict[str, Any], out_path: str | Path) -> Path | None:
    counts = failure_summary.get("counts_by_category") or {}
    if not counts:
        return None
    items = sorted(counts.items(), key=lambda kv: kv[1])
    cats = [k for k, _ in items]
    vals = [v for _, v in items]
    fig, ax = plt.subplots(figsize=(7.5, max(3.2, 0.45 * len(items))))
    ax.barh(cats, vals, color="#c0392b", alpha=0.85)
    ax.set_xlabel(f"Failure occurrences (total specimens={failure_summary.get('total_specimens', 0)})")
    ax.set_title("Specimen Failure Taxonomy Distribution")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=180)
    plt.close(fig)
    return dest


def plot_reliability_diagram(confidence_bins: list[dict[str, Any]], ece: float | None, out_path: str | Path) -> Path | None:
    if not confidence_bins:
        return None
    confs = [b["confidence"] for b in confidence_bins]
    accs = [b["accuracy"] for b in confidence_bins]
    counts = [b["n"] for b in confidence_bins]
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    ax.plot(confs, accs, "o-", color="#2c6e49", label=f"Model (ECE={ece:.4f})" if ece is not None else "Model")
    for c, a, n in zip(confs, accs, counts):
        ax.annotate(f"n={n}", (c, a), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7)
    ax.set_xlabel("Mean predicted confidence")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title("Classification Reliability Diagram")
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=180)
    plt.close(fig)
    return dest
