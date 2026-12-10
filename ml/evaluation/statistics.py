"""Statistical summaries, bootstrap confidence intervals, paired tests, and multiple-comparison correction."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import stats


def descriptive_stats(
    values: list[float] | np.ndarray,
    confidence: float = 0.95,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute mean, median, std, IQR, p95, and percentile bootstrap CIs."""
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    n = int(len(arr))
    if n == 0:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "std": None,
            "iqr": None,
            "p95": None,
            "ci_mean": None,
            "ci_median": None,
        }
    q25, q75 = np.percentile(arr, [25, 75])
    if n == 1:
        val = float(arr[0])
        return {
            "n": 1,
            "mean": val,
            "median": val,
            "std": 0.0,
            "iqr": 0.0,
            "p95": val,
            "ci_mean": [val, val],
            "ci_median": [val, val],
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    boot = arr[idx]
    alpha = 1.0 - confidence
    lo_q, hi_q = 100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)
    ci_mean = np.percentile(boot.mean(axis=1), [lo_q, hi_q]).tolist()
    ci_median = np.percentile(np.median(boot, axis=1), [lo_q, hi_q]).tolist()
    return {
        "n": n,
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std(ddof=1)),
        "iqr": float(q75 - q25),
        "p95": float(np.percentile(arr, 95)),
        "ci_mean": [float(ci_mean[0]), float(ci_mean[1])],
        "ci_median": [float(ci_median[0]), float(ci_median[1])],
    }


def paired_comparison(
    values_a: list[float] | np.ndarray,
    values_b: list[float] | np.ndarray,
    metric_name: str,
) -> dict[str, Any]:
    """Compare two methods on the same specimens using Wilcoxon signed-rank and paired t-test."""
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("values_a and values_b must be 1D arrays of equal length")
    valid = np.isfinite(a) & np.isfinite(b)
    a, b = a[valid], b[valid]
    n = int(len(a))
    if n < 2:
        return {
            "metric": metric_name,
            "n_paired": n,
            "mean_diff_b_minus_a": None,
            "median_diff_b_minus_a": None,
            "wilcoxon_p": None,
            "paired_t_p": None,
            "cohens_dz": None,
            "reason": "Insufficient paired samples (n < 2)",
        }
    diff = b - a
    std_diff = float(diff.std(ddof=1))
    cohens_dz = float(diff.mean() / std_diff) if std_diff > 1e-12 else 0.0
    if np.allclose(diff, 0.0):
        wilcoxon_p = 1.0
        t_p = 1.0
    else:
        try:
            wilcoxon_p = float(stats.wilcoxon(a, b, zero_method="wilcox").pvalue)
        except ValueError:
            wilcoxon_p = 1.0
        t_stat = stats.ttest_rel(b, a)
        t_p = float(t_stat.pvalue) if np.isfinite(t_stat.pvalue) else 1.0
    return {
        "metric": metric_name,
        "n_paired": n,
        "mean_diff_b_minus_a": float(diff.mean()),
        "median_diff_b_minus_a": float(np.median(diff)),
        "wilcoxon_p": wilcoxon_p,
        "paired_t_p": t_p,
        "cohens_dz": cohens_dz,
        "recommended_test": "wilcoxon_signed_rank",
        "rationale": "Non-parametric signed-rank test avoids normality assumptions on bounded IoU and skewed geometric errors.",
    }


def mcnemar_test(correct_a: list[bool] | np.ndarray, correct_b: list[bool] | np.ndarray) -> dict[str, Any]:
    """Exact binomial McNemar test for paired binary outcomes."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("correct_a and correct_b must be 1D boolean arrays of equal length")
    n01 = int((~a & b).sum())  # A wrong, B right
    n10 = int((a & ~b).sum())  # A right, B wrong
    discordant = n01 + n10
    if discordant == 0:
        p_val = 1.0
    else:
        p_val = float(stats.binomtest(min(n01, n10), n=discordant, p=0.5, alternative="two-sided").pvalue)
    return {
        "n": int(len(a)),
        "b_better_n01": n01,
        "a_better_n10": n10,
        "p_value": p_val,
        "test": "exact_mcnemar",
    }


def holm_bonferroni(p_values: list[float | None]) -> list[float | None]:
    """Apply Holm-Bonferroni step-down family-wise error correction."""
    indexed = [(i, p) for i, p in enumerate(p_values) if p is not None and math.isfinite(p)]
    m = len(indexed)
    adjusted: list[float | None] = [None] * len(p_values)
    if m == 0:
        return adjusted
    indexed.sort(key=lambda pair: pair[1])
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * p)
        running_max = max(running_max, val)
        adjusted[orig_idx] = float(running_max)
    return adjusted
