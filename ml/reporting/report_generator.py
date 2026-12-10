"""Experiment provenance manifest and research evaluation report generator."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

from ml.evaluation.registry import REGISTRY_VERSION
from ml.reporting.plots import plot_failure_distribution, plot_metric_with_ci
from ml.reporting.tables import format_latex_table, format_markdown_table, write_csv_table

ROOT = Path(__file__).resolve().parents[2]


def _git_commit(repo_root: Path = ROOT) -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root, stderr=subprocess.DEVNULL)
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def _file_sha256(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_experiment_metadata(
    experiment_name: str,
    split: str,
    checkpoint_path: str | Path | None = None,
    seed: int = 42,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    now = datetime.now(timezone.utc)
    exp_id = f"{experiment_name}_{now.strftime('%Y%m%dT%H%M%SZ')}"
    ck_path = Path(checkpoint_path) if checkpoint_path else None
    deps = {}
    for pkg in ("numpy", "scipy", "torch", "cadquery", "vtk", "opencv-python-headless", "pytest"):
        try:
            deps[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            deps[pkg] = "not_installed"
    return {
        "experiment_id": exp_id,
        "experiment_name": experiment_name,
        "timestamp_utc": now.isoformat(),
        "git_commit": _git_commit(ROOT),
        "split": split,
        "checkpoint_path": str(ck_path) if ck_path else None,
        "checkpoint_sha256": _file_sha256(ck_path),
        "metric_registry_version": REGISTRY_VERSION,
        "random_seed": seed,
        "python_version": sys.version.split()[0],
        "os": platform.platform(),
        "machine": platform.machine(),
        "dependency_versions": deps,
        **(extra or {}),
    }


def generate_research_report(
    output_dir: str | Path,
    experiment_meta: dict[str, Any],
    dataset_integrity: dict[str, Any],
    aggregated_metrics: dict[str, Any],
    comparative_matrix: dict[str, Any],
    ablations: list[dict[str, Any]],
    failure_summary: dict[str, Any],
) -> Path:
    """Write machine-readable artifacts, CSV/LaTeX/Markdown tables, plots, and the full Markdown report."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tables_dir = out / "tables"
    figures_dir = out / "figures"

    # Save raw JSON artifacts
    (out / "experiment_manifest.json").write_text(json.dumps(experiment_meta, indent=2), encoding="utf-8")
    (out / "dataset_integrity.json").write_text(json.dumps(dataset_integrity, indent=2), encoding="utf-8")
    (out / "aggregated_metrics.json").write_text(json.dumps(aggregated_metrics, indent=2), encoding="utf-8")
    (out / "comparative_matrix.json").write_text(json.dumps(comparative_matrix, indent=2), encoding="utf-8")
    (out / "failure_summary.json").write_text(json.dumps(failure_summary, indent=2), encoding="utf-8")

    # Build Metrics Table
    metric_headers = ["Metric", "n_scored", "Coverage", "Mean", "Median", "Std"]
    metric_rows = []
    for name, stats in sorted((aggregated_metrics.get("metrics") or {}).items()):
        metric_rows.append([
            name,
            stats.get("n_scored", 0),
            stats.get("coverage"),
            stats.get("mean"),
            stats.get("median"),
            stats.get("std"),
        ])
    write_csv_table(tables_dir / "metrics_summary.csv", metric_headers, metric_rows)
    (tables_dir / "metrics_summary.tex").write_text(
        format_latex_table(metric_headers, metric_rows, "Evaluation Metrics Summary", "tab:metrics_summary"),
        encoding="utf-8",
    )

    # Build Comparative Table
    comp_headers = ["Protocol", "Baseline", "Availability", "Result Origin", "Notes"]
    comp_rows = []
    for row in comparative_matrix.get("matrix", []):
        comp_rows.append([
            row["protocol_id"],
            row["display_name"],
            row["availability"],
            row["result_origin"],
            "; ".join(row.get("reasons") or []) or "Ready",
        ])
    write_csv_table(tables_dir / "comparative_matrix.csv", comp_headers, comp_rows)

    # Optional figures
    fail_fig = plot_failure_distribution(failure_summary, figures_dir / "failure_distribution.png")
    # Also plot any descriptive_stats groups if supplied
    group_ci = experiment_meta.get("group_ci_example")
    ci_fig = (
        plot_metric_with_ci(group_ci, "Group Comparison (95% Bootstrap CI)", "Score", figures_dir / "group_comparison.png")
        if group_ci
        else None
    )

    lines = [
        f"# ReForge-AI V2 — Research Evaluation Report",
        "",
        "## A. Executive Experiment Summary",
        f"- **Experiment ID:** `{experiment_meta['experiment_id']}`",
        f"- **Timestamp (UTC):** `{experiment_meta['timestamp_utc']}`",
        f"- **Git Commit:** `{experiment_meta['git_commit']}`",
        f"- **Split:** `{experiment_meta['split']}`",
        f"- **Metric Registry Version:** `{experiment_meta['metric_registry_version']}`",
        f"- **Checkpoint SHA-256:** `{experiment_meta.get('checkpoint_sha256') or 'N/A'}`",
        f"- **Specimens Evaluated:** `{aggregated_metrics.get('n_specimens', 0)}`",
        "",
        "## B. Dataset & Leakage Report",
        f"- **Manifest Integrity OK:** `{dataset_integrity.get('ok')}`",
        f"- **Split Counts:** `{dataset_integrity.get('split_counts')}`",
        f"- **Manifest SHA-256:** `{dataset_integrity.get('manifest_sha256')}`",
        f"- **Warnings:** `{dataset_integrity.get('warnings') or []}`",
        "",
        "## C. Model Evaluation Summary",
        format_markdown_table(metric_headers, metric_rows) if metric_rows else "_No scored specimen metrics available._",
        "",
        "## D. Comparative Study Matrix",
        format_markdown_table(comp_headers, comp_rows),
        "",
        "## E. Ablation Study Design",
    ]
    for abl in ablations:
        lines.append(f"- **{abl['ablation_id']} ({abl['title']}):** {abl['research_question']} Levels: `{', '.join(abl['levels'])}`.")
    lines.extend([
        "",
        "## F. Failure Analysis",
        f"- **Total Specimens:** `{failure_summary.get('total_specimens', 0)}`",
        f"- **Specimens with Failures:** `{failure_summary.get('specimens_with_failures', 0)}`",
        f"- **Counts by Category:** `{failure_summary.get('counts_by_category', {})}`",
    ])
    if fail_fig:
        lines.append(f"- **Figure:** `figures/{fail_fig.name}`")
    if ci_fig:
        lines.append(f"- **CI Figure:** `figures/{ci_fig.name}`")
    lines.extend([
        "",
        "## G. Scientific Discussion, Limitations & Threats to Validity",
        "- Synthetic and real-world evaluations must remain strictly separated; real-world benchmarks currently lack dense segmentation masks and reference STEP files.",
        "- External Group 2 baselines (`TripoSR`, `InstantMesh`, `Point-E`, `DUSt3R`) are marked `BLOCKED` where local packages/weights are absent and are never substituted with literature numbers.",
        "- Structural CAD validity (`valid_cad_rate`) does not imply feature completeness or manufacturing tolerance compliance.",
    ])

    report_path = out / "research_evaluation_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path
