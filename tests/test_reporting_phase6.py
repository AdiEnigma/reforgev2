"""Phase 6 research reporting, tables, plots, and manifest tests."""
import json

from ml.benchmarking.ablations import get_ablation_suite
from ml.benchmarking.protocols import build_comparative_matrix
from ml.evaluation.statistics import descriptive_stats
from ml.reporting.plots import plot_failure_distribution, plot_metric_with_ci, plot_reliability_diagram
from ml.reporting.report_generator import collect_experiment_metadata, generate_research_report
from ml.reporting.tables import format_latex_table, format_markdown_table, write_csv_table


def test_table_formatters(tmp_path):
    headers = ["Model", "Accuracy", "n"]
    rows = [["ReForge-4B", 0.89123, 35], ["Baseline", None, 0]]
    md = format_markdown_table(headers, rows)
    assert "ReForge-4B" in md and "0.8912" in md and "N/A" in md
    tex = format_latex_table(headers, rows, "Test_Caption", "tab:test")
    assert "\\begin{table}" in tex and "Test\\_Caption" in tex
    csv_path = write_csv_table(tmp_path / "t.csv", headers, rows)
    assert csv_path.is_file()


def test_plots_and_report_bundle(tmp_path):
    gstats = {
        "Single": descriptive_stats([0.1, 0.2, 0.15, 0.25]),
        "Multi": descriptive_stats([0.85, 0.90, 0.88, 0.92]),
    }
    p1 = plot_metric_with_ci(gstats, "View Comparison", "Accuracy", tmp_path / "ci.png")
    assert p1 is not None and p1.is_file()

    f_sum = {"total_specimens": 10, "specimens_with_failures": 3, "counts_by_category": {"segmentation_failure": 2, "step_export_failure": 1}}
    p2 = plot_failure_distribution(f_sum, tmp_path / "fail.png")
    assert p2 is not None and p2.is_file()

    p3 = plot_reliability_diagram([{"confidence": 0.8, "accuracy": 0.75, "n": 10}], 0.05, tmp_path / "rel.png")
    assert p3 is not None and p3.is_file()

    meta = collect_experiment_metadata("unit_test", "test")
    agg = {"n_specimens": 10, "metrics": {"accuracy": {"n_scored": 10, "coverage": 1.0, "mean": 0.8, "median": 0.8, "std": 0.1}}}
    report_path = generate_research_report(
        tmp_path / "bundle",
        meta,
        {"ok": True, "split_counts": {"test": 112}, "manifest_sha256": {}},
        agg,
        build_comparative_matrix(),
        get_ablation_suite(),
        f_sum,
    )
    assert report_path.is_file()
    assert (tmp_path / "bundle/experiment_manifest.json").is_file()
    assert (tmp_path / "bundle/tables/metrics_summary.tex").is_file()
    manifest = json.loads((tmp_path / "bundle/experiment_manifest.json").read_text(encoding="utf-8"))
    assert manifest["split"] == "test"
