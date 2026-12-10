"""Tests for dynamic Research Dashboard, paired statistics, and downloadable exports."""
import json
from pathlib import Path

from ml.reporting.dashboard import ROOT, build_dashboard
from ml.reporting.dashboard_data import load_dashboard_bundle


def test_dashboard_bundle_loads_without_hardcoding():
    bundle = load_dashboard_bundle(ROOT)
    assert len(bundle["registry_rows"]) == len(bundle["registry"])
    assert len(bundle["specimen_rows"]) > 0
    p2 = bundle["paired_stats"]["phase2b_vs_phase4b_multi"]
    assert p2["continuous"]["object_iou"]["n_paired"] == 35
    assert "holm_adjusted_p" in p2["continuous"]["object_iou"]

    by_name = {r["name"]: r for r in bundle["registry_rows"]}
    for key in ("macro_f1", "classifier_ece", "mean_bbox_iou", "mean_boundary_iou", "hausdorff_distance",
                "normal_consistency", "surface_fscore", "feature_detection_f1", "constraint_satisfaction_rate",
                "silhouette_self_consistency"):
        assert by_name[key]["current_result"] is not None, f"{key} should be populated from disk"
        assert by_name[key]["target_value"] is not None, f"{key} should have a target"
    assert by_name["valid_cad_rate"]["evidence_type"] == "INTERNAL_CONSISTENCY_ONLY"
    assert by_name["accuracy"]["evidence_type"] == "INDEPENDENT_GROUND_TRUTH"
    assert bundle["enrichment"]["phase3_test_ablation"]["available"] is True
    assert bundle["executed_ablations"]["ablation_localization"]["status"] == "COMPLETED"
    assert bundle["executed_ablations"]["ablation_cad_strictness"]["status"] == "COMPLETED"


def test_build_dashboard_creates_html_figures_and_downloads(tmp_path):
    res = build_dashboard(tmp_path / "dash", ROOT)
    assert res["dashboard_html"].is_file()
    html_text = res["dashboard_html"].read_text(encoding="utf-8")
    assert "Baseline vs. Target vs. Actual Results" in html_text
    assert "fCheckpoint" in html_text and "fMetricCat" in html_text
    assert len(res["figures"]) >= 8
    for key in ("metrics_csv", "raw_json", "comparative_csv", "ablation_json", "statistics_json", "pdf_report"):
        assert Path(res["downloads"][key]).is_file()
        assert Path(res["downloads"][key]).stat().st_size > 0
    stats_json = json.loads(Path(res["downloads"]["statistics_json"]).read_text(encoding="utf-8"))
    assert "phase2b_vs_phase4b_multi" in stats_json
