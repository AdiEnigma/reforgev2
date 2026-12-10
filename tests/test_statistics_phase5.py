"""Phase 5 statistical analysis, failure taxonomy, and ablation suite tests."""
import numpy as np

from ml.benchmarking.ablations import get_ablation_suite
from ml.evaluation.failure_taxonomy import aggregate_failures, classify_specimen_failures
from ml.evaluation.statistics import descriptive_stats, holm_bonferroni, mcnemar_test, paired_comparison


def test_descriptive_stats_and_bootstrap_ci():
    res = descriptive_stats([1.0, 2.0, 3.0, 4.0, 5.0])
    assert res["n"] == 5
    assert np.isclose(res["mean"], 3.0)
    assert np.isclose(res["median"], 3.0)
    assert res["ci_mean"][0] <= res["mean"] <= res["ci_mean"][1]
    assert descriptive_stats([])["n"] == 0


def test_paired_comparison_and_mcnemar_and_holm():
    a = [0.5, 0.6, 0.55, 0.7, 0.65, 0.6, 0.58, 0.62]
    b = [0.8, 0.85, 0.82, 0.9, 0.88, 0.84, 0.81, 0.86]
    cmp_res = paired_comparison(a, b, "object_iou")
    assert cmp_res["n_paired"] == 8
    assert cmp_res["mean_diff_b_minus_a"] > 0.2
    assert cmp_res["wilcoxon_p"] < 0.05
    assert cmp_res["cohens_dz"] > 1.0

    same = paired_comparison(a, a, "object_iou")
    assert same["wilcoxon_p"] == 1.0

    mc = mcnemar_test([False] * 10, [True] * 10)
    assert mc["b_better_n01"] == 10 and mc["a_better_n10"] == 0
    assert mc["p_value"] < 0.01

    adj = holm_bonferroni([0.01, 0.04, None, 0.20])
    assert np.isclose(adj[0], 0.03)
    assert np.isclose(adj[1], 0.08)
    assert adj[2] is None
    assert np.isclose(adj[3], 0.20)


def test_failure_taxonomy_and_ablation_suite():
    f1 = classify_specimen_failures(
        "bearing_01",
        {"predicted_category": "unknown", "unknown_rejected": True, "reconstruction_status": "insufficient_evidence"},
        {"category": "bearing"},
        object_iou=0.2,
        cad_valid=False,
    )
    cats = {f["failure_category"] for f in f1}
    assert {"incorrect_classification", "segmentation_failure", "reconstruction_incompleteness", "step_export_failure"} <= cats
    agg = aggregate_failures(f1, total_specimens=2)
    assert agg["specimens_with_failures"] == 1
    assert agg["specimen_failure_rate"] == 0.5

    suite = get_ablation_suite()
    assert len(suite) == 5
    assert all(len(a["levels"]) >= 2 for a in suite)
