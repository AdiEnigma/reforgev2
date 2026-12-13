"""Safety and compatibility checks for the bounded inference profiles."""
import cv2
import numpy as np
import json
from types import SimpleNamespace
import pytest

from ml.datasets.loader import SEMANTICS
from ml.vision4e.features import analyze
from ml.vision4e.improvements import component_evidence, select_components
from ml.vision4e.improve4g import comparison_failures
from ml.vision4e.independent import count_capability


def ring(center=(120, 120)):
    mask = np.zeros((240, 360), np.uint8)
    cv2.circle(mask, center, 75, 1, -1)
    cv2.circle(mask, center, 22, 0, -1)
    return mask.astype(bool)


def test_recovery_requires_component_evidence():
    mask = ring()
    solid = np.zeros_like(mask)
    cv2.circle(solid.view(np.uint8), (120, 120), 22, 1, -1)
    assert component_evidence(mask)["whole"]
    assert not component_evidence(solid)["whole"]
    selected = select_components([(mask, .6, .6), (solid, .6, .6)])
    assert len(selected) == 1 and selected[0]["recovered"]
    assert not select_components([(mask, .2, .2)])


def test_separate_components_survive_and_identical_masks_collapse():
    first, second = ring((80, 120)), ring((270, 120))
    selected = select_components([(first, .9, .9), (first, .9, .9), (second, .9, .9)])
    assert len(selected) == 2
    assert not (selected[0]["mask"] & selected[1]["mask"]).any()


def test_verified_shield_zero_requires_complete_sector_support():
    mask = ring()
    rgb = np.repeat((mask.astype(np.uint8)*210)[:, :, None], 3, axis=2)
    semantics = np.full(mask.shape, SEMANTICS.index("shield"), np.uint8)
    baseline = analyze(rgb, mask, "bearing", semantic=semantics)
    improved = analyze(rgb, mask, "bearing", semantic=semantics, improved=True)
    assert baseline["features"]["visible_ball_count"]["value"] is None
    assert improved["features"]["visible_ball_count"]["value"] == 0
    semantics[:, 120:] = 0
    incomplete = analyze(rgb, mask, "bearing", semantic=semantics, improved=True)
    assert incomplete["features"]["visible_ball_count"]["value"] is None


def test_clipped_shield_does_not_claim_zero():
    mask = ring((25, 120))
    rgb = np.repeat((mask.astype(np.uint8)*210)[:, :, None], 3, axis=2)
    semantics = np.full(mask.shape, SEMANTICS.index("shield"), np.uint8)
    result = analyze(rgb, mask, "bearing", semantic=semantics, improved=True)
    assert result["features"]["visible_ball_count"]["value"] is None


def test_periodic_ball_evidence_prevents_false_shield_exit():
    mask = ring()
    rgb = np.repeat((mask.astype(np.uint8)*210)[:, :, None], 3, axis=2)
    semantics = np.full(mask.shape, SEMANTICS.index("shield"), np.uint8)
    for angle in np.arange(7)*2*np.pi/7:
        center = tuple(np.rint([120+50*np.cos(angle), 120+50*np.sin(angle)]).astype(int))
        cv2.circle(rgb, center, 8, (20, 20, 20), -1)
        cv2.circle(semantics, center, 10, SEMANTICS.index("ball"), -1)
    baseline = analyze(rgb, mask, "bearing", semantic=semantics)
    result = analyze(rgb, mask, "bearing", semantic=semantics, improved=True)
    assert baseline["features"]["visible_ball_count"]["value"] is None
    assert result["features"]["visible_ball_count"]["value"] == 7
    assert "shield_ball_conflict" in result["flags"]


def test_zero_gear_holes_require_complete_toothed_profile():
    angles = np.arange(7200)*np.pi/3600
    radius = 75+5*np.cos(24*angles)
    mask = cv2.fillPoly(np.zeros((240, 240), np.uint8),
        [np.int32(120+np.c_[radius*np.cos(angles), radius*np.sin(angles)])], 1)
    cv2.circle(mask, (120, 120), 18, 0, -1)
    rgb = np.repeat((mask*210)[:, :, None], 3, axis=2)
    result = analyze(rgb, mask.astype(bool), "spur_gear", improved=True)
    assert result["counts"]["tooth_count"] == 24
    assert result["counts"]["hole_count"] == 0
    assert "hole_count" not in analyze(rgb, mask.astype(bool), "spur_gear")["counts"]


def test_capability_profile_keeps_neural_head_limits():
    assert count_capability("spur_gear", "hole_count", 0, "fused", "phase4g2b")
    assert not count_capability("spur_gear", "hole_count", 0, "neural", "phase4g2b")
    assert not count_capability("spur_gear", "hole_count", 0, "fused")


def score(correct=1):
    return dict(automatic_accuracy=correct/2, localization_recall=1.,
        false_positives_per_exhaustive_image=0.,
        automatic_confusion_all=[[correct, 0, 2-correct, 0, 0], [0]*5, [0]*5, [0]*5],
        feature_counts={}, ratio_errors={})


def test_acceptance_rejects_category_loss_even_with_aggregate_gain():
    before = {domain: score() for domain in ("external", "real", "synthetic")}
    after = {domain: score(2) for domain in before}
    before["real"]["automatic_confusion_all"][3][3] = 1
    failures = comparison_failures(before, after, "classification")
    assert "real/unknown recognition or localization decreased" in failures


def test_acceptance_rejects_more_false_positives():
    before = {"external": score()}
    after = {"external": score(2)}
    after["external"]["false_positives_per_exhaustive_image"] = 1.
    assert "external/false positives increased" in comparison_failures(before, after, "localization")


@pytest.mark.parametrize("original,expected", [("unknown", "unknown"), ("bearing", "spur_gear")])
def test_framing_change_requires_competing_class_and_geometry(monkeypatch, original, expected):
    from ml.vision4e import improvements
    mask = ring()
    row = dict(mask=mask, category=original, winner=original, probabilities={original: 1.},
               neural={"counts": {}}, semantic=np.zeros(mask.shape, np.uint8), rank=1., source="fixture")
    monkeypatch.setattr(improvements, "localized", lambda *args: [dict(row)])
    alternate = dict(category="spur_gear", winner="spur_gear", probabilities={"spur_gear": 1.},
                     neural={"counts": {"tooth_count": 24}})
    monkeypatch.setattr(improvements, "classify_image", lambda *args: (alternate, {"semantic_mask": np.zeros((384, 384), np.uint8)}))
    monkeypatch.setattr(improvements, "classification_support", lambda rgb, row, category: category == "spur_gear")
    engine = SimpleNamespace(run=lambda *args: [], segment=None)
    args = SimpleNamespace(grid=5, resolution=384, occupancy=.85)
    chosen = dict(variant="B", cutoff=.52, fusion_threshold=0.)
    result = improvements.infer(np.zeros((*mask.shape, 3), np.uint8), None, engine, args, chosen, ["classification"])
    assert result[0]["category"] == expected
    if original == "bearing":
        assert result[0]["neural"]["counts"]["tooth_count"] == 24
        assert result[0]["crop_occupancy"] == .70


def test_profile_checks_baseline_policy_and_checkpoint(tmp_path, monkeypatch):
    from ml.vision4e import improvements
    policy = json.loads((improvements.ROOT / "reports/phase4f/benchmark.json").read_bytes())["policy"]
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(dict(accepted_components=["engineering"], base_policy=policy, checkpoint_sha256="expected")))
    monkeypatch.setattr(improvements, "PROFILE", path)
    assert improvements.load_profile("expected") == ["engineering"]
    with pytest.raises(ValueError, match="checkpoint"):
        improvements.load_profile("other")
    path.write_text(json.dumps(dict(accepted_components=[], base_policy=policy, checkpoint_sha256="expected")))
    with pytest.raises(ValueError, match="No candidate"):
        improvements.load_profile("expected")
