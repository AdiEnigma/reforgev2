"""Phase 1 dataset manifest, leakage, and ground-truth provenance tests."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ml.datasets.leakage import (
    assess_ground_truth_provenance,
    check_image_and_cad_leakage,
    check_manifest_splits,
    check_synthetic_test_isolation,
)

ROOT = Path(__file__).resolve().parents[1]


def test_committed_manifests_disjoint_and_valid():
    report = check_manifest_splits(ROOT / "ml/datasets")
    assert report["ok"], f"Manifest errors: {report['errors']}"
    assert report["split_counts"]["train"] == 835
    assert report["split_counts"]["validation"] == 103
    assert report["split_counts"]["test"] == 112
    assert report["split_counts"]["all"] == 1050


def test_synthetic_test_isolated_from_training():
    report = check_synthetic_test_isolation(ROOT)
    assert report["ok"], f"Isolation errors: {report['errors']}"
    assert report["checked"] == 35


def test_detects_cross_split_id_overlap(tmp_path):
    (tmp_path / "splits").mkdir()
    (tmp_path / "manifests").mkdir()
    (tmp_path / "splits/train.jsonl").write_text(
        json.dumps({"component_id": "gear-1", "split": "train", "annotation": "a.json"}) + "\n", encoding="utf-8"
    )
    (tmp_path / "splits/validation.jsonl").write_text(
        json.dumps({"component_id": "gear-1", "split": "validation", "annotation": "b.json"}) + "\n", encoding="utf-8"
    )
    (tmp_path / "splits/test.jsonl").write_text("", encoding="utf-8")
    report = check_manifest_splits(tmp_path)
    assert not report["ok"]
    assert any("Cross-split overlap" in e for e in report["errors"])


def test_detects_duplicate_and_near_duplicate_images_and_cad(tmp_path):
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
    p1 = tmp_path / "train_a.png"
    p2 = tmp_path / "test_a.png"
    p3 = tmp_path / "test_near.png"
    Image.fromarray(arr).save(p1)
    Image.fromarray(arr).save(p2)
    near = arr.copy()
    near[0, 0, 0] = (int(near[0, 0, 0]) + 1) % 255
    Image.fromarray(near).save(p3)

    rep = check_image_and_cad_leakage(
        {"train": [p1], "test": [p2, p3]},
        split_cad_hashes={"train": {"c1": "deadbeef"}, "test": {"c2": "deadbeef"}},
    )
    assert not rep["ok"]
    assert len(rep["exact_cross_split_duplicates"]) == 1
    assert len(rep["near_duplicates"]) >= 1
    assert len(rep["shared_cad_sources"]) == 1


def test_provenance_tier_classification():
    real_case = {
        "component_id": "real_01",
        "photos": [{"original": "a.jpg", "permission": "ok", "calibration": {"scenario": "a4"}}],
        "measurements": [{"feature": "outer_diameter", "value": 34.0, "uncertainty": 0.05, "units": "mm", "instrument": "caliper"}],
    }
    res_real = assess_ground_truth_provenance(real_case)
    assert res_real["provenance_tiers"] == ["directly_measured_physical"]
    assert res_real["has_uncertainty"] is True

    uncertain_gt = {"category": "bearing", "dimensions_mm": {"outer_diameter": 34}}
    res_unc = assess_ground_truth_provenance(uncertain_gt)
    assert res_unc["provenance_tiers"] == ["estimated_uncertain"]
    assert res_unc["has_uncertainty"] is False

    cad_gt = {"component_id": "spur_gear-00000", "source": "synthetic"}
    res_cad = assess_ground_truth_provenance(cad_gt)
    assert res_cad["provenance_tiers"] == ["cad_derived_exact"]
