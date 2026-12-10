"""Phase 2 metric correctness, edge-case, and cross-evaluator consistency tests."""
import json

import numpy as np
from PIL import Image

from ml.datasets.loader import CLASSES
from ml.evaluation.classification import Classification
from ml.evaluation.custom_metrics import segmentation as custom_segmentation
from ml.evaluation.parameters import Errors, ParameterMetrics, match_holes
from ml.evaluation.registry import REGISTRY_VERSION, export_registry_json, get_registry
from ml.evaluation.segmentation import Segmentation
from ml.evaluation.unified import aggregate_specimens, evaluate_specimen


def _probs(cat, p=1.0):
    rest = (1.0 - p) / (len(CLASSES) - 1)
    return {c: (p if c == cat else rest) for c in CLASSES}


def test_registry_export_and_schema(tmp_path):
    reg = get_registry()
    assert "accuracy" in reg and "volumetric_iou" in reg
    out = export_registry_json(tmp_path / "registry.json")
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["version"] == REGISTRY_VERSION
    assert data["metrics"]["silhouette_self_consistency"]["ground_truth_type"] == "internal_consistency"


def test_classification_known_answer_and_calibration():
    clf = Classification()
    clf.add("spur_gear", "standard", {
        "predicted_category": "spur_gear",
        "predicted_subtype": "standard",
        "category_probabilities": _probs("spur_gear", 1.0),
        "unknown_rejected": False,
    })
    clf.add("unknown", None, {
        "predicted_category": "unknown",
        "predicted_subtype": "hex_nut",
        "category_probabilities": _probs("unknown", 1.0),
        "unknown_rejected": True,
    })
    s = clf.summary()
    r = clf.rejection()
    assert s["accuracy"] == 1.0
    assert s["top_2_accuracy"] == 1.0
    assert s["macro_f1"] == 1.0
    assert s["weighted_f1"] == 1.0
    assert np.isclose(s["brier_score"], 0.0)
    assert np.isclose(s["negative_log_likelihood"], 0.0, atol=1e-9)
    assert r["auroc"] == 1.0
    assert r["auprc"] == 1.0
    assert np.isclose(r["classifier_ece"], 0.0)


def test_segmentation_ignores_255_and_matches_custom_metrics(tmp_path):
    truth_obj = np.array([[1, 1], [0, 0]], dtype=bool)
    pred_obj = np.array([[1, 0], [0, 1]], dtype=bool)
    truth_sem = np.array([[0, 2], [255, 2]], dtype=np.uint8)
    pred_sem = np.array([[0, 2], [5, 0]], dtype=np.uint8)

    seg = Segmentation()
    seg.add({"object_mask": truth_obj, "semantic_mask": truth_sem}, pred_obj, pred_sem)
    ss = seg.summary()
    assert np.isclose(ss["object_iou"], 1.0 / 3.0)
    assert np.isclose(ss["semantic_miou_foreground"], 0.5)

    # Cross-evaluator consistency with custom_metrics.segmentation
    img_path = tmp_path / "view.png"
    (tmp_path / "masks").mkdir()
    Image.fromarray(truth_obj.astype(np.uint8) * 255).save(tmp_path / "masks/view.png.object.png")
    Image.fromarray(truth_sem).save(tmp_path / "masks/view.png.semantic.png")
    cs = custom_segmentation([img_path], [{"object_mask": pred_obj, "semantic_mask": pred_sem}])
    assert np.isclose(cs["object_iou"], ss["object_iou"])
    assert np.isclose(cs["semantic_miou"], ss["semantic_miou_foreground"])


def test_segmentation_empty_masks_return_none():
    empty = np.zeros((4, 4), dtype=bool)
    sem = np.zeros((4, 4), dtype=np.uint8)
    seg = Segmentation()
    seg.add({"object_mask": empty, "semantic_mask": sem}, empty, sem)
    ss = seg.summary()
    assert ss["object_iou"] is None
    assert ss["mean_image_object_iou"] is None
    assert ss["semantic_miou_foreground"] is None


def test_parameters_zero_reference_and_hungarian_hole_matching():
    err = Errors()
    err.add(0.0, 2.0)
    err.add(10.0, 8.0)
    err.add(5.0, None)
    s = err.summary("physical_mm")
    assert s["eligible"] == 3 and s["scored"] == 2
    assert np.isclose(s["coverage"], 2.0 / 3.0)
    assert np.isclose(s["missing_rate"], 1.0 / 3.0)
    assert np.isclose(s["mae"], 2.0)
    assert s["relative_targets"] == 1
    assert np.isclose(s["mape_percent"], 20.0)
    assert np.isclose(s["smape_percent"], (200.0 + 4.0 / 18.0 * 100.0) / 2.0)

    # Order-invariant Hungarian matching
    gt = {"hole_centers[0].x": 10.0, "hole_centers[0].y": 0.0, "hole_centers[1].x": -10.0, "hole_centers[1].y": 0.0}
    pred_swapped = {"hole_centers[0].x": -10.0, "hole_centers[0].y": 0.0, "hole_centers[1].x": 10.0, "hole_centers[1].y": 0.0}
    matched = match_holes(gt, pred_swapped)
    assert matched["hole_centers[0].x"] == 10.0
    assert matched["hole_centers[1].x"] == -10.0


def test_unified_evaluator_handles_partial_gt_without_zero_imputation():
    pred = {
        "predicted_category": "bearing",
        "category_probabilities": _probs("bearing", 0.9),
        "scale_status": "relative",
        "discrete_parameters": {"rolling_element_count": 8},
    }
    gt = {
        "category": "bearing",
        "dimensions_mm": {"outer_diameter": 34.0},
        "feature_counts": {"rolling_element_count": 8},
    }
    rec = evaluate_specimen("bearing_01", pred, gt, cad_valid=True)
    assert rec["metrics"]["accuracy"]["value"] == 1.0
    assert rec["metrics"]["accuracy"]["status"] == "VERIFIED"
    assert rec["metrics"]["dimension_mae_mm"]["value"] is None
    assert rec["metrics"]["dimension_mae_mm"]["status"] == "NOT_APPLICABLE"
    assert rec["metrics"]["normalized_volumetric_iou"]["value"] is None
    assert rec["metrics"]["normalized_volumetric_iou"]["status"] == "BLOCKED"
    assert rec["metrics"]["count_exact_accuracy"]["value"] == 1.0

    agg = aggregate_specimens([rec])
    assert agg["metrics"]["dimension_mae_mm"]["n_scored"] == 0
    assert agg["metrics"]["dimension_mae_mm"]["mean"] is None
