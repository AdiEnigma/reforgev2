"""Phase 3 expanded metric tests: localization, boundary, 3D surface, features, engineering, performance."""
import numpy as np

from ml.evaluation.engineering import assess_cad_completeness, check_geometric_constraints
from ml.evaluation.features import evaluate_feature_detection
from ml.evaluation.localization import bbox_from_mask, evaluate_keypoints, evaluate_localization
from ml.evaluation.performance import StageTimer, summarize_timings
from ml.evaluation.reconstruction import distances
from ml.evaluation.segmentation import boundary_metrics


def _unit_cube_mesh(offset=(0.0, 0.0, 0.0), scale=10.0):
    ox, oy, oz = offset
    v = np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
    ], dtype=float) * scale + np.array([ox, oy, oz], dtype=float)
    tri = np.array([
        [0, 2, 1], [0, 3, 2],  # bottom
        [4, 5, 6], [4, 6, 7],  # top
        [0, 1, 5], [0, 5, 4],  # front
        [2, 3, 7], [2, 7, 6],  # back
        [1, 2, 6], [1, 6, 5],  # right
        [3, 0, 4], [3, 4, 7],  # left
    ], dtype=np.int64)
    return v, tri


def test_localization_and_keypoints():
    m1 = np.zeros((20, 20), dtype=bool)
    m1[2:12, 4:14] = True
    m2 = np.zeros((20, 20), dtype=bool)
    m2[2:12, 4:14] = True
    b1, b2 = bbox_from_mask(m1), bbox_from_mask(m2)
    assert b1 == (4.0, 2.0, 14.0, 12.0)
    loc = evaluate_localization([b1, b1], [b2, None], iou_threshold=0.5)
    assert loc["n_gt"] == 2 and loc["n_pred"] == 1
    assert np.isclose(loc["mean_bbox_iou"], 0.5)
    assert np.isclose(loc["bbox_recall"], 0.5)

    gt_kp = np.array([[10.0, 10.0], [50.0, 50.0]])
    pred_kp = np.array([[10.5, 10.0], [90.0, 90.0]])
    vis = np.array([True, False])
    kp = evaluate_keypoints(gt_kp, pred_kp, vis, normalizer=20.0, pck_thresholds=(0.05, 0.10))
    assert kp["n_visible"] == 1
    assert np.isclose(kp["mean_error_px"], 0.5)
    assert kp["pck"]["0.05"] == 1.0


def test_boundary_metrics():
    m = np.zeros((32, 32), dtype=bool)
    m[8:24, 8:24] = True
    iou, f1 = boundary_metrics(m, m)
    assert iou == 1.0 and f1 == 1.0
    empty = np.zeros((32, 32), dtype=bool)
    assert boundary_metrics(empty, empty) == (None, None)


def test_3d_surface_metrics_identical_and_shifted():
    cube = _unit_cube_mesh((0.0, 0.0, 0.0), scale=10.0)
    same = distances(cube, cube, 1000.0, 1000.0, normalize=False, n=32)
    assert same["volumetric_iou"] == 1.0
    assert same["bbox_3d_iou"] == 1.0
    assert same["normal_consistency"] > 0.95
    assert same["surface_fscore"]["1.0"]["f1"] > 0.99
    assert np.isclose(same["surface_area_relative_error"], 0.0)

    shifted = _unit_cube_mesh((2.0, 0.0, 0.0), scale=10.0)
    diff = distances(shifted, cube, 1000.0, 1000.0, normalize=False, n=32)
    assert diff["volumetric_iou"] < 1.0
    assert diff["hausdorff_distance"] >= 1.5
    assert diff["bbox_3d_iou"] < 1.0


def test_feature_detection_hungarian_and_visibility():
    gt = [
        {"type": "hole", "center": [10.0, 0.0], "dimension": 6.0, "visible": True},
        {"type": "hole", "center": [-10.0, 0.0], "dimension": 6.0, "visible": True},
        {"type": "keyway", "center": [0.0, 5.0], "visible": False},
    ]
    pred = [
        {"type": "hole", "center": [-10.5, 0.0], "dimension": 6.2},
        {"type": "hole", "center": [10.0, 0.5], "dimension": 5.8},
    ]
    res = evaluate_feature_detection(gt, pred, max_match_distance=2.0)
    assert res["tp"] == 2 and res["fn"] == 1 and res["fp"] == 0
    assert res["visible_gt_count"] == 2 and res["occluded_gt_count"] == 1
    assert res["visible_recall"] == 1.0
    assert np.isclose(res["mean_localization_error"], 0.5)
    assert np.isclose(res["mean_dimension_error"], 0.2)


def test_engineering_constraints_and_completeness():
    good_flange = {
        "category": "flange",
        "parameters": {"outer_diameter": 100.0, "bore_diameter": 20.0, "pitch_circle_diameter": 60.0, "hole_diameter": 10.0},
    }
    res_ok = check_geometric_constraints(good_flange)
    assert res_ok["applicable"] is True
    assert res_ok["constraint_satisfaction_rate"] == 1.0
    assert res_ok["min_wall_thickness_mm"] == 15.0

    bad_gear = {"category": "spur_gear", "parameters": {"outer_diameter": 50.0, "root_diameter": 60.0, "tooth_count": 8}}
    res_bad = check_geometric_constraints(bad_gear)
    assert res_bad["constraint_satisfaction_rate"] == 0.0
    assert len(res_bad["violations"]) >= 2

    comp = assess_cad_completeness({"recipe": good_flange, "reconstruction_status": "exterior_only"}, cad_valid=True)
    assert comp["structurally_valid"] is True
    assert comp["complete_features"] is False
    assert comp["parametrically_editable"] is True


def test_performance_timer_and_summary():
    t = StageTimer()
    with t.stage("preprocess"):
        _ = sum(range(100))
    with t.stage("inference"):
        _ = sum(range(100))
    assert t.total() >= 0.0
    s = summarize_timings([{"a": 1.0, "b": 2.0}, {"a": 3.0, "b": 4.0}])
    assert s["n"] == 2
    assert np.isclose(s["stages"]["a"]["mean_s"], 2.0)
    assert np.isclose(s["stages"]["b"]["p95_s"], 3.9)
