"""Phase 5C integration tests: geometry-assisted classification, analytical routing, and CAD export."""
import cv2
import numpy as np

from ml.datasets.loader import CLASSES
from ml.inference.analytical import extract
from ml.inference.cad_export import export_verified
from ml.inference.geometry_classifier import geometry_assisted_classification
from ml.inference.recipe_adapter import recipe_from_parameters
from ml.inference.solvers import solve_bearing, solve_flange, solve_spur_gear
from tests.test_phase5a_engine import _draw_bearing_image, _draw_flange_image, _draw_gear_mask


def _probs(**kwargs):
    p = np.full(len(CLASSES), 0.02, dtype=np.float64)
    for k, v in kwargs.items():
        p[CLASSES.index(k)] = v
    return p / p.sum()


def test_geometry_assisted_classification_resolves_ambiguities_and_logs_conflicts():
    # 1. Gear misclassified slightly toward plate_with_holes
    rgb_g, mask_g = _draw_gear_mask(teeth=24)
    p_ambig_gear = _probs(plate_with_holes=0.45, spur_gear=0.35)
    adj_g, summary_g = geometry_assisted_classification(p_ambig_gear, [{"rgb": rgb_g, "object_mask": mask_g, "evidence": {"scenario": "uncalibrated"}}])
    assert CLASSES[int(adj_g.argmax())] == "spur_gear"
    assert summary_g["views_analyzed"] == 1

    # 2. Flange with regular bolt circle resolves ambiguity
    rgb_f, mask_f = _draw_flange_image(n_holes=6)
    p_ambig_flange = _probs(plate_with_holes=0.44, flange=0.38)
    adj_f, _ = geometry_assisted_classification(p_ambig_flange, [{"rgb": rgb_f, "object_mask": mask_f, "evidence": {"scenario": "uncalibrated"}}])
    assert CLASSES[int(adj_f.argmax())] == "flange"

    # 3. Bearing with concentric rings resolves ambiguity
    rgb_b, mask_b = _draw_bearing_image()
    p_ambig_bearing = _probs(flange=0.42, bearing=0.38)
    adj_b, _ = geometry_assisted_classification(p_ambig_bearing, [{"rgb": rgb_b, "object_mask": mask_b, "evidence": {"scenario": "uncalibrated"}}])
    assert CLASSES[int(adj_b.argmax())] == "bearing"

    # 4. High-confidence neural prediction (>= 0.88) is NOT blindly overridden; conflict is logged
    p_high_plate = _probs(plate_with_holes=0.95)
    adj_c, summary_c = geometry_assisted_classification(p_high_plate, [{"rgb": rgb_g, "object_mask": mask_g, "evidence": {"scenario": "uncalibrated"}}])
    assert CLASSES[int(adj_c.argmax())] == "plate_with_holes"
    assert len(summary_c["conflicts"]) == 1


def test_analytical_extract_routes_and_exports_valid_cad(tmp_path):
    # Gear -> extract -> recipe -> STEP export
    rgb_g, mask_g = _draw_gear_mask(teeth=24, r_outer=90, r_root=76, r_bore=22)
    obs_g = extract(rgb_g, mask_g, "spur_gear", "standard", {"scenario": "uncalibrated"})
    assert obs_g["counts"]["tooth_count"] == 24
    assert "geometric_observations" in obs_g["details"]
    dims_g = {k: v * 100.0 for k, v in obs_g["ratios"].items()}
    dims_g.update({"outer_diameter": 100.0, "face_width": 15.0})
    recipe_g, _ = recipe_from_parameters("spur_gear", "standard", dims_g, obs_g["counts"], approximate_gear=True)
    loaded_g = export_verified(recipe_g, tmp_path / "gear.step")
    assert loaded_g.isValid() and loaded_g.Volume() > 0

    # Flange -> extract -> recipe -> STEP export
    rgb_f, mask_f = _draw_flange_image(n_holes=4, pcd_r=60, hole_r=8)
    obs_f = extract(rgb_f, mask_f, "flange", "plain", {"scenario": "uncalibrated"})
    assert obs_f["counts"]["hole_count"] == 4
    dims_f = {k: v * 100.0 for k, v in obs_f["ratios"].items()}
    dims_f.update({"outer_diameter": 100.0, "thickness": 12.0})
    recipe_f, _ = recipe_from_parameters("flange", "plain", dims_f, obs_f["counts"])
    loaded_f = export_verified(recipe_f, tmp_path / "flange.step")
    assert loaded_f.isValid() and loaded_f.Volume() > 0


def test_geometry_classifier_reconsiders_high_confidence_bearing_on_flange():
    rgb_f, mask_f = _draw_flange_image(n_holes=6)
    p_bearing_85 = _probs(bearing=0.85, flange=0.10)
    adj, summary = geometry_assisted_classification(
        p_bearing_85,
        [{"rgb": rgb_f, "object_mask": mask_f, "evidence": {"scenario": "uncalibrated"}}],
    )
    assert CLASSES[int(adj.argmax())] == "flange"
    assert len(summary["conflicts"]) == 1


def test_recipe_tooth_count_range_and_single_view_strict_vs_non_strict():
    from ml.inference.solver import refine
    from ml.models.parameter_registry import RATIO_NAMES, DISCRETE_NAMES

    # Pinion with 10 teeth supported in recipe_from_parameters
    recipe_10, _ = recipe_from_parameters(
        "spur_gear",
        "standard",
        {"outer_diameter": 60.0, "bore_diameter": 15.0, "face_width": 12.0},
        {"tooth_count": 10},
        approximate_gear=True,
    )
    assert recipe_10["parameters"]["tooth_count"] == 10

    # Single axial view: strict=True rejects unmeasured face_width; strict=False uses estimated prior
    rgb_g, mask_g = _draw_gear_mask(teeth=24, r_outer=90, r_root=76, r_bore=22)
    cat_vec = _probs(spur_gear=0.95)
    ratios_arr = np.zeros((len(CLASSES), len(RATIO_NAMES)), dtype=np.float32)
    gi = CLASSES.index("spur_gear")
    ratios_arr[gi, RATIO_NAMES.index("outer_diameter")] = 1.0
    ratios_arr[gi, RATIO_NAMES.index("bore_diameter")] = 0.24
    # Leave face_width invalid/zero so non-strict uses prior and strict rejects unmeasured face_width
    ratios_arr[gi, RATIO_NAMES.index("face_width")] = 0.0
    view = {
        "rgb": rgb_g,
        "object_mask": mask_g,
        "category": cat_vec,
        "ratios": ratios_arr,
        "visibility": np.ones(12, dtype=np.float32),
        "evidence": {"scenario": "uncalibrated"},
    }
    base = {
        "predicted_category": "spur_gear",
        "predicted_subtype": "standard",
        "unknown_rejected": False,
        "ratio_parameters": {"outer_diameter": 1.0, "bore_diameter": 0.24, "face_width": 0.0},
        "discrete_parameters": {"tooth_count": 24},
        "estimates": [],
        "warnings": [],
    }
    res_strict = refine(base, [view], "analytical", strict=True)
    assert res_strict["recipe"] is None
    assert any("face_width" in u for u in res_strict["unresolved_features"])

    res_nonstrict = refine(base, [view], "analytical", strict=False)
    assert res_nonstrict["recipe"] is not None
    assert res_nonstrict["complete_eligible"] is False
    fw_est = [e for e in res_nonstrict["estimates"] if e["parameter"] == "face_width" and e["units"] == "1"]
    assert fw_est and fw_est[0]["origin"] == "estimated"
