"""Phase 5B unit tests for spur gear, bearing, and flange feature solvers."""
import cv2
import numpy as np

from ml.inference.solvers import solve_bearing, solve_flange, solve_spur_gear
from tests.test_phase5a_engine import _draw_bearing_image, _draw_flange_image, _draw_gear_mask


def test_spur_gear_solver_preserves_teeth_and_filters_web_holes():
    rgb, mask = _draw_gear_mask(teeth=28, r_outer=92, r_root=78, r_bore=20)
    res = solve_spur_gear(rgb, mask, subtype="standard", scale_mm=100.0)
    assert res["anchor"] == "outer_diameter"
    assert res["counts"]["tooth_count"] == 28
    assert np.isclose(res["ratios"]["bore_diameter"], 20.0 / 92.0, atol=0.04)
    assert res["details"]["module_mm"] is not None
    assert "hole_count" not in res["counts"]


def test_bearing_solver_recovers_rings_and_balls():
    rgb, mask = _draw_bearing_image()
    # Add 8 visible balls on pitch radius 59
    cx = cy = 128
    for k in range(8):
        ang = 2 * np.pi * k / 8
        bx, by = int(round(cx + 59 * np.cos(ang))), int(round(cy + 59 * np.sin(ang)))
        cv2.circle(rgb, (bx, by), 10, (50, 55, 60), 2)

    res = solve_bearing(rgb, mask, subtype="open")
    assert res["anchor"] == "outer_diameter"
    assert "inner_diameter" in res["ratios"]
    assert "inner_ring_od" in res["ratios"] and "outer_ring_id" in res["ratios"]
    assert res["counts"]["rolling_element_count"] == 8
    assert np.isclose(res["ratios"]["pitch_diameter"], 118.0 / 180.0, atol=0.05)


def test_flange_solver_recovers_bolt_pcd_and_spacing():
    rgb, mask = _draw_flange_image(n_holes=6, pcd_r=62, hole_r=8)
    res = solve_flange(rgb, mask, subtype="plain")
    assert res["anchor"] == "outer_diameter"
    assert res["counts"]["hole_count"] == 6
    assert np.isclose(res["ratios"]["pitch_circle_diameter"], 124.0 / 184.0, atol=0.04)
    assert len(res["details"]["angular_spacing_degrees"]) == 6
    assert all(np.isclose(a, 60.0, atol=5.0) for a in res["details"]["angular_spacing_degrees"])


def test_bearing_solver_partial_occlusion_infers_missing_balls():
    rgb, mask = _draw_bearing_image()
    cx = cy = 128
    # Draw only 5 of 8 balls (3 occluded by cage)
    for k in (0, 1, 2, 4, 6):
        ang = 2 * np.pi * k / 8
        bx, by = int(round(cx + 59 * np.cos(ang))), int(round(cy + 59 * np.sin(ang)))
        cv2.circle(rgb, (bx, by), 10, (50, 55, 60), 2)

    res = solve_bearing(rgb, mask, subtype="open")
    assert res["counts"]["visible_ball_count"] == 5
    assert res["counts"]["rolling_element_count"] == 8
    assert len(res["details"]["visually_detected_balls"]) == 5
    assert len(res["details"]["inferred_missing_positions"]) == 3
    assert all(b["source"] == "measured" for b in res["details"]["visually_detected_balls"])
    assert all(m["source"] == "inferred" for m in res["details"]["inferred_missing_positions"])
