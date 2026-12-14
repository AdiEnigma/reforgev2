"""Phase 5A unit tests for the shared category-independent geometric engine."""
import cv2
import numpy as np

from ml.inference.geometric_engine import (
    analyze_radial_periodicity,
    correct_and_calibrate,
    extract_geometric_evidence,
    localize_object,
)


def _draw_gear_mask(size=256, teeth=24, r_outer=90, r_root=76, r_bore=22):
    mask = np.zeros((size, size), dtype=np.uint8)
    cx = cy = size // 2
    angles = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    radii = np.where(np.sin(teeth * angles) > 0, r_outer, r_root)
    pts = np.column_stack([cx + radii * np.cos(angles), cy + radii * np.sin(angles)]).astype(np.int32)
    cv2.fillPoly(mask, [pts], 255)
    cv2.circle(mask, (cx, cy), r_bore, 0, -1)
    rgb = np.full((size, size, 3), 240, dtype=np.uint8)
    rgb[mask > 0] = [90, 95, 105]
    return rgb, mask > 0


def _draw_flange_image(size=256, r_outer=92, r_bore=24, pcd_r=60, hole_r=10, n_holes=4):
    rgb = np.full((size, size, 3), 240, dtype=np.uint8)
    mask = np.zeros((size, size), dtype=np.uint8)
    cx = cy = size // 2
    cv2.circle(mask, (cx, cy), r_outer, 255, -1)
    cv2.circle(mask, (cx, cy), r_bore, 0, -1)
    for k in range(n_holes):
        ang = 2 * np.pi * k / n_holes
        hx, hy = int(round(cx + pcd_r * np.cos(ang))), int(round(cy + pcd_r * np.sin(ang)))
        cv2.circle(mask, (hx, hy), hole_r, 0, -1)
    rgb[mask > 0] = [110, 115, 125]
    return rgb, mask > 0


def _draw_bearing_image(size=256):
    rgb = np.full((size, size, 3), 240, dtype=np.uint8)
    mask = np.zeros((size, size), dtype=np.uint8)
    cx = cy = size // 2
    cv2.circle(mask, (cx, cy), 90, 255, -1)
    cv2.circle(mask, (cx, cy), 28, 0, -1)
    rgb[mask > 0] = [140, 145, 150]
    # Inner ring OD (r=44), outer ring ID (r=74)
    cv2.circle(rgb, (cx, cy), 44, (60, 60, 65), 2)
    cv2.circle(rgb, (cx, cy), 74, (60, 60, 65), 2)
    return rgb, mask > 0


def test_localize_and_gear_radial_periodicity():
    rgb, mask = _draw_gear_mask(teeth=24)
    loc = localize_object(rgb, mask)
    assert loc["found"] is True
    assert len(loc["hole_contours"]) == 1

    ev = extract_geometric_evidence(rgb, mask)
    assert ev["localized"] is True
    prim = ev["primitives"]
    assert prim["radial"]["tooth_count"] == 24
    assert prim["radial"]["has_periodic_teeth"] is True
    assert np.isclose(prim["bore_ratio"], 22.0 / 90.0, atol=0.04)


def test_flange_bolt_circle_and_pcd():
    rgb, mask = _draw_flange_image(n_holes=4)
    ev = extract_geometric_evidence(rgb, mask)
    prim = ev["primitives"]
    assert prim["regular_bolt_circle"] is True
    assert len(prim["off_axis_holes"]) == 4
    assert np.isclose(prim["pcd_ratio"], 120.0 / 184.0, atol=0.04)
    obs_names = {o.name for o in ev["observations"]}
    assert {"tooth_count", "keyway_present"}.isdisjoint(obs_names)
    assert {"central_bore_ratio", "off_axis_hole_count", "regular_pcd_ratio"} <= obs_names


def test_bearing_concentric_rings_and_calibration():
    rgb, mask = _draw_bearing_image()
    ev = extract_geometric_evidence(rgb, mask)
    rings = ev["primitives"]["concentric_rings"]
    assert len(rings) >= 2
    cal = correct_and_calibrate(rgb, mask, {"scenario": "uncalibrated"})
    assert cal["calibrated"] is False and cal["scale_mm"] is None


def test_localize_rgb_only_patterned_background_and_grayscale_holes():
    rgb, _ = _draw_flange_image(n_holes=4)
    # Add high-frequency background pattern outside flange and fill 2 bolt holes with metallic bolt heads
    yy, xx = np.mgrid[:256, :256]
    dist = np.hypot(xx - 128, yy - 128)
    bg = dist > 94
    rgb[bg] = np.clip(180 + 35 * np.sin(xx[bg] * 0.4) * np.cos(yy[bg] * 0.4), 0, 255).astype(np.uint8)[:, None]
    loc = localize_object(rgb, mask=None)
    assert loc["found"] is True

    # Solid mask with shadowed/occupied bolt heads rendered only in RGB grayscale
    solid_mask = dist <= 92
    rgb_gray_holes, _ = _draw_flange_image(n_holes=4)
    # Paint 2 occupied bolt heads (bright metallic circles with hex outline)
    for k in (0, 2):
        ang = 2 * np.pi * k / 4
        hx, hy = int(round(128 + 60 * np.cos(ang))), int(round(128 + 60 * np.sin(ang)))
        cv2.circle(rgb_gray_holes, (hx, hy), 10, (175, 180, 185), -1)
        cv2.circle(rgb_gray_holes, (hx, hy), 10, (40, 40, 45), 2)
    ev = extract_geometric_evidence(rgb_gray_holes, solid_mask)
    assert len(ev["primitives"]["off_axis_holes"]) == 4
    assert ev["primitives"]["occupied_bolt_count"] >= 1


def test_tilted_flange_rectification_and_noisy_circle_no_false_teeth():
    # Tilted flange (perspective foreshortening 0.72) -> orthographic rectification still recovers all 6 bolt holes
    rgb_f, mask_f = _draw_flange_image(n_holes=6, pcd_r=60, hole_r=9)
    M = cv2.getRotationMatrix2D((128, 128), 20, 1.0)
    rgb_t = cv2.warpAffine(rgb_f, M, (256, 256), borderValue=(240, 240, 240))
    mask_t = cv2.warpAffine(mask_f.astype(np.uint8), M, (256, 256), flags=cv2.INTER_NEAREST) > 0
    rgb_t = cv2.resize(rgb_t, (256, 184), interpolation=cv2.INTER_AREA)
    mask_t = cv2.resize(mask_t.astype(np.uint8), (256, 184), interpolation=cv2.INTER_NEAREST) > 0
    ev_t = extract_geometric_evidence(rgb_t, mask_t)
    assert ev_t["localized"] is True
    assert ev_t["primitives"]["radial"]["has_periodic_teeth"] is False
    assert len(ev_t["primitives"]["off_axis_holes"]) == 6

    # Smooth circle with slight quantization noise must NOT trigger false periodic teeth
    angles = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    r = 90.0 + 0.6 * np.sin(18 * angles)
    xy = np.column_stack([128 + r * np.cos(angles), 128 + r * np.sin(angles)])
    rad = analyze_radial_periodicity(xy, np.array([128.0, 128.0]), np.eye(2))
    assert rad["has_periodic_teeth"] is False
