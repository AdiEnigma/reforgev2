"""Phase 5A: Shared category-independent geometric engine for ReForge-AI V2."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np

from ml.inference.analytical import ellipse, keyed_bore, outline, radial, teeth
from ml.inference.calibration import homography, scale_evidence


@dataclass(frozen=True)
class GeometricObservation:
    """Structured geometric measurement with explicit provenance and verification status."""
    name: str
    value: Any
    confidence: float
    source: str  # measured | estimated | unknown
    unit: str    # 1 | mm | deg | px
    verification_status: str  # verified | unverified | unavailable

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def localize_object(
    rgb: np.ndarray,
    mask: np.ndarray | None = None,
    paper_corners: list[list[float]] | np.ndarray | None = None,
    allow_border_touch: bool = False,
) -> dict[str, Any]:
    """Locate foreground component boundary and internal holes, preserving features."""
    h, w = rgb.shape[:2]
    if mask is not None and np.any(mask):
        found = outline(rgb, np.asarray(mask, dtype=bool), paper_corners)
        if found is not None:
            outer, holes = found
            x, y, bw, bh = cv2.boundingRect(outer)
            return {
                "found": True,
                "outer_contour": outer,
                "hole_contours": holes,
                "bbox_px": [int(x), int(y), int(x + bw), int(y + bh)],
                "touches_border": bool(x == 0 or y == 0 or x + bw >= w or y + bh >= h),
            }
        if allow_border_touch:
            binary = np.asarray(mask, dtype=np.uint8)
            contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
            if contours:
                outer_idx = max(range(len(contours)), key=lambda i: cv2.contourArea(contours[i]))
                outer = contours[outer_idx]
                x, y, bw, bh = cv2.boundingRect(outer)
                if min(bw, bh) >= 12:
                    holes = [
                        c for i, c in enumerate(contours)
                        if hierarchy is not None and hierarchy[0, i, 3] == outer_idx and cv2.contourArea(c) >= 8
                    ]
                    return {
                        "found": True,
                        "outer_contour": outer,
                        "hole_contours": holes,
                        "bbox_px": [int(x), int(y), int(x + bw), int(y + bh)],
                        "touches_border": bool(x == 0 or y == 0 or x + bw >= w or y + bh >= h),
                    }

    # RGB-only multi-proposal foreground fallback when no neural mask is supplied
    proposals: list[tuple[np.ndarray, float]] = []

    def _score_and_add(binary_mask: np.ndarray, base_bonus: float = 0.0) -> None:
        num, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(binary_mask > 0))
        if num <= 1:
            return
        best_lbl = 1 + int(np.argmax(stats[1:, 4]))
        area = float(stats[best_lbl, 4])
        frac = area / float(h * w)
        if frac < 0.008 or frac > 0.94:
            return
        comp = np.uint8(labels == best_lbl)
        x, y, bw, bh = cv2.boundingRect(comp)
        if min(bw, bh) < 12:
            return
        cx, cy = (x + bw / 2.0) / max(w, 1), (y + bh / 2.0) / max(h, 1)
        center_prior = 1.0 - float(np.hypot(cx - 0.5, cy - 0.5)) / 0.71
        fill = area / max(float(bw * bh), 1.0)
        score = 0.45 * max(0.0, center_prior) + 0.35 * min(1.0, fill) + 0.20 * min(1.0, frac * 5.0) + base_bonus
        proposals.append((comp, float(score)))

    # Proposal 1: Border-median color delta
    f = rgb.astype(np.float32)
    borders = np.concatenate(
        [f[:4, :].reshape(-1, 3), f[-4:, :].reshape(-1, 3), f[:, :4].reshape(-1, 3), f[:, -4:].reshape(-1, 3)],
        axis=0,
    )
    ref = np.median(borders, axis=0)
    delta = np.linalg.norm(f - ref, axis=2)
    _score_and_add(delta > 26, base_bonus=0.05)

    # Proposal 2: Adaptive Canny + morphological close (robust to textured/cluttered backgrounds)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    med = float(np.median(clahe))
    edges = cv2.Canny(cv2.GaussianBlur(clahe, (5, 5), 0), max(15, int(0.5 * med)), min(220, max(50, int(1.33 * med))))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    closed = cv2.morphologyEx(closed, cv2.MORPH_DILATE, np.ones((3, 3), np.uint8))
    # Fill exterior holes in closed edge component
    ext_contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if ext_contours:
        filled = np.zeros((h, w), np.uint8)
        largest_ext = max(ext_contours, key=cv2.contourArea)
        cv2.drawContours(filled, [largest_ext], -1, 1, thickness=-1)
        _score_and_add(filled, base_bonus=0.0)

    # Proposal 3: Downsampled center-rect GrabCut when border variance is high
    border_std = float(np.mean(np.std(borders, axis=0)))
    if border_std > 12.0 and min(h, w) >= 48:
        scale = min(1.0, 224.0 / max(h, w))
        sw, sh = max(24, int(round(w * scale))), max(24, int(round(h * scale)))
        small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
        gc_mask = np.zeros((sh, sw), np.uint8)
        rect = (max(2, sw // 10), max(2, sh // 10), max(8, sw - 2 * (sw // 10)), max(8, sh - 2 * (sh // 10)))
        bg_m, fg_m = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(small, gc_mask, rect, bg_m, fg_m, 2, cv2.GC_INIT_WITH_RECT)
            fg_small = np.uint8((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD))
            fg_full = cv2.resize(fg_small, (w, h), interpolation=cv2.INTER_NEAREST)
            _score_and_add(fg_full, base_bonus=0.08)
        except cv2.error:
            pass

    if proposals:
        best_comp, _ = max(proposals, key=lambda item: item[1])
        contours, hierarchy = cv2.findContours(best_comp, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if contours:
            outer_idx = max(range(len(contours)), key=lambda i: cv2.contourArea(contours[i]))
            outer = contours[outer_idx]
            x, y, bw, bh = cv2.boundingRect(outer)
            if min(bw, bh) >= 12:
                holes = [
                    c for i, c in enumerate(contours)
                    if hierarchy is not None and hierarchy[0, i, 3] == outer_idx and cv2.contourArea(c) >= 8
                ]
                return {
                    "found": True,
                    "outer_contour": outer,
                    "hole_contours": holes,
                    "bbox_px": [int(x), int(y), int(x + bw), int(y + bh)],
                    "touches_border": bool(x == 0 or y == 0 or x + bw >= w or y + bh >= h),
                }

    return {"found": False, "outer_contour": None, "hole_contours": [], "bbox_px": None, "touches_border": False}


def analyze_radial_periodicity(outer_xy: np.ndarray, center: np.ndarray, matrix: np.ndarray) -> dict[str, Any]:
    """Analyze radial profile and external gear-tooth periodicity (reuses analytical.radial & analytical.teeth)."""
    profile = radial((outer_xy - center) @ matrix)
    outer_diam = float(2.0 * np.percentile(profile, 97))
    root_diam = float(2.0 * np.percentile(profile, 4))
    root_to_outer = float(root_diam / outer_diam) if outer_diam > 1e-6 else None
    tooth_count = teeth(profile)

    # Require genuine tooth modulation depth and periodic concentration so smooth/noisy circles don't false-trigger
    ac = profile - float(np.median(profile))
    mod_depth = float((np.percentile(profile, 97) - np.percentile(profile, 4)) / max(outer_diam / 2.0, 1e-6))
    fft_pow = np.abs(np.fft.rfft(ac)) ** 2
    total_ac = float(fft_pow[2:].sum()) if len(fft_pow) > 2 else 0.0
    periodicity_snr = float(fft_pow[tooth_count] / max(total_ac, 1e-9)) if (tooth_count and tooth_count < len(fft_pow)) else 0.0

    # Physical involute spur gears have root-to-outer diameter ratio in [0.68, 0.96], modulation >= 0.022, and clear periodic peak
    valid_teeth = (
        tooth_count is not None
        and root_to_outer is not None
        and 0.68 <= root_to_outer <= 0.96
        and mod_depth >= 0.022
        and periodicity_snr >= 0.14
    )
    return {
        "profile": profile,
        "outer_diameter_px": outer_diam,
        "root_to_outer": root_to_outer,
        "tooth_depth_ratio": mod_depth,
        "periodicity_snr": periodicity_snr,
        "tooth_count": int(tooth_count) if (tooth_count is not None and valid_teeth) else None,
        "has_periodic_teeth": bool(valid_teeth),
    }


def rectify_circular_roi(
    rgb: np.ndarray,
    center: np.ndarray,
    matrix: np.ndarray,
    diameter: float,
    out_size: int = 384,
) -> tuple[np.ndarray, float]:
    """Warp a tilted elliptical component ROI into an orthographic circular patch."""
    rect_diam = float(out_size) * 0.82
    scale = rect_diam / max(diameter, 1e-6)
    # p_norm = (p_px - center) @ matrix  =>  p_patch = scale * p_norm + out_size / 2
    linear = scale * matrix.T
    shift = np.array([out_size / 2.0, out_size / 2.0]) - linear @ center
    warp_m = np.column_stack([linear, shift])
    patch = cv2.warpAffine(rgb, warp_m, (out_size, out_size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return patch, rect_diam


def detect_concentric_rings(
    rgb: np.ndarray,
    outer_contour: np.ndarray,
    center: np.ndarray,
    matrix: np.ndarray,
    diameter: float,
    bore_ratio: float = 0.0,
) -> list[float]:
    """Detect concentric circular boundaries via Canny ellipses and radial edge-projection histogram."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    x, y, w, h = cv2.boundingRect(outer_contour)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(gray.shape[1], x + w), min(gray.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return []
    edges = cv2.Canny(gray[y0:y1, x0:x1], 35, 85)
    rings: list[float] = []
    for c in cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
        if len(c) < 12:
            continue
        p = (c[:, 0] + [x0, y0] - center) @ matrix
        e = ellipse(p.astype(np.float32)[:, None, :])
        if not e or e[3] < 0.85 or e[4] > 0.055 or cv2.contourArea(c) < 0.72 * np.pi * (e[2] / 2) ** 2:
            continue
        d = float(e[2] / diameter)
        off = float(np.linalg.norm(e[0]) / diameter)
        if off < 0.045 and 0.12 < d < 0.94 and all(abs(d - v) > 0.025 for v in rings):
            rings.append(d)

    # Radial edge-projection histogram in rectified polar coordinates (resilient to cage-broken arcs)
    patch, rect_diam = rectify_circular_roi(gray, center, matrix, diameter, out_size=256)
    p_edges = cv2.Canny(cv2.GaussianBlur(patch, (3, 3), 0), 35, 95)
    yy, xx = np.mgrid[:256, :256]
    rr_norm = (2.0 * np.hypot(xx - 128.0, yy - 128.0)) / rect_diam
    thetas = np.arctan2(yy - 128.0, xx - 128.0)
    bins = np.linspace(0.14, 0.92, 79)  # 0.01 diameter-ratio resolution
    for b_idx in range(len(bins) - 1):
        d_mid = 0.5 * (bins[b_idx] + bins[b_idx + 1])
        if d_mid <= bore_ratio + 0.04:
            continue
        band = (rr_norm >= bins[b_idx] - 0.008) & (rr_norm <= bins[b_idx + 1] + 0.008)
        if not band.any():
            continue
        edge_pts = p_edges[band] > 0
        if float(edge_pts.mean()) < 0.22:
            continue
        ang_cov = len(np.unique(np.floor((thetas[band][edge_pts] + np.pi) / (2.0 * np.pi / 16.0)))) / 16.0
        if ang_cov >= 0.45 and all(abs(d_mid - v) > 0.035 for v in rings):
            rings.append(float(d_mid))

    return sorted(d for d in rings if d > bore_ratio + 0.04)


def detect_interior_circular_features(
    rgb: np.ndarray,
    outer_contour: np.ndarray,
    center: np.ndarray,
    matrix: np.ndarray,
    diameter: float,
    bore_ratio: float | None = None,
    outer_bound_ratio: float = 0.92,
    existing_holes: list[tuple[np.ndarray, float]] | None = None,
) -> dict[str, Any]:
    """Recover shadowed holes and occupied bolt heads via grayscale Canny, Hough, and intensity checks."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    x, y, w, h = cv2.boundingRect(outer_contour)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(gray.shape[1], x + w), min(gray.shape[0], y + h)
    if x1 <= x0 + 8 or y1 <= y0 + 8 or diameter <= 12:
        return {"recovered_bore": None, "grayscale_holes": [], "all_holes": [], "occupied_count": 0}

    roi = gray[y0:y1, x0:x1]
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(roi)
    blur = cv2.GaussianBlur(clahe, (5, 5), 1.0)
    face_median = float(np.median(clahe))

    # Build deduplicated list starting with existing binary-mask holes
    merged: list[dict[str, Any]] = []
    for pos, sz in (existing_holes or []):
        merged.append({
            "pos": np.asarray(pos, dtype=float),
            "size": float(sz),
            "status": "empty",
            "source": "measured",
            "detector": "binary_mask",
        })

    recovered_bore: float | None = None
    bore_bound = float(bore_ratio or 0.0) / 2.0
    r_min_norm = max(0.11, bore_bound + 0.03)
    r_max_norm = max(r_min_norm + 0.05, outer_bound_ratio / 2.0 - 0.025)

    def _classify_hole_status(cx_px: float, cy_px: float, r_px: float) -> str:
        # Compare interior patch median vs surrounding annulus median
        iy, ix = np.ogrid[:roi.shape[0], :roi.shape[1]]
        lx, ly = cx_px - x0, cy_px - y0
        dist = np.hypot(ix - lx, iy - ly)
        inner_mask = dist <= max(2.0, 0.55 * r_px)
        ring_mask = (dist >= max(3.0, 1.15 * r_px)) & (dist <= max(5.0, 1.75 * r_px))
        if not inner_mask.any() or not ring_mask.any():
            return "empty"
        inner_val = float(np.median(clahe[inner_mask]))
        ring_val = float(np.median(clahe[ring_mask]))
        # Empty through-holes are noticeably darker than the surrounding metallic face
        if inner_val < min(ring_val - 18.0, face_median * 0.72):
            return "empty"
        return "occupied"

    def _try_add(offset_norm: np.ndarray, d_norm: float, cx_px: float, cy_px: float, detector: str) -> None:
        nonlocal recovered_bore
        rad_norm = float(np.linalg.norm(offset_norm) / diameter)
        if rad_norm < 0.06 and bore_ratio is None and 0.06 <= d_norm <= 0.72:
            if recovered_bore is None:
                recovered_bore = float(d_norm)
            return
        if not (r_min_norm <= rad_norm <= r_max_norm and 0.025 <= d_norm <= 0.28):
            return
        if any(np.linalg.norm(offset_norm - item["pos"]) < 0.58 * max(d_norm, item["size"]) * diameter for item in merged):
            return
        status = _classify_hole_status(cx_px, cy_px, 0.5 * d_norm * diameter)
        merged.append({
            "pos": offset_norm,
            "size": float(d_norm),
            "status": status,
            "source": "measured" if status == "empty" else "inferred",
            "detector": detector,
        })

    # 1. Grayscale Canny + ellipse fitting inside ROI
    edges = cv2.Canny(blur, 40, 120)
    for c in cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
        if len(c) < 10:
            continue
        p = (c[:, 0] + [x0, y0] - center) @ matrix
        e = ellipse(p.astype(np.float32)[:, None, :])
        if not e or e[3] < 0.74 or e[4] > 0.09 or cv2.contourArea(c) < 0.65 * np.pi * (e[2] / 2.0) ** 2:
            continue
        d_norm = float(e[2] / diameter)
        c_px = center + (e[0] @ np.linalg.inv(matrix))
        _try_add(np.asarray(e[0], float), d_norm, float(c_px[0]), float(c_px[1]), "grayscale_canny")

    # 2. Hough circle detection inside orthographic rectified patch (handles tilted views + caps RAM)
    rect_patch, rect_diam = rectify_circular_roi(gray, center, matrix, diameter, out_size=384)
    rect_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(rect_patch)
    rect_blur = cv2.GaussianBlur(rect_clahe, (5, 5), 1.0)
    min_r = max(3, int(round(0.015 * rect_diam)))
    max_r = max(min_r + 2, int(round(0.14 * rect_diam)))
    min_dist = max(6, int(round(0.06 * rect_diam)))
    circles = cv2.HoughCircles(
        rect_blur,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=min_dist,
        param1=90,
        param2=24,
        minRadius=min_r,
        maxRadius=max_r,
    )
    if circles is not None:
        inv_mat = np.linalg.inv(matrix)
        patch_to_orig = diameter / rect_diam
        for cx_p, cy_p, r_p in circles[0]:
            offset = np.array([float(cx_p) - 192.0, float(cy_p) - 192.0], float) * patch_to_orig
            c_px = center + (offset @ inv_mat)
            _try_add(offset, float(2.0 * r_p / rect_diam), float(c_px[0]), float(c_px[1]), "hough_circle")

    return {
        "recovered_bore": recovered_bore,
        "grayscale_holes": [h_item for h_item in merged if h_item["detector"] != "binary_mask"],
        "all_holes": merged,
        "occupied_count": sum(1 for h_item in merged if h_item["status"] == "occupied"),
    }


def correct_and_calibrate(
    rgb: np.ndarray,
    mask: np.ndarray | None,
    evidence: dict[str, Any] | None,
    ratios: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Apply perspective correction (if A4 coplanar) and pixel-to-mm scale estimation."""
    ev = evidence or {"scenario": "uncalibrated"}
    scale_info = scale_evidence(ev, ratios or {})
    warped_rgb = rgb
    warped_mask = mask
    px_per_mm = None
    if ev.get("face_on_paper_plane") and ev.get("corners_px"):
        density = min(4.0, max(rgb.shape[:2]) / 297.0)
        transform = np.diag([density, density, 1.0]) @ homography(ev["corners_px"])
        size = (int(210 * density) + 1, int(297 * density) + 1)
        warped_rgb = cv2.warpPerspective(rgb, transform, size)
        if mask is not None:
            warped_mask = cv2.warpPerspective(mask.astype(np.uint8), transform, size, flags=cv2.INTER_NEAREST) > 0
        px_per_mm = density
    return {
        "rgb": warped_rgb,
        "mask": warped_mask,
        "scale_mm": scale_info.get("scale_mm"),
        "scale_info": scale_info,
        "px_per_mm": px_per_mm,
        "calibrated": scale_info.get("scale_mm") is not None,
    }


def extract_geometric_evidence(
    rgb: np.ndarray,
    mask: np.ndarray | None = None,
    evidence: dict[str, Any] | None = None,
    allow_border_touch: bool = False,
) -> dict[str, Any]:
    """Extract category-independent structured geometric primitives and observations."""
    ev = evidence or {"scenario": "uncalibrated"}
    loc = localize_object(rgb, mask, ev.get("corners_px"), allow_border_touch=allow_border_touch)
    observations: list[GeometricObservation] = []
    out: dict[str, Any] = {
        "localized": loc["found"],
        "bbox_px": loc["bbox_px"],
        "touches_border": loc["touches_border"],
        "observations": observations,
        "primitives": {},
    }
    if not loc["found"]:
        observations.append(GeometricObservation("object_localization", False, 0.0, "unknown", "1", "unavailable"))
        return out

    outer = loc["outer_contour"]
    holes = loc["hole_contours"]
    rect = cv2.minAreaRect(outer)
    length, width = sorted(rect[1], reverse=True)
    area = float(cv2.contourArea(outer))
    fill = area / max(length * width, 1e-6)
    xy = outer[:, 0].astype(float)

    fit = ellipse(outer)
    if fit is None or fit[3] < 0.50 or fit[4] > 0.14:
        observations.append(GeometricObservation("outer_aspect", float(width / max(length, 1e-6)), 0.7, "measured", "1", "verified"))
        out["primitives"] = {"outer_contour": outer, "hole_contours": holes, "rect_length_px": float(length), "rect_width_px": float(width), "fill": float(fill)}
        return out

    center, matrix, diameter, aspect, ell_err = fit
    radial_info = analyze_radial_periodicity(xy, center, matrix)
    eff_diam = max(diameter, radial_info["outer_diameter_px"] or diameter)

    bore_ratio = None
    keyway_info = None
    off_axis_holes: list[tuple[np.ndarray, float]] = []
    for c in holes:
        pts = (c[:, 0] - center) @ matrix
        if aspect > 0.80 and np.linalg.norm(pts.mean(0)) < 0.07 * eff_diam:
            kw = keyed_bore(pts, eff_diam)
            if kw:
                keyway_info = kw
                bore_ratio = kw["bore_diameter"]
                continue
        inner = ellipse(pts.astype(np.float32)[:, None, :])
        if inner is None or inner[3] < 0.72 or inner[4] > 0.10:
            continue
        offset, size = inner[0], float(inner[2] / eff_diam)
        rad = float(np.linalg.norm(offset) / eff_diam)
        if rad < 0.06:
            bore_ratio = size
        elif rad > 0.12 and size < 0.30:
            off_axis_holes.append((offset, size))

    rings = detect_concentric_rings(rgb, outer, center, matrix, eff_diam, bore_ratio or 0.0)
    interior = detect_interior_circular_features(
        rgb,
        outer,
        center,
        matrix,
        eff_diam,
        bore_ratio=bore_ratio,
        outer_bound_ratio=radial_info.get("root_to_outer") or 0.92,
        existing_holes=off_axis_holes,
    )
    if bore_ratio is None and interior["recovered_bore"] is not None:
        bore_ratio = float(interior["recovered_bore"])

    all_holes = interior["all_holes"]
    combined_off_axis = [(item["pos"], item["size"]) for item in all_holes]

    def _check_regular_circle(pts_list: list[tuple[np.ndarray, float]]) -> tuple[bool, float | None, list[float] | None, list[tuple[np.ndarray, float]]]:
        if len(pts_list) < 2:
            return False, None, None, pts_list
        centers_arr = np.array([p for p, _ in pts_list])
        radii = np.linalg.norm(centers_arr, axis=1)
        med_r = float(np.median(radii))
        inliers = [item for item, r_val in zip(pts_list, radii) if abs(r_val - med_r) <= max(0.08 * med_r, 0.02 * eff_diam)]
        if len(inliers) < 2:
            inliers = pts_list
            centers_arr = np.array([p for p, _ in inliers])
            radii = np.linalg.norm(centers_arr, axis=1)
        else:
            centers_arr = np.array([p for p, _ in inliers])
            radii = np.linalg.norm(centers_arr, axis=1)
        angles = np.sort(np.arctan2(centers_arr[:, 1], centers_arr[:, 0]))
        gaps = np.diff(np.r_[angles, angles[0] + 2 * np.pi])
        reg = bool(np.std(gaps) < 0.16 * np.mean(gaps) and np.std(radii) < 0.08 * np.mean(radii))
        pcd = float(2.0 * np.mean(radii) / eff_diam) if reg else None
        ang = np.rad2deg(gaps).tolist() if reg else None
        return reg, pcd, ang, inliers

    regular_bolt_circle, pcd_ratio, angular_spacing, bolt_inliers = _check_regular_circle(combined_off_axis)

    # Record structured observations
    observations.append(GeometricObservation("outer_circularity", float(aspect), float(max(0.0, 1.0 - ell_err)), "measured", "1", "verified"))
    if radial_info["has_periodic_teeth"]:
        observations.append(GeometricObservation("tooth_count", radial_info["tooth_count"], 0.90, "measured", "1", "verified"))
    if bore_ratio is not None:
        bore_src = "estimated" if interior["recovered_bore"] is not None else "measured"
        observations.append(GeometricObservation("central_bore_ratio", float(bore_ratio), 0.85 if bore_src == "measured" else 0.72, bore_src, "1", "verified" if bore_src == "measured" else "unverified"))
    if keyway_info is not None:
        observations.append(GeometricObservation("keyway_present", True, 0.85, "measured", "1", "verified"))
    if rings:
        observations.append(GeometricObservation("concentric_ring_ratios", rings, 0.80, "measured", "1", "verified"))
    if combined_off_axis:
        obs_src = "inferred" if interior["occupied_count"] > 0 else "measured"
        observations.append(GeometricObservation("off_axis_hole_count", len(combined_off_axis), 0.85 if obs_src == "measured" else 0.72, obs_src, "1", "verified" if obs_src == "measured" else "unverified"))
        if regular_bolt_circle and pcd_ratio is not None:
            observations.append(GeometricObservation("regular_pcd_ratio", pcd_ratio, 0.85, obs_src, "1", "verified" if obs_src == "measured" else "unverified"))

    out["primitives"] = {
        "outer_contour": outer,
        "hole_contours": holes,
        "center_px": center.tolist(),
        "matrix": matrix.tolist(),
        "diameter_px": float(eff_diam),
        "aspect": float(aspect),
        "ellipse_error": float(ell_err),
        "rect_length_px": float(length),
        "rect_width_px": float(width),
        "fill": float(fill),
        "radial": radial_info,
        "bore_ratio": bore_ratio,
        "keyway": keyway_info,
        "concentric_rings": rings,
        "off_axis_holes": [(p.tolist(), float(s)) for p, s in combined_off_axis],
        "off_axis_holes_detailed": [
            {
                "pos": item["pos"].tolist(),
                "size": float(item["size"]),
                "status": item["status"],
                "source": item["source"],
                "detector": item["detector"],
            }
            for item in all_holes
        ],
        "occupied_bolt_count": int(interior["occupied_count"]),
        "regular_bolt_circle": regular_bolt_circle,
        "pcd_ratio": pcd_ratio,
        "angular_spacing_deg": angular_spacing,
    }
    return out
