"""Phase 5B: Bearing feature solver using the shared geometric engine."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from ml.inference.analytical import ellipse
from ml.inference.geometric_engine import GeometricObservation, extract_geometric_evidence, rectify_circular_roi


def solve_bearing(
    rgb: np.ndarray,
    mask: np.ndarray | None,
    subtype: str = "open",
    evidence: dict[str, Any] | None = None,
    semantic: np.ndarray | None = None,
    scale_mm: float | None = None,
    allow_border_touch: bool = False,
) -> dict[str, Any]:
    """Extract bearing rings, bore, rolling elements, and shield/open evidence."""
    ev = extract_geometric_evidence(rgb, mask, evidence, allow_border_touch=allow_border_touch)
    obs = list(ev["observations"])
    ratios: dict[str, float] = {}
    counts: dict[str, int] = {}
    details: dict[str, Any] = {"localized": ev["localized"], "inferred_subtype": subtype}

    if not ev["localized"]:
        return {"anchor": None, "pixels": None, "ratios": ratios, "counts": counts, "details": details, "observations": obs}

    prim = ev["primitives"]
    if "radial" not in prim:
        # Side-profile rectangular bearing check (width / outer_diameter)
        length = prim.get("rect_length_px", 0.0)
        width = prim.get("rect_width_px", 0.0)
        fill = prim.get("fill", 0.0)
        if length > 0 and fill > 0.90 and 0.035 < (width / length) < 0.55:
            ratios["width"] = float(width / length)
            obs.append(GeometricObservation("bearing_width_ratio", ratios["width"], 0.85, "measured", "1", "verified"))
            return {"anchor": "outer_diameter", "pixels": float(length), "ratios": ratios, "counts": counts, "details": details, "observations": obs}
        return {"anchor": None, "pixels": None, "ratios": ratios, "counts": counts, "details": details, "observations": obs}

    diam_px = float(prim["diameter_px"])
    center = np.asarray(prim["center_px"], float)
    matrix = np.asarray(prim["matrix"], float)
    aspect = float(prim["aspect"])

    if prim.get("bore_ratio") is not None:
        ratios["inner_diameter"] = float(prim["bore_ratio"])
    bore = ratios.get("inner_diameter", 0.0)

    # Select concentric inner_ring_od and outer_ring_id even if >2 edges exist
    rings = sorted(d for d in prim.get("concentric_rings", []) if bore + 0.04 < d < 0.94)
    if bore > 0 and len(rings) >= 2:
        ratios["inner_ring_od"] = float(rings[0])
        ratios["outer_ring_id"] = float(rings[-1])
        obs.append(GeometricObservation("bearing_rings_detected", True, 0.85, "measured", "1", "verified"))

    # Annulus bounds for rolling elements: ball_region_width = (outer_ring_id - inner_ring_od) / 2
    if "inner_ring_od" in ratios and "outer_ring_id" in ratios and ratios["outer_ring_id"] > ratios["inner_ring_od"]:
        r_inner_norm = 0.5 * ratios["inner_ring_od"]
        r_outer_norm = 0.5 * ratios["outer_ring_id"]
        ball_region_width = (ratios["outer_ring_id"] - ratios["inner_ring_od"]) / 2.0
        min_d_norm = max(0.035, 0.45 * ball_region_width)
        max_d_norm = min(0.26, 1.05 * ball_region_width)
    else:
        r_inner_norm = max(0.20, bore / 2.0 + 0.04)
        r_outer_norm = 0.45
        ball_region_width = r_outer_norm - r_inner_norm
        min_d_norm, max_d_norm = 0.04, 0.22
    details["ball_region_width_ratio"] = float(ball_region_width)

    # Hybrid rolling element detection inside ring annulus (closed Canny, partial-arc fit, Hough)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    x, y, w, h = cv2.boundingRect(prim["outer_contour"])
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(gray.shape[1], x + w), min(gray.shape[0], y + h)
    balls: list[tuple[np.ndarray, float, str]] = []

    def _add_ball(pos_norm: np.ndarray, d_norm: float, detector: str) -> None:
        rad_norm = float(np.linalg.norm(pos_norm) / diam_px)
        if not (r_inner_norm <= rad_norm <= r_outer_norm and min_d_norm <= d_norm <= max_d_norm):
            return
        if any(np.linalg.norm(pos_norm - v[0]) < 0.58 * max(d_norm, v[1]) * diam_px for v in balls):
            return
        balls.append((pos_norm, float(d_norm), detector))

    if x1 > x0 + 8 and y1 > y0 + 8:
        roi = gray[y0:y1, x0:x1]
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(roi)
        blur = cv2.GaussianBlur(clahe, (5, 5), 1.0)
        edges = cv2.Canny(blur, 35, 95)

        for c in cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
            if len(c) < 10:
                continue
            p = (c[:, 0] + [x0, y0] - center) @ matrix
            e = ellipse(p.astype(np.float32)[:, None, :])
            if e and e[3] >= 0.74 and e[4] <= 0.10 and cv2.contourArea(c) >= 0.62 * np.pi * (e[2] / 2.0) ** 2:
                _add_ball(np.asarray(e[0], float), float(e[2] / diam_px), "canny_ellipse")
                continue
            # Partial-arc Kasa circle fit for cage-occluded rolling elements (>= 12 edge points)
            if len(p) >= 12 and np.linalg.norm(p.mean(0)) / diam_px >= r_inner_norm:
                px_x, px_y = p[:, 0], p[:, 1]
                A = np.column_stack([2.0 * px_x, 2.0 * px_y, np.ones_like(px_x)])
                b_vec = px_x ** 2 + px_y ** 2
                sol, *_ = np.linalg.lstsq(A, b_vec, rcond=None)
                cx_fit, cy_fit = float(sol[0]), float(sol[1])
                r_sq = float(sol[2] + cx_fit ** 2 + cy_fit ** 2)
                if r_sq > 4.0:
                    r_fit = float(np.sqrt(r_sq))
                    d_norm = 2.0 * r_fit / diam_px
                    if min_d_norm <= d_norm <= max_d_norm:
                        dists = np.hypot(px_x - cx_fit, px_y - cy_fit)
                        rms_err = float(np.sqrt(np.mean((dists - r_fit) ** 2)) / max(r_fit, 1.0))
                        arc_angles = np.sort(np.arctan2(px_y - cy_fit, px_x - cx_fit))
                        arc_span = float(2.0 * np.pi - np.max(np.diff(np.r_[arc_angles, arc_angles[0] + 2.0 * np.pi])))
                        if rms_err <= 0.12 and arc_span >= np.deg2rad(75.0):
                            _add_ball(np.array([cx_fit, cy_fit], float), d_norm, "partial_arc")

        # Annulus-constrained Hough circle detector in orthographic rectified patch (handles tilted views + caps RAM)
        rect_patch, rect_diam = rectify_circular_roi(gray, center, matrix, diam_px, out_size=384)
        rect_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(rect_patch)
        rect_blur = cv2.GaussianBlur(rect_clahe, (5, 5), 1.0)
        min_r = max(3, int(round(0.5 * min_d_norm * rect_diam)))
        max_r = max(min_r + 2, int(round(0.5 * max_d_norm * rect_diam)))
        min_dist = max(5, int(round(0.75 * min_d_norm * rect_diam)))
        circles = cv2.HoughCircles(
            rect_blur,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=min_dist,
            param1=85,
            param2=18,
            minRadius=min_r,
            maxRadius=max_r,
        )
        if circles is not None:
            patch_to_orig = diam_px / rect_diam
            for cx_p, cy_p, r_p in circles[0]:
                pos_norm = np.array([float(cx_p) - 192.0, float(cy_p) - 192.0], float) * patch_to_orig
                _add_ball(pos_norm, float(2.0 * r_p / rect_diam), "hough_circle")

    # Radial consensus filtering
    if len(balls) >= 2:
        radii_px = np.array([np.linalg.norm(v[0]) for v in balls])
        med_r_px = float(np.median(radii_px))
        tol_px = max(0.035 * diam_px, 0.25 * ball_region_width * diam_px)
        balls = [v for v, r_px in zip(balls, radii_px) if abs(r_px - med_r_px) <= tol_px]

    if len(balls) >= 2:
        pos = np.array([v[0] for v in balls])
        radii_norm = np.linalg.norm(pos, axis=1) / diam_px
        angles = np.sort(np.arctan2(pos[:, 1], pos[:, 0]))
        gaps = np.diff(np.r_[angles, angles[0] + 2 * np.pi])

        # Robust periodicity: find best integer total ball count N in [len(balls), 32]
        best_n = len(balls)
        best_err = float("inf")
        for n_cand in range(max(4, len(balls)), 33):
            step = 2.0 * np.pi / n_cand
            k_mult = np.maximum(1, np.round(gaps / step).astype(int))
            if int(k_mult.sum()) != n_cand:
                continue
            err = float(np.mean(np.abs(gaps - k_mult * step)))
            if err < best_err:
                best_err = err
                best_n = n_cand

        step = 2.0 * np.pi / max(best_n, 1)
        periodicity_ok = best_err < 0.22 * step or (len(balls) >= 3 and np.std(gaps) < 0.16 * np.mean(gaps))
        if periodicity_ok:
            pitch_r_norm = float(np.median(radii_norm))
            visually_detected = [
                {
                    "center_norm": (v[0] / diam_px).tolist(),
                    "diameter_ratio": float(v[1]),
                    "angle_deg": float(np.rad2deg(np.arctan2(v[0][1], v[0][0]))),
                    "detector": v[2],
                    "source": "measured",
                }
                for v in balls
            ]
            inferred_missing: list[dict[str, Any]] = []
            for a_start, gap in zip(angles, gaps):
                k_mult = max(1, int(round(gap / step)))
                if k_mult > 1 and best_err < 0.22 * step:
                    for m in range(1, k_mult):
                        inferred_missing.append({
                            "angle_deg": float(np.rad2deg(a_start + m * step)),
                            "radius_ratio": pitch_r_norm,
                            "source": "inferred",
                        })

            est_total = len(visually_detected) + len(inferred_missing)
            counts["visible_ball_count"] = len(visually_detected)
            counts["rolling_element_count"] = est_total
            ratios["rolling_element_diameter"] = float(np.median([d for _, d, _ in balls]))
            ratios["pitch_diameter"] = float(2.0 * pitch_r_norm)
            details["visually_detected_balls"] = visually_detected
            details["inferred_missing_positions"] = inferred_missing
            details["estimated_total_ball_count"] = est_total
            details["inferred_subtype"] = "open"
            obs.append(GeometricObservation("visually_detected_ball_count", len(visually_detected), 0.85, "measured", "1", "verified"))
            total_src = "inferred" if inferred_missing else "measured"
            obs.append(GeometricObservation("estimated_total_ball_count", est_total, 0.78 if inferred_missing else 0.88, total_src, "1", "unverified" if inferred_missing else "verified"))
    elif semantic is not None and aspect > 0.86:
        from ml.datasets.loader import SEMANTICS
        if (semantic == SEMANTICS.index("shield")).any():
            details["inferred_subtype"] = "shielded"
            obs.append(GeometricObservation("shield_present", True, 0.80, "estimated", "1", "unverified"))

    return {
        "anchor": "outer_diameter",
        "pixels": diam_px,
        "ratios": ratios,
        "counts": counts,
        "details": details,
        "observations": obs,
    }
