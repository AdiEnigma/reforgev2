"""Phase 5B: Spur Gear feature solver using the shared geometric engine."""
from __future__ import annotations

from typing import Any

import numpy as np

from ml.inference.geometric_engine import GeometricObservation, extract_geometric_evidence


def solve_spur_gear(
    rgb: np.ndarray,
    mask: np.ndarray | None,
    subtype: str = "standard",
    evidence: dict[str, Any] | None = None,
    semantic: np.ndarray | None = None,
    scale_mm: float | None = None,
    allow_border_touch: bool = False,
) -> dict[str, Any]:
    """Extract spur gear geometric features and structured observations."""
    ev = extract_geometric_evidence(rgb, mask, evidence, allow_border_touch=allow_border_touch)
    obs = list(ev["observations"])
    ratios: dict[str, float] = {}
    counts: dict[str, int] = {}
    details: dict[str, Any] = {"localized": ev["localized"], "keyway_observed": False}

    if not ev["localized"]:
        return {"anchor": None, "pixels": None, "ratios": ratios, "counts": counts, "details": details, "observations": obs}

    prim = ev["primitives"]
    radial_info = prim.get("radial")
    if not radial_info:
        return {"anchor": None, "pixels": None, "ratios": ratios, "counts": counts, "details": details, "observations": obs}

    diam_px = float(prim["diameter_px"])
    anchor = "outer_diameter"
    tooth_count = radial_info.get("tooth_count")
    root_to_outer = radial_info.get("root_to_outer")

    if tooth_count is not None:
        counts["tooth_count"] = int(tooth_count)
        details["module_ratio"] = float(1.0 / (tooth_count + 2))
        if scale_mm is not None:
            details["module_mm"] = float(scale_mm / (tooth_count + 2))
            obs.append(GeometricObservation("gear_module_mm", details["module_mm"], 0.85, "estimated", "mm", "unverified"))
    if root_to_outer is not None:
        ratios["root_diameter"] = float(root_to_outer)
        details["root_to_outer"] = float(root_to_outer)
        obs.append(GeometricObservation("root_diameter_ratio", float(root_to_outer), 0.85, "measured", "1", "verified"))

    if prim.get("keyway"):
        kw = prim["keyway"]
        ratios["bore_diameter"] = float(kw["bore_diameter"])
        ratios["keyway_width"] = float(kw["keyway_width"])
        ratios["keyway_depth"] = float(kw["keyway_depth"])
        details["keyway_observed"] = True
    elif prim.get("bore_ratio") is not None:
        ratios["bore_diameter"] = float(prim["bore_ratio"])

    bore = ratios.get("bore_diameter", 0.0)
    root_bound = root_to_outer if root_to_outer is not None else 0.85

    # Filter false web holes: must lie strictly in the web annulus [bore + 0.04, root_bound - 0.04]
    valid_web = []
    detailed_holes = prim.get("off_axis_holes_detailed", [])
    valid_occupied = []
    for idx_h, (pos, size) in enumerate(prim.get("off_axis_holes", [])):
        r_norm = float(np.hypot(pos[0], pos[1]) / diam_px)
        if bore + 0.04 < r_norm + size / 2 < root_bound - 0.03:
            valid_web.append((np.asarray(pos, float), size, r_norm))
            if idx_h < len(detailed_holes) and detailed_holes[idx_h].get("status") == "occupied":
                valid_occupied.append(detailed_holes[idx_h])

    if valid_occupied:
        details["occupied_web_hole_positions"] = valid_occupied

    if len(valid_web) >= 2:
        radii = np.array([x[2] for x in valid_web])
        angles = np.sort(np.arctan2([x[0][1] for x in valid_web], [x[0][0] for x in valid_web]))
        gaps = np.diff(np.r_[angles, angles[0] + 2 * np.pi])
        if np.std(gaps) < 0.18 * np.mean(gaps) and np.std(radii) < 0.08 * np.mean(radii):
            counts["hole_count"] = len(valid_web)
            ratios["hole_diameter"] = float(np.median([x[1] for x in valid_web]))
            ratios["web_pitch_circle_diameter"] = float(2.0 * np.mean(radii))
            details["angular_spacing_degrees"] = np.rad2deg(gaps).tolist()
            web_src = "inferred" if valid_occupied else "measured"
            obs.append(GeometricObservation("web_hole_count", len(valid_web), 0.85 if not valid_occupied else 0.72, web_src, "1", "verified" if not valid_occupied else "unverified"))

    rings = [d for d in prim.get("concentric_rings", []) if d > bore + 0.04 and d < root_bound - 0.04]
    if bore > 0 and rings and subtype == "hubbed":
        ratios["hub_diameter"] = float(rings[0])
        obs.append(GeometricObservation("hub_diameter_ratio", float(rings[0]), 0.75, "measured", "1", "verified"))

    return {
        "anchor": anchor,
        "pixels": diam_px,
        "ratios": ratios,
        "counts": counts,
        "details": details,
        "observations": obs,
    }
