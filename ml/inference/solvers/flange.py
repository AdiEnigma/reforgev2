"""Phase 5B: Flange feature solver using the shared geometric engine."""
from __future__ import annotations

from typing import Any

import numpy as np

from ml.inference.geometric_engine import GeometricObservation, extract_geometric_evidence


def solve_flange(
    rgb: np.ndarray,
    mask: np.ndarray | None,
    subtype: str = "plain",
    evidence: dict[str, Any] | None = None,
    semantic: np.ndarray | None = None,
    scale_mm: float | None = None,
    allow_border_touch: bool = False,
) -> dict[str, Any]:
    """Extract flange outer diameter, bore, bolt-hole count/PCD/spacing, and hub."""
    ev = extract_geometric_evidence(rgb, mask, evidence, allow_border_touch=allow_border_touch)
    obs = list(ev["observations"])
    ratios: dict[str, float] = {}
    counts: dict[str, int] = {}
    details: dict[str, Any] = {"localized": ev["localized"]}

    if not ev["localized"]:
        return {"anchor": None, "pixels": None, "ratios": ratios, "counts": counts, "details": details, "observations": obs}

    prim = ev["primitives"]
    if "radial" not in prim:
        length = prim.get("rect_length_px", 0.0)
        width = prim.get("rect_width_px", 0.0)
        fill = prim.get("fill", 0.0)
        if length > 0 and fill > 0.90 and 0.035 < (width / length) < 0.55:
            ratios["thickness"] = float(width / length)
            obs.append(GeometricObservation("flange_thickness_ratio", ratios["thickness"], 0.85, "measured", "1", "verified"))
            return {"anchor": "outer_diameter", "pixels": float(length), "ratios": ratios, "counts": counts, "details": details, "observations": obs}
        return {"anchor": None, "pixels": None, "ratios": ratios, "counts": counts, "details": details, "observations": obs}

    diam_px = float(prim["diameter_px"])
    if prim.get("bore_ratio") is not None:
        ratios["bore_diameter"] = float(prim["bore_ratio"])

    off_axis = prim.get("off_axis_holes", [])
    detailed_holes = prim.get("off_axis_holes_detailed", [])
    empty_holes = [h for h in detailed_holes if h.get("status") == "empty"]
    occupied_holes = [h for h in detailed_holes if h.get("status") == "occupied"]
    if occupied_holes:
        details["occupied_bolt_positions"] = occupied_holes
        details["empty_hole_positions"] = empty_holes
        obs.append(GeometricObservation("occupied_bolt_count", len(occupied_holes), 0.72, "inferred", "1", "unverified"))

    if prim.get("regular_bolt_circle") and len(off_axis) >= 2:
        counts["hole_count"] = len(off_axis)
        ratios["hole_diameter"] = float(np.median([s for _, s in off_axis]))
        ratios["pitch_circle_diameter"] = float(prim["pcd_ratio"])
        details["angular_spacing_degrees"] = prim["angular_spacing_deg"]
        hole_src = "inferred" if occupied_holes else "measured"
        obs.append(GeometricObservation("bolt_hole_count", len(off_axis), 0.90 if not occupied_holes else 0.75, hole_src, "1", "verified" if not occupied_holes else "unverified"))
        obs.append(GeometricObservation("pitch_circle_diameter_ratio", ratios["pitch_circle_diameter"], 0.90, hole_src, "1", "verified" if not occupied_holes else "unverified"))
    elif len(off_axis) >= 3 and prim.get("aspect", 0.0) > 0.92:
        details["irregular_bolt_pattern"] = True

    bore = ratios.get("bore_diameter", 0.0)
    rings = [d for d in prim.get("concentric_rings", []) if d > bore + 0.04]
    if bore > 0 and len(rings) >= 1 and subtype in ("hubbed", "raised_face"):
        key = "hub_diameter" if subtype == "hubbed" else "raised_face_diameter"
        ratios[key] = float(rings[0])
        obs.append(GeometricObservation(key + "_ratio", float(rings[0]), 0.80, "measured", "1", "verified"))

    return {
        "anchor": "outer_diameter",
        "pixels": diam_px,
        "ratios": ratios,
        "counts": counts,
        "details": details,
        "observations": obs,
    }
