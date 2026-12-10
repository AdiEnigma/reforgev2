"""Category F & G: CAD completeness and mathematical geometric constraint checks.

Note: These are mathematical geometry and recipe-consistency checks, NOT formal
GD&T compliance or manufacturing certification.
"""
from __future__ import annotations

import math
from typing import Any


def check_geometric_constraints(recipe: dict[str, Any] | None) -> dict[str, Any]:
    """Evaluate category-specific geometric clearance, wall-thickness, and consistency constraints."""
    if not recipe or not isinstance(recipe.get("parameters"), dict):
        return {
            "applicable": False,
            "checks": {},
            "min_wall_thickness_mm": None,
            "constraint_satisfaction_rate": None,
            "violations": ["No parametric recipe available"],
        }

    cat = recipe.get("category")
    p = recipe["parameters"]
    checks: dict[str, bool] = {}
    walls: list[float] = []
    violations: list[str] = []

    if cat == "spur_gear":
        od = p.get("outer_diameter")
        rd = p.get("root_diameter")
        bd = p.get("bore_diameter")
        tc = p.get("tooth_count")
        if od is not None and rd is not None:
            ok = od > rd > 0
            checks["tooth_depth_positive"] = ok
            if not ok:
                violations.append(f"outer_diameter ({od}) must exceed root_diameter ({rd})")
        if rd is not None and bd is not None and bd > 0:
            ok = rd > bd
            checks["bore_clears_root"] = ok
            walls.append(0.5 * (rd - bd))
            if not ok:
                violations.append(f"root_diameter ({rd}) must exceed bore_diameter ({bd})")
        if tc is not None:
            ok = int(tc) >= 12
            checks["minimum_tooth_count"] = ok
            if not ok:
                violations.append(f"tooth_count ({tc}) < 12")

    elif cat == "bearing":
        keys = ("inner_diameter", "inner_ring_od", "pitch_diameter", "outer_ring_id", "outer_diameter")
        vals = [p.get(k) for k in keys]
        if all(v is not None for v in vals):
            ok = all(a < b for a, b in zip(vals, vals[1:]))
            checks["concentric_ring_ordering"] = ok
            walls.extend([0.5 * (vals[1] - vals[0]), 0.5 * (vals[4] - vals[3])])
            if not ok:
                violations.append("Bearing radial ring ordering violated")
        elif p.get("inner_diameter") is not None and p.get("outer_diameter") is not None:
            ok = p["outer_diameter"] > p["inner_diameter"] > 0
            checks["bore_clears_outer"] = ok
            walls.append(0.5 * (p["outer_diameter"] - p["inner_diameter"]))

    elif cat == "flange":
        od = p.get("outer_diameter")
        bd = p.get("bore_diameter")
        pcd = p.get("pitch_circle_diameter")
        hd = p.get("hole_diameter")
        if od is not None and bd is not None:
            checks["bore_clears_outer"] = od > bd > 0
            walls.append(0.5 * (od - bd))
        if all(v is not None for v in (bd, pcd, hd, od)):
            inner_clear = (pcd - hd) > bd
            outer_clear = (pcd + hd) < od
            checks["bolt_circle_inner_clearance"] = inner_clear
            checks["bolt_circle_outer_clearance"] = outer_clear
            walls.extend([0.5 * (pcd - hd - bd), 0.5 * (od - (pcd + hd))])
            if not inner_clear:
                violations.append("Bolt holes intersect bore")
            if not outer_clear:
                violations.append("Bolt holes breach outer diameter")

    elif cat == "stepped_shaft":
        lengths = p.get("stage_lengths") or []
        diams = p.get("stage_diameters") or []
        if lengths and diams:
            checks["positive_stage_dimensions"] = all(x > 0 for x in lengths) and all(d > 0 for d in diams)
            if p.get("total_length") is not None:
                checks["stage_length_sum_consistent"] = math.isclose(
                    sum(lengths), float(p["total_length"]), rel_tol=1e-2, abs_tol=0.1
                )
            walls.append(0.5 * min(diams))

    elif cat in ("bracket", "plate_with_holes"):
        thickness = p.get("thickness")
        if thickness is not None:
            checks["positive_thickness"] = thickness > 0
            walls.append(float(thickness))

    min_wall = float(min(walls)) if walls else None
    if min_wall is not None:
        checks["positive_wall_thickness"] = min_wall > 0
    rate = float(sum(checks.values()) / len(checks)) if checks else None
    return {
        "applicable": len(checks) > 0,
        "checks": checks,
        "min_wall_thickness_mm": min_wall,
        "constraint_satisfaction_rate": rate,
        "violations": violations,
    }


def assess_cad_completeness(result: dict[str, Any], cad_valid: bool | None = None) -> dict[str, Any]:
    """Explicitly separate CAD generation, structural validity, completeness, and editability."""
    recipe = result.get("exported_recipe") or result.get("recipe")
    status = result.get("reconstruction_status", "insufficient_evidence")
    return {
        "generation_succeeded": recipe is not None,
        "structurally_valid": bool(cad_valid) if cad_valid is not None else False,
        "complete_features": status == "complete",
        "parametrically_editable": bool(recipe and isinstance(recipe.get("parameters"), dict) and len(recipe["parameters"]) > 0),
        "reconstruction_status": status,
    }
