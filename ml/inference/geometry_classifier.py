"""Phase 5C: Geometry-assisted classification combining neural probabilities with geometric evidence."""
from __future__ import annotations

from typing import Any

import numpy as np

from ml.datasets.loader import CLASSES
from ml.inference.geometric_engine import extract_geometric_evidence


def geometry_assisted_classification(
    probs: np.ndarray,
    views: list[dict[str, Any]],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Adjust neural class probabilities using category-independent geometric evidence.

    Never blindly overrides high-confidence neural predictions; records all evidence
    and conflicts transparently.
    """
    adjusted = np.asarray(probs, dtype=np.float64).copy()
    idx_gear = CLASSES.index("spur_gear")
    idx_flange = CLASSES.index("flange")
    idx_bearing = CLASSES.index("bearing")
    idx_plate = CLASSES.index("plate_with_holes")

    evidence_records: list[dict[str, Any]] = []
    votes = {idx_gear: 0.0, idx_flange: 0.0, idx_bearing: 0.0}
    conflicts: list[str] = []

    for i, v in enumerate(views):
        rgb = v.get("rgb")
        mask = v.get("object_mask")
        if rgb is None or mask is None:
            continue
        ev = extract_geometric_evidence(rgb, mask, v.get("evidence"), allow_border_touch=True)
        if not ev["localized"]:
            continue
        prim = ev["primitives"]
        if "radial" not in prim:
            continue
        aspect = float(prim.get("aspect", 0.0))
        if aspect < 0.65:
            continue

        has_teeth = bool(prim["radial"].get("has_periodic_teeth")) and aspect >= 0.75 and float(prim.get("ellipse_error", 1.0)) <= 0.08
        rings = prim.get("concentric_rings") or []
        bore = prim.get("bore_ratio")
        off_axis = prim.get("off_axis_holes") or []
        reg_bolt = bool(prim.get("regular_bolt_circle"))

        rec = {
            "view": i,
            "aspect": aspect,
            "has_periodic_teeth": has_teeth,
            "tooth_count": prim["radial"].get("tooth_count"),
            "concentric_ring_count": len(rings),
            "bore_ratio": bore,
            "off_axis_hole_count": len(off_axis),
            "regular_bolt_circle": reg_bolt,
            "observations": [o.to_dict() for o in ev["observations"]],
        }
        evidence_records.append(rec)

        if has_teeth and not reg_bolt and len(rings) < 2:
            votes[idx_gear] += 0.45
        elif reg_bolt and len(off_axis) >= 3 and bore is not None and not has_teeth:
            votes[idx_flange] += 0.50
        elif reg_bolt and len(off_axis) >= 2 and not has_teeth:
            votes[idx_flange] += 0.30
        elif len(rings) >= 2 and bore is not None and not reg_bolt and not has_teeth:
            votes[idx_bearing] += 0.25

    if any(val > 0 for val in votes.values()):
        top_neural = int(np.argmax(adjusted))
        top_prob = float(adjusted[top_neural])
        for cls_idx, boost in votes.items():
            if boost > 0 and top_neural != cls_idx and top_prob >= 0.70:
                conflicts.append(
                    f"Geometric evidence favors {CLASSES[cls_idx]} while neural confidence for {CLASSES[top_neural]} is {top_prob:.3f}"
                )
        # Apply evidence-weighted update for ambiguous predictions or circular target classes;
        # avoid diluting confident non-circular classes (bracket / stepped_shaft / plate_with_holes).
        if top_prob < 0.70 or top_neural in (idx_gear, idx_flange, idx_bearing):
            best_geo_cls = max(votes, key=lambda k: votes[k])
            best_geo_vote = votes[best_geo_cls]
            for cls_idx, boost in votes.items():
                if boost > 0:
                    adjusted[cls_idx] += min(boost, 0.55)
            # Attenuate contradicted circular prediction when strong unambiguous geometric evidence disagrees
            if best_geo_vote >= 0.40 and top_neural != best_geo_cls and top_neural in (idx_gear, idx_flange, idx_bearing):
                adjusted[top_neural] *= 0.40
            if votes[idx_gear] > 0 and top_neural == idx_plate and top_prob < 0.70:
                adjusted[idx_plate] *= 0.65

            total = float(adjusted.sum())
            if total > 0:
                adjusted /= total

    return adjusted, {
        "views_analyzed": len(evidence_records),
        "view_evidence": evidence_records,
        "votes": {CLASSES[k]: float(v) for k, v in votes.items() if v > 0},
        "conflicts": conflicts,
    }
