"""Conservative bolt-circle evidence for flange classification without training."""
from ml.inference.geometric_engine import extract_geometric_evidence


def recover_flanges(rgb, rows):
    for row in rows:
        if row["category"] in ("spur_gear", "flange"):
            continue
        evidence = extract_geometric_evidence(rgb, row["mask"], allow_border_touch=False)
        primitive = evidence.get("primitives", {})
        supported = (
            primitive.get("regular_bolt_circle", False)
            and len(primitive.get("off_axis_holes", [])) >= 3
            and primitive.get("bore_ratio") is not None
            and primitive.get("aspect", 0) >= .55
            and primitive.get("ellipse_error", 1) <= .08
            and not primitive.get("radial", {}).get("has_periodic_teeth", False)
        )
        if supported:
            row["flange_evidence"] = dict(
                previous_category=row["category"], method="regular bolt circle and central bore",
                hole_candidates=len(primitive["off_axis_holes"]),
                manual_confirmation_required=True,
            )
            row["category"] = "flange"
            # Expert outputs describe the previous category and cannot be reused.
            row["neural"] = dict(counts={}, ratios={})
    return rows
