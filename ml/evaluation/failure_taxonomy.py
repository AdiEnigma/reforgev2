"""Structured specimen-level failure taxonomy and aggregation."""
from __future__ import annotations

from collections import Counter
from typing import Any

FAILURE_CATEGORIES = (
    "incorrect_classification",
    "unknown_false_acceptance",
    "segmentation_failure",
    "feature_omission",
    "false_feature_detection",
    "dimensional_error",
    "calibration_failure",
    "multi_view_inconsistency",
    "reconstruction_incompleteness",
    "invalid_cad_topology",
    "step_export_failure",
    "geometric_mismatch",
    "constraint_violation",
    "runtime_failure",
)


def classify_specimen_failures(
    specimen_id: str,
    prediction: dict[str, Any],
    ground_truth: dict[str, Any] | None = None,
    *,
    object_iou: float | None = None,
    cad_valid: bool | None = None,
    constraint_rate: float | None = None,
    runtime_error: str | None = None,
    iou_threshold: float = 0.5,
) -> list[dict[str, Any]]:
    """Assign standardized failure categories to a specimen without dropping failed cases."""
    gt = ground_truth or {}
    failures: list[dict[str, Any]] = []

    def add(cat: str, stage: str, recoverable: bool, desc: str) -> None:
        failures.append({
            "specimen_id": specimen_id,
            "failure_category": cat,
            "stage": stage,
            "recoverable": recoverable,
            "description": desc,
        })

    if runtime_error:
        add("runtime_failure", "pipeline", False, runtime_error)
        return failures

    gt_cat = gt.get("category")
    pred_cat = prediction.get("predicted_category")
    if gt_cat and pred_cat and gt_cat != pred_cat:
        if gt_cat == "unknown" and not prediction.get("unknown_rejected"):
            add("unknown_false_acceptance", "classification", True, f"Unknown specimen accepted as {pred_cat}")
        else:
            add("incorrect_classification", "classification", True, f"Expected {gt_cat}, predicted {pred_cat}")

    if object_iou is not None and object_iou < iou_threshold:
        add("segmentation_failure", "segmentation", True, f"Object IoU {object_iou:.3f} < {iou_threshold:.2f}")

    if any("disagree" in w.lower() for w in prediction.get("warnings", [])):
        add("multi_view_inconsistency", "fusion", True, "View categories disagreed during multi-view fusion")

    if gt_cat != "unknown":
        status = prediction.get("reconstruction_status")
        if status in ("exterior_only", "insufficient_evidence"):
            add("reconstruction_incompleteness", "reconstruction", True, f"Reconstruction status: {status}")
        if cad_valid is False:
            add("step_export_failure", "cad_export", False, "CAD export or STEP re-import validation failed")
        if constraint_rate is not None and constraint_rate < 1.0:
            add("constraint_violation", "engineering", True, f"Geometric constraint satisfaction {constraint_rate:.2f} < 1.0")

    return failures


def aggregate_failures(failure_records: list[dict[str, Any]], total_specimens: int) -> dict[str, Any]:
    counts = Counter(r["failure_category"] for r in failure_records)
    affected = len({r["specimen_id"] for r in failure_records})
    return {
        "total_specimens": total_specimens,
        "specimens_with_failures": affected,
        "specimen_failure_rate": float(affected / total_specimens) if total_specimens > 0 else None,
        "counts_by_category": dict(sorted(counts.items())),
    }
