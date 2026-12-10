"""Unified per-specimen evaluation interface supporting partial ground truth and explicit status codes."""
from __future__ import annotations

from typing import Any

import numpy as np

from ml.datasets.leakage import assess_ground_truth_provenance
from ml.datasets.loader import CLASSES
from ml.evaluation.classification import Classification, fraction
from ml.evaluation.custom_metrics import comparisons, error_summary
from ml.evaluation.registry import REGISTRY_VERSION
from ml.evaluation.segmentation import Segmentation


def _metric_entry(value: Any, status: str, gt_type: str, reason: str | None = None) -> dict[str, Any]:
    ev_map = {
        "independent_gt": "INDEPENDENT_GROUND_TRUTH",
        "internal_consistency": "INTERNAL_CONSISTENCY_ONLY",
        "runtime": "WALL_CLOCK_RUNTIME",
    }
    return {
        "value": value,
        "status": status,
        "implementation_status": "CODE_VERIFIED" if status == "VERIFIED" else status,
        "evidence_type": ev_map.get(gt_type, "HEURISTIC_UNVERIFIED"),
        "ground_truth_type": gt_type,
        "unavailable_reason": reason,
    }


def evaluate_specimen(
    specimen_id: str,
    prediction: dict[str, Any],
    ground_truth: dict[str, Any] | None = None,
    *,
    views_pred: list[dict[str, Any]] | None = None,
    views_gt: list[dict[str, Any]] | None = None,
    geometry_metrics: dict[str, Any] | None = None,
    cad_valid: bool | None = None,
) -> dict[str, Any]:
    """Evaluate a single specimen against partial or full ground truth without fabricating unavailable scores."""
    gt = ground_truth or {}
    provenance = assess_ground_truth_provenance(gt) if gt else {
        "specimen_id": specimen_id,
        "provenance_tiers": [],
        "has_uncertainty": False,
        "issues": ["No ground-truth record supplied"],
    }

    metrics: dict[str, dict[str, Any]] = {}
    pred_cat = prediction.get("predicted_category")
    gt_cat = gt.get("category")

    # 1. Classification
    if gt_cat in CLASSES and pred_cat in CLASSES and "category_probabilities" in prediction:
        clf = Classification()
        clf.add(gt_cat, gt.get("subtype"), prediction)
        s = clf.summary()
        metrics["accuracy"] = _metric_entry(s["accuracy"], "VERIFIED", "independent_gt")
        metrics["brier_score"] = _metric_entry(s["brier_score"], "VERIFIED", "independent_gt")
        metrics["negative_log_likelihood"] = _metric_entry(s["negative_log_likelihood"], "VERIFIED", "independent_gt")
    else:
        reason = "Missing ground-truth category" if gt_cat not in CLASSES else "Missing prediction probabilities"
        for k in ("accuracy", "brier_score", "negative_log_likelihood"):
            metrics[k] = _metric_entry(None, "NOT_APPLICABLE" if gt_cat is None else "BLOCKED", "independent_gt", reason)

    # 2. Segmentation
    if views_pred and views_gt and len(views_pred) == len(views_gt):
        seg = Segmentation()
        scored_views = 0
        for vp, vg in zip(views_pred, views_gt):
            if vg.get("object_mask") is not None and vg.get("semantic_mask") is not None:
                seg.add(vg, vp["object_mask"], vp["semantic_mask"])
                scored_views += 1
        if scored_views > 0:
            ss = seg.summary()
            metrics["object_iou"] = _metric_entry(ss["object_iou"], "VERIFIED", "independent_gt")
            metrics["mean_image_object_iou"] = _metric_entry(ss["mean_image_object_iou"], "VERIFIED", "independent_gt")
            metrics["semantic_miou_foreground"] = _metric_entry(
                ss["semantic_miou_foreground"],
                "VERIFIED" if ss["semantic_miou_foreground"] is not None else "NOT_APPLICABLE",
                "independent_gt",
                None if ss["semantic_miou_foreground"] is not None else "No foreground semantic pixels in GT or prediction",
            )
        else:
            for k in ("object_iou", "mean_image_object_iou", "semantic_miou_foreground"):
                metrics[k] = _metric_entry(None, "BLOCKED", "independent_gt", "No reference masks available")
    else:
        for k in ("object_iou", "mean_image_object_iou", "semantic_miou_foreground"):
            metrics[k] = _metric_entry(None, "BLOCKED", "independent_gt", "No reference segmentation views supplied")

    # 3. Dimensional & Count Accuracy
    gt_dims = gt.get("dimensions_mm")
    if isinstance(gt_dims, dict) and gt_dims and gt_cat != "unknown":
        if gt_cat and pred_cat and gt_cat != pred_cat:
            metrics["dimension_mae_mm"] = _metric_entry(
                None, "NOT_APPLICABLE", "independent_gt", "Predicted category disagrees with GT category"
            )
        elif prediction.get("scale_status") != "calibrated":
            metrics["dimension_mae_mm"] = _metric_entry(
                None, "NOT_APPLICABLE", "independent_gt", "Physical scale unavailable (uncalibrated)"
            )
        else:
            excluded = {s.get("feature") for s in prediction.get("scale_observations", []) if s.get("scale_mm") is not None}
            rows = comparisons(gt_dims, prediction.get("physical_parameters", {}), excluded)
            summ = error_summary(rows)
            metrics["dimension_mae_mm"] = _metric_entry(
                summ["mae"],
                "VERIFIED" if summ["mae"] is not None else "NOT_APPLICABLE",
                "independent_gt",
                None if summ["mae"] is not None else "No matched calibrated dimension predictions",
            )
    else:
        metrics["dimension_mae_mm"] = _metric_entry(
            None,
            "NOT_APPLICABLE" if gt_cat == "unknown" else "BLOCKED",
            "independent_gt",
            "Unknown category" if gt_cat == "unknown" else "No ground-truth dimensions_mm supplied",
        )

    gt_counts = gt.get("feature_counts")
    if isinstance(gt_counts, dict) and gt_counts and gt_cat != "unknown":
        if gt_cat and pred_cat and gt_cat != pred_cat:
            metrics["count_exact_accuracy"] = _metric_entry(
                None, "NOT_APPLICABLE", "independent_gt", "Predicted category disagrees with GT category"
            )
        else:
            rows = comparisons(gt_counts, prediction.get("discrete_parameters", {}), counts=True)
            summ = error_summary(rows, counts=True)
            metrics["count_exact_accuracy"] = _metric_entry(
                summ["exact_accuracy"],
                "VERIFIED" if summ["exact_accuracy"] is not None else "NOT_APPLICABLE",
                "independent_gt",
                None if summ["exact_accuracy"] is not None else "No matched count predictions",
            )
    else:
        metrics["count_exact_accuracy"] = _metric_entry(
            None,
            "NOT_APPLICABLE" if gt_cat == "unknown" else "BLOCKED",
            "independent_gt",
            "Unknown category" if gt_cat == "unknown" else "No ground-truth feature_counts supplied",
        )

    # 4. 3D Reconstruction
    if geometry_metrics and geometry_metrics.get("normalized"):
        norm = geometry_metrics["normalized"]
        metrics["normalized_volumetric_iou"] = _metric_entry(norm.get("volumetric_iou"), "VERIFIED", "independent_gt")
        metrics["normalized_chamfer"] = _metric_entry(norm.get("chamfer"), "VERIFIED", "independent_gt")
    else:
        reason = (geometry_metrics or {}).get("reason", "No reference 3D model or verified CAD export")
        metrics["normalized_volumetric_iou"] = _metric_entry(None, "BLOCKED", "independent_gt", reason)
        metrics["normalized_chamfer"] = _metric_entry(None, "BLOCKED", "independent_gt", reason)

    if geometry_metrics and geometry_metrics.get("physical_mm"):
        phys = geometry_metrics["physical_mm"]
        metrics["physical_volumetric_iou"] = _metric_entry(phys.get("volumetric_iou"), "VERIFIED", "independent_gt")
        metrics["physical_chamfer_mm"] = _metric_entry(phys.get("chamfer"), "VERIFIED", "independent_gt")
    else:
        reason = (geometry_metrics or {}).get("reason", "Physical scale or 3D reference unavailable")
        metrics["physical_volumetric_iou"] = _metric_entry(None, "NOT_APPLICABLE", "independent_gt", reason)
        metrics["physical_chamfer_mm"] = _metric_entry(None, "NOT_APPLICABLE", "independent_gt", reason)

    # 5. CAD Validity (internal consistency)
    if cad_valid is not None:
        metrics["valid_cad"] = _metric_entry(float(bool(cad_valid)), "VERIFIED", "internal_consistency")
    else:
        metrics["valid_cad"] = _metric_entry(None, "NOT_APPLICABLE", "internal_consistency", "CAD export not attempted")

    return {
        "registry_version": REGISTRY_VERSION,
        "specimen_id": specimen_id,
        "predicted_category": pred_cat,
        "ground_truth_category": gt_cat,
        "provenance": provenance,
        "metrics": metrics,
    }


def aggregate_specimens(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-specimen records, tracking scored vs unavailable counts without imputing zeros."""
    metric_names = sorted({name for r in records for name in r.get("metrics", {})})
    summary: dict[str, Any] = {"n_specimens": len(records), "metrics": {}}
    for name in metric_names:
        values = [r["metrics"][name]["value"] for r in records if r["metrics"].get(name, {}).get("value") is not None]
        statuses = {}
        for r in records:
            st = r["metrics"].get(name, {}).get("status", "MISSING")
            statuses[st] = statuses.get(st, 0) + 1
        arr = np.asarray(values, dtype=float)
        summary["metrics"][name] = {
            "n_scored": len(values),
            "coverage": fraction(len(values), len(records)),
            "mean": float(arr.mean()) if len(arr) else None,
            "median": float(np.median(arr)) if len(arr) else None,
            "std": float(arr.std(ddof=1)) if len(arr) > 1 else (0.0 if len(arr) == 1 else None),
            "statuses": statuses,
        }
    return summary
