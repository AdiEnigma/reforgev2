"""Category B: Object localization, bounding-box, and keypoint metrics."""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def bbox_from_mask(mask: np.ndarray) -> tuple[float, float, float, float] | None:
    """Return [x0, y0, x1, y1] bounding box of a boolean mask, or None if empty."""
    ys, xs = np.nonzero(np.asarray(mask, dtype=bool))
    if len(xs) == 0:
        return None
    return (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))


def bbox_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    ax0, ay0, ax1, ay1 = box_a
    bx0, by0, bx1, by1 = box_b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def evaluate_localization(
    gt_boxes: list[tuple[float, float, float, float] | None],
    pred_boxes: list[tuple[float, float, float, float] | None],
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute bounding-box IoU, precision/recall@threshold, and center-point localization errors."""
    if len(gt_boxes) != len(pred_boxes):
        raise ValueError("gt_boxes and pred_boxes must have the same length")
    ious: list[float] = []
    center_errors_px: list[float] = []
    norm_errors: list[float] = []
    tp = fp = fn = 0

    for gt, pred in zip(gt_boxes, pred_boxes):
        if gt is None and pred is None:
            continue
        if gt is None and pred is not None:
            fp += 1
            continue
        if gt is not None and pred is None:
            fn += 1
            ious.append(0.0)
            continue
        assert gt is not None and pred is not None
        val = bbox_iou(gt, pred)
        ious.append(val)
        if val >= iou_threshold:
            tp += 1
        else:
            fp += 1
            fn += 1
        gcx, gcy = 0.5 * (gt[0] + gt[2]), 0.5 * (gt[1] + gt[3])
        pcx, pcy = 0.5 * (pred[0] + pred[2]), 0.5 * (pred[1] + pred[3])
        err = math.hypot(pcx - gcx, pcy - gcy)
        diag = math.hypot(gt[2] - gt[0], gt[3] - gt[1])
        center_errors_px.append(err)
        if diag > 1e-6:
            norm_errors.append(err / diag)

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else None
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else None
    return {
        "n_gt": sum(b is not None for b in gt_boxes),
        "n_pred": sum(b is not None for b in pred_boxes),
        "iou_threshold": iou_threshold,
        "mean_bbox_iou": float(np.mean(ious)) if ious else None,
        "bbox_precision": precision,
        "bbox_recall": recall,
        "mean_center_error_px": float(np.mean(center_errors_px)) if center_errors_px else None,
        "mean_normalized_center_error": float(np.mean(norm_errors)) if norm_errors else None,
    }


def evaluate_keypoints(
    gt_keypoints: np.ndarray,
    pred_keypoints: np.ndarray,
    gt_visible: np.ndarray,
    normalizer: float,
    pck_thresholds: tuple[float, ...] = (0.05, 0.10),
) -> dict[str, Any]:
    """Compute keypoint localization error (px) and PCK at normalized distance thresholds."""
    gt_kp = np.asarray(gt_keypoints, dtype=float)
    pred_kp = np.asarray(pred_keypoints, dtype=float)
    vis = np.asarray(gt_visible, dtype=bool)
    if gt_kp.shape != pred_kp.shape or gt_kp.shape[:-1] != vis.shape:
        raise ValueError("Shape mismatch between keypoints and visibility mask")
    if normalizer <= 0:
        raise ValueError("normalizer must be positive")
    if not vis.any():
        return {
            "n_visible": 0,
            "mean_error_px": None,
            "median_error_px": None,
            "pck": {str(t): None for t in pck_thresholds},
        }
    dists = np.linalg.norm(pred_kp[vis] - gt_kp[vis], axis=-1)
    norm_dists = dists / float(normalizer)
    return {
        "n_visible": int(vis.sum()),
        "mean_error_px": float(dists.mean()),
        "median_error_px": float(np.median(dists)),
        "pck": {str(t): float((norm_dists <= t).mean()) for t in pck_thresholds},
    }
