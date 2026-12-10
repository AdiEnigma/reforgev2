"""Category E: Feature-level detection and geometric feature reconstruction metrics."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment


def evaluate_feature_detection(
    gt_features: list[dict[str, Any]],
    pred_features: list[dict[str, Any]],
    max_match_distance: float | None = None,
) -> dict[str, Any]:
    """Match predicted features to GT features per class via Hungarian assignment.

    Each feature dict may contain:
      - type: str (required)
      - center: sequence[float] (optional, 2D or 3D coordinates)
      - dimension: float (optional, e.g., diameter/width)
      - visible: bool (optional, defaults to True)
    """
    gt_by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pred_by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for f in gt_features:
        gt_by_type[f["type"]].append(f)
    for f in pred_features:
        pred_by_type[f["type"]].append(f)

    tp = fp = fn = 0
    visible_gt = visible_tp = occluded_gt = 0
    loc_errors: list[float] = []
    dim_errors: list[float] = []

    for ftype in sorted(set(gt_by_type) | set(pred_by_type)):
        g_list = gt_by_type[ftype]
        p_list = pred_by_type[ftype]
        if not g_list:
            fp += len(p_list)
            continue
        if not p_list:
            fn += len(g_list)
            for g in g_list:
                if g.get("visible", True):
                    visible_gt += 1
                else:
                    occluded_gt += 1
            continue

        # Build cost matrix using spatial centers when available, else 0.0
        cost = np.zeros((len(g_list), len(p_list)), dtype=float)
        has_centers = all("center" in g for g in g_list) and all("center" in p for p in p_list)
        if has_centers:
            g_pts = np.asarray([g["center"] for g in g_list], dtype=float)
            p_pts = np.asarray([p["center"] for p in p_list], dtype=float)
            cost = np.linalg.norm(g_pts[:, None, :] - p_pts[None, :, :], axis=-1)

        ri, ci = linear_sum_assignment(cost)
        matched_g: set[int] = set()
        matched_p: set[int] = set()
        for r, c in zip(ri, ci):
            if max_match_distance is not None and has_centers and cost[r, c] > max_match_distance:
                continue
            matched_g.add(r)
            matched_p.add(c)
            tp += 1
            if g_list[r].get("visible", True):
                visible_gt += 1
                visible_tp += 1
            else:
                occluded_gt += 1
            if has_centers:
                loc_errors.append(float(cost[r, c]))
            if g_list[r].get("dimension") is not None and p_list[c].get("dimension") is not None:
                dim_errors.append(abs(float(p_list[c]["dimension"]) - float(g_list[r]["dimension"])))

        for idx, g in enumerate(g_list):
            if idx not in matched_g:
                fn += 1
                if g.get("visible", True):
                    visible_gt += 1
                else:
                    occluded_gt += 1
        fp += len(p_list) - len(matched_p)

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else None
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else None
    f1 = (
        float(2 * precision * recall / (precision + recall))
        if precision is not None and recall is not None and (precision + recall) > 0
        else (0.0 if (precision == 0.0 or recall == 0.0) else None)
    )
    return {
        "n_gt": len(gt_features),
        "n_pred": len(pred_features),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "missing_feature_rate": float(fn / len(gt_features)) if gt_features else None,
        "false_feature_rate": float(fp / len(pred_features)) if pred_features else None,
        "visible_gt_count": visible_gt,
        "occluded_gt_count": occluded_gt,
        "visible_recall": float(visible_tp / visible_gt) if visible_gt > 0 else None,
        "mean_localization_error": float(np.mean(loc_errors)) if loc_errors else None,
        "mean_dimension_error": float(np.mean(dim_errors)) if dim_errors else None,
    }
