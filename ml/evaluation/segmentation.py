"""Accumulate dense supervision in original-image coordinates."""
import math
import numpy as np
from scipy.ndimage import binary_erosion
from ml.datasets.loader import SEMANTICS
from ml.evaluation.classification import fraction


def boundary_metrics(gt_mask, pred_mask, dilation_ratio=0.02):
    """Compute Boundary IoU and Boundary F1 on morphological contour bands."""
    gt = np.asarray(gt_mask, dtype=bool)
    pred = np.asarray(pred_mask, dtype=bool)
    if not gt.any() and not pred.any():
        return None, None
    h, w = gt.shape
    radius = max(1, int(round(dilation_ratio * math.hypot(h, w))))
    struct = np.ones((2 * radius + 1, 2 * radius + 1), dtype=bool)
    gt_b = gt ^ binary_erosion(gt, structure=struct, border_value=0)
    pred_b = pred ^ binary_erosion(pred, structure=struct, border_value=0)
    tp = int((gt_b & pred_b).sum())
    fp = int((~gt_b & pred_b).sum())
    fn = int((gt_b & ~pred_b).sum())
    return fraction(tp, tp + fp + fn), fraction(2 * tp, 2 * tp + fp + fn)


class Segmentation:
    def __init__(self):
        self.semantic = np.zeros((len(SEMANTICS), len(SEMANTICS)), np.int64)
        self.tp = self.fp = self.fn = self.n = 0
        self.image_ious = []
        self.boundary_ious = []
        self.boundary_f1s = []

    def add(self, truth, obj, sem):
        mask = np.asarray(truth["object_mask"], bool)
        predicted = np.asarray(obj, bool)
        labels = np.asarray(truth["semantic_mask"], dtype=np.int64)
        lm = np.asarray(sem, dtype=np.int64)
        if mask.shape != predicted.shape or labels.shape != lm.shape:
            raise ValueError("Inference must return segmentation in original-image coordinates")
        if lm.min()<0 or lm.max()>=len(SEMANTICS): raise ValueError("Invalid predicted semantic ID")
        tp, fp, fn = (int(v.sum()) for v in (mask & predicted, ~mask & predicted, mask & ~predicted))
        self.tp += tp
        self.fp += fp
        self.fn += fn
        self.n += 1
        self.image_ious.append(fraction(tp, tp + fp + fn))
        b_iou, b_f1 = boundary_metrics(mask, predicted)
        self.boundary_ious.append(b_iou)
        self.boundary_f1s.append(b_f1)
        valid = labels != 255
        if valid.any():
            ids = labels[valid]
            if ids.min() < 0 or ids.max() >= len(SEMANTICS):
                raise ValueError("Invalid ground-truth semantic ID")
            self.semantic += np.bincount((ids * len(SEMANTICS) + lm[valid]).ravel(), minlength=len(SEMANTICS)**2).reshape(self.semantic.shape)

    def summary(self):
        tp = self.semantic.diagonal()
        actual = self.semantic.sum(axis=1)
        union = actual + self.semantic.sum(axis=0) - tp
        fg = (np.arange(len(SEMANTICS)) > 0) & (union > 0)
        scored_ious = [v for v in self.image_ious if v is not None]
        scored_b_ious = [v for v in self.boundary_ious if v is not None]
        scored_b_f1s = [v for v in self.boundary_f1s if v is not None]
        return dict(n_images=self.n, foreground_pixels=self.tp+self.fn, object_iou=fraction(self.tp,self.tp+self.fp+self.fn),
                    mean_image_object_iou=float(np.mean(scored_ious)) if scored_ious else None,
                    mean_boundary_iou=float(np.mean(scored_b_ious)) if scored_b_ious else None,
                    mean_boundary_f1=float(np.mean(scored_b_f1s)) if scored_b_f1s else None,
                    dice=fraction(2*self.tp,2*self.tp+self.fp+self.fn), foreground_precision=fraction(self.tp,self.tp+self.fp),
                    foreground_recall=fraction(self.tp,self.tp+self.fn), semantic_miou_foreground=float((tp[fg]/union[fg]).mean()) if fg.any() else None,
                    semantic_classes_with_union=int(fg.sum()), per_semantic={name:dict(iou=fraction(tp[i],union[i]), union_pixels=int(union[i]),
                                                                                     target_pixels=int(actual[i])) for i,name in enumerate(SEMANTICS)})

