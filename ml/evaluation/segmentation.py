"""Accumulate dense supervision in original-image coordinates."""
import numpy as np
from ml.datasets.loader import SEMANTICS
from ml.evaluation.classification import fraction


class Segmentation:
    def __init__(self):
        self.semantic = np.zeros((len(SEMANTICS), len(SEMANTICS)), np.int64)
        self.tp = self.fp = self.fn = self.n = 0
        self.image_ious = []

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
        self.image_ious.append(fraction(tp, tp + fp + fn) or 0.)
        self.semantic += np.bincount((labels * len(SEMANTICS) + lm).ravel(), minlength=len(SEMANTICS)**2).reshape(self.semantic.shape)

    def summary(self):
        tp = self.semantic.diagonal()
        actual = self.semantic.sum(axis=1)
        union = actual + self.semantic.sum(axis=0) - tp
        fg = (np.arange(len(SEMANTICS)) > 0) & (union > 0)
        return dict(n_images=self.n, foreground_pixels=self.tp+self.fn, object_iou=fraction(self.tp,self.tp+self.fp+self.fn),
                    mean_image_object_iou=float(np.mean(self.image_ious)) if self.image_ious else None,
                    dice=fraction(2*self.tp,2*self.tp+self.fp+self.fn), foreground_precision=fraction(self.tp,self.tp+self.fp),
                    foreground_recall=fraction(self.tp,self.tp+self.fn), semantic_miou_foreground=float((tp[fg]/union[fg]).mean()) if fg.any() else None,
                    semantic_classes_with_union=int(fg.sum()), per_semantic={name:dict(iou=fraction(tp[i],union[i]), union_pixels=int(union[i]),
                                                                                     target_pixels=int(actual[i])) for i,name in enumerate(SEMANTICS)})

