"""Classification, selective risk, and rejection metrics for routed predictions."""
import numpy as np
from scipy.stats import rankdata

from ml.datasets.loader import CLASSES


def fraction(a, b):
    return float(a / b) if b else None


def auc(labels, scores):
    labels = np.asarray(labels, bool)
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None
    ranks = rankdata(scores)
    return float((ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def auprc(labels, scores):
    labels = np.asarray(labels, bool)
    positives = int(labels.sum())
    if not positives or positives == len(labels):
        return None
    order = np.argsort(-np.asarray(scores, float), kind="mergesort")
    sorted_labels = labels[order]
    tp = np.cumsum(sorted_labels)
    precision = tp / np.arange(1, len(sorted_labels) + 1)
    return float(precision[sorted_labels].sum() / positives)


class Classification:
    def __init__(self):
        self.rows = []

    def add(self, truth, subtype, result):
        scores = np.asarray([result["category_probabilities"][name] for name in CLASSES], float)
        if not np.isfinite(scores).all() or not np.isclose(scores.sum(), 1, atol=.001):
            raise ValueError("Invalid category probabilities")
        self.rows.append((CLASSES.index(truth), CLASSES.index(result["predicted_category"]),
                          scores, result.get("predicted_subtype") == subtype,
                          bool(result.get("unknown_rejected", result["predicted_category"] == "unknown"))))

    def summary(self):
        k = len(CLASSES)
        counts = np.zeros((k, k), dtype=np.int64)
        for y, p, _, _, _ in self.rows:
            counts[y, p] += 1
        tp = counts.diagonal()
        actual, predicted = counts.sum(axis=1), counts.sum(axis=0)
        prec = np.divide(tp, predicted, out=np.zeros(k), where=predicted > 0)
        recall = np.divide(tp, actual, out=np.zeros(k), where=actual > 0)
        f1 = np.divide(2 * prec * recall, prec + recall, out=np.zeros(k), where=(prec + recall) > 0)
        present = actual > 0
        unk = CLASSES.index("unknown")
        supported = [(y, p, sub) for y, p, _, sub, _ in self.rows if y != unk]
        total = counts.sum()
        weighted_f1 = float((f1 * actual).sum() / total) if total else None
        top2 = sum(y in np.argsort(scores)[-2:] for y, _, scores, _, _ in self.rows)
        brier = float(np.mean([np.sum((scores - np.eye(k)[y]) ** 2) for y, _, scores, _, _ in self.rows])) if self.rows else None
        nll = float(np.mean([-np.log(np.clip(scores[y], 1e-12, 1.0)) for y, _, scores, _, _ in self.rows])) if self.rows else None
        return {
            "n": len(self.rows), "accuracy": fraction(tp.sum(), total),
            "top_2_accuracy": fraction(top2, len(self.rows)),
            "supported_category_accuracy": fraction(tp[:unk].sum(), actual[:unk].sum()),
            "balanced_accuracy": float(recall[present].mean()) if present.any() else None,
            "macro_precision": float(prec[present].mean()) if present.any() else None,
            "macro_recall": float(recall[present].mean()) if present.any() else None,
            "macro_f1": float(f1[present].mean()) if present.any() else None,
            "weighted_f1": weighted_f1,
            "micro_f1": fraction(tp.sum(), total),
            "brier_score": brier,
            "negative_log_likelihood": nll,
            "end_to_end_supported_subtype_accuracy": fraction(sum(y == p and sub for y, p, sub in supported), len(supported)),
            "subtype_targets": len(supported), "class_order": list(CLASSES), "confusion_matrix": counts.tolist(),
            "per_class": {name: {"targets": int(actual[i]), "predictions": int(predicted[i]), "precision": float(prec[i]),
                                 "recall": float(recall[i]), "f1": float(f1[i])} for i, name in enumerate(CLASSES)}
        }

    def rejection(self):
        unk = CLASSES.index("unknown")
        actual = np.array([y == unk for y, _, _, _, _ in self.rows], dtype=bool)
        rejected = np.array([r for _, _, _, _, r in self.rows], dtype=bool)
        score = np.array([1 - max(probs[:unk]) for _, _, probs, _, _ in self.rows])
        tp = int((actual & rejected).sum())
        fp = int((~actual & rejected).sum())
        fn = int((actual & ~rejected).sum())
        confidence = np.array([max(probs) for _, _, probs, _, _ in self.rows])
        correct = np.array([y == probs.argmax() for y, _, probs, _, _ in self.rows])
        ece = 0.
        bins = []
        for lo in np.arange(10) / 10:
            hit = (confidence >= lo) & (confidence < lo + .1 if lo < .9 else confidence <= 1.00001)
            if hit.any():
                acc = float(correct[hit].mean())
                mean = float(confidence[hit].mean())
                ece += float(hit.sum() / len(actual)) * abs(mean - acc)
                bins.append(dict(lower=float(lo), n=int(hit.sum()), accuracy=acc, confidence=mean))
        accepted = ~rejected
        return dict(n=len(actual), unknown_targets=int(actual.sum()), supported_targets=int((~actual).sum()),
                    true_unknown_rejections=tp, supported_rejected=fp, unknown_accepted=fn,
                    precision=fraction(tp, tp + fp), recall=fraction(tp, tp + fn), f1=fraction(2 * tp, 2 * tp + fp + fn),
                    false_acceptance_rate=fraction(fn, int(actual.sum())), false_rejection_rate=fraction(fp, int((~actual).sum())),
                    auroc=auc(actual, score), auprc=auprc(actual, score), auroc_score="1 - maximum supported-class probability",
                    classifier_ece=ece if len(actual) else None, confidence_bins=bins,
                    coverage_at_operating_threshold=fraction(accepted.sum(), len(actual)),
                    accuracy_among_accepted=fraction(sum(y == p and not r for y,p,_,_,r in self.rows), accepted.sum()),
                    rejection_curve=[dict(threshold=float(t), retained=int((score < t).sum()),
                                          coverage=fraction((score < t).sum(),len(actual)),
                                          retained_supported_class_accuracy=fraction(sum((1-max(probs[:unk])<t) and y==int(probs[:unk].argmax()) for y,_,probs,_,_ in self.rows),(score < t).sum()))
                                     for t in (.1,.25,.5,.75,.9)])

