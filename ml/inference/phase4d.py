"""Single-view classification only. No reconstruction or parameter fitting."""
from collections import Counter

import torch

from ml.datasets.phase4d import sample
from ml.inference.predictor import Predictor, classify


def baseline(root, rows):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    metrics = {}
    for name in ("phase2b-lite", "phase4b-hybrid"):
        model = Predictor.from_checkpoint(root.parent / "checkpoints" / name / "inference.pt", device)
        scores = {}
        for domain, view in (("synthetic", 1), ("real", 0)):
            totals, hits = Counter(), Counter()
            for row in rows:
                if row["split"] != "test" or row["domain"] != domain or not row["verified"]:
                    continue
                inputs = sample(root, row, view)["inputs"]
                probs = model.predict_views([inputs["rgb"]], [inputs["calibration"]])[0]["category"]
                pred = classify(probs,model.threshold)
                label = row["category"]
                totals[label] += 1
                hits[label] += int(pred == label)
            if totals:
                scores[domain] = dict(n=totals.total(), correct=hits.total(), accuracy=hits.total()/totals.total(),
                                      recall={k:hits[k]/v for k,v in totals.items()})
        metrics[name] = dict(checkpoint_sha256=model.identifier, threshold=model.threshold, scores=scores)
    return metrics
