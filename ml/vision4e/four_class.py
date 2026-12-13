"""Four-class decoding for Phase 4F evaluation and custom images."""
import hashlib
import numpy as np
import torch
from ml.datasets.loader import CLASSES, SEMANTICS
from ml.models.multitask import MultiTaskModel
from ml.models.parameter_registry import REGISTRY_VERSION
from ml.scope import TRAIN_CLASSES
from ml.inference.predictor import Predictor


def load(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if (tuple(ck["classes"]) != TRAIN_CLASSES or tuple(ck["expert_classes"]) != CLASSES
            or tuple(ck["semantics"]) != SEMANTICS or ck["registry_version"] != REGISTRY_VERSION):
        raise ValueError("Incompatible Phase 4F vocabulary")
    model = MultiTaskModel(ck["config"])
    model.category = torch.nn.Linear(model.category.in_features, 4)
    model.load_state_dict(ck["model"])
    p = Predictor()
    p.model = model.eval().to(device)
    p.device = device
    p.resolution = ck["config"]["resolution"]
    p.crop_resolution = ck["config"]["crop_resolution"]
    p.solver_mode = "neural"
    with path.open("rb") as f:
        p.identifier = hashlib.file_digest(f,"sha256").hexdigest()
    p.four_class = True
    return p


def probabilities(raw, temperature):
    p = np.asarray(raw, dtype=float)
    if len(p) == len(CLASSES):
        p = np.array([p[0], p[1], p[4], p[[2,3,5,6]].sum()])
    logits = np.log(np.maximum(p, 1e-12)) / temperature
    p = np.exp(logits-logits.max())
    return p/p.sum()


def fused(row, threshold):
    values = dict(row["neural"]["counts"])
    for key, item in row["geometry"]["features"].items():
        if key in ("visible_ball_count","hole_count","tooth_count") and item["value"] is not None and item["confidence"] >= threshold:
            values[key] = item["value"]
    return values
