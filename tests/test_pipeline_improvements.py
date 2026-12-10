"""Tests for Stage 4 pipeline improvements: patterned-background localization, outline, and entropy fusion."""
import numpy as np

from ml.datasets.loader import CLASSES
from ml.inference.analytical import outline
from ml.inference.predictor import Predictor
from ml.inference.preprocessing import preprocess_image


def _patterned_scene(h=128, w=128):
    rng = np.random.default_rng(11)
    # High-variance patterned background
    yy, xx = np.mgrid[0:h, 0:w]
    bg = np.stack([
        ((xx // 8 + yy // 8) % 2) * 180 + 30,
        ((xx // 6) % 2) * 140 + 40,
        ((yy // 10) % 2) * 160 + 30,
    ], axis=-1).astype(np.uint8)
    # Uniform metallic dark-gray disk in center
    dist = np.hypot(xx - w / 2, yy - h / 2)
    obj = dist <= 26
    img = bg.copy()
    img[obj] = np.array([45, 50, 58], dtype=np.uint8)
    img[obj] = np.clip(img[obj].astype(int) + rng.integers(-3, 4, size=(obj.sum(), 3)), 0, 255).astype(np.uint8)
    return img, obj


def test_preprocess_isolates_object_on_patterned_background():
    img, _ = _patterned_scene()
    out = preprocess_image(img, {"scenario": "uncalibrated"}, resolution=128, crop_resolution=96)
    x0, y0, x1, y1 = out["bbox"].tolist()
    # Should localize around the center disk, not degenerate to full frame [0, 0, 1, 1]
    assert (x1 - x0) < 0.85 and (y1 - y0) < 0.85
    assert x0 > 0.05 and y0 > 0.05


def test_analytical_outline_recovers_contour_on_patterned_background():
    img, obj = _patterned_scene()
    res = outline(img, obj, paper=None)
    assert res is not None
    boundary, _ = res
    assert len(boundary) >= 20


def test_entropy_weighted_fusion_downweights_ambiguous_view():
    p = Predictor()
    p.solver_mode = "neural"
    p.threshold = 1.0
    p.identifier = "test"
    p.standard_gear_angle = None
    p.strict_reconstruction = False

    ambig = np.full(len(CLASSES), 1.0 / len(CLASSES))
    confident = np.full(len(CLASSES), 0.005)
    confident[CLASSES.index("spur_gear")] = 1.0 - 0.005 * (len(CLASSES) - 1)

    def _view(cat_probs):
        return {
            "category": cat_probs,
            "subtype": np.ones((len(CLASSES), 7)) / 7.0,
            "counts": np.ones((len(CLASSES), 4, 39)) / 39.0,
            "presence": np.ones(23),
            "visibility": np.ones(23),
            "ratios": np.full((len(CLASSES), 40), 0.5),
            "evidence": {"scenario": "uncalibrated"},
        }

    fused = p.fuse([_view(ambig), _view(confident)])
    assert fused["predicted_category"] == "spur_gear"
    assert fused["category_probabilities"]["spur_gear"] > 0.85
