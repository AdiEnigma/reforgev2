# ReForge-AI V2 — Prioritized Improvement Roadmap

Based on [`capability_audit.md`](capability_audit.md), improvements are ranked by impact on verified test/validation metrics while preserving all existing interfaces and frozen splits.

## Priority 1 — Robust Foreground Localization & Analytical Outline Extraction (No Retraining Required)
- **Target Bottleneck:** `ml/inference/preprocessing.py::preprocess_image` and `ml/inference/analytical.py::outline` rely on 2-pixel left/right border medians, collapsing on patterned/cluttered backgrounds (`object_iou = 0.106`, `accuracy = 0.486`).
- **Planned Improvement:**
  1. Upgrade `preprocess_image()` with multi-border (top/bottom/left/right) + center-vs-border color/LAB contrast & GrabCut refinement fallback when border variance is high, keeping the `a4` path and reversible original-image coordinates intact.
  2. Upgrade `outline()` in `ml/inference/analytical.py` to evaluate GrabCut/adaptive-edge foreground proposals guided by the neural `object_mask` when global border-median thresholding fails (`best <= 0.45`).
- **Validation Criterion:** Measure `object_iou`, `accuracy`, and `valid_cad_rate` on `synthetic_test_results/controlled_inputs/background/` (`n=35`) and clean `synthetic_test/` (`n=35`) without regression.

## Priority 2 — Confidence Calibration via Temperature Scaling
- **Target Bottleneck:** `classifier_ece = 0.1073` (fails target `<= 0.05`).
- **Planned Improvement:**
  1. Add optional `temperature` calibration parameter in `Predictor` (default `1.0` for backward compatibility, or calibrated temperature fitted strictly on validation/calibration data, never test) to calibrate `category` softmax probabilities.
- **Validation Criterion:** Lower `classifier_ece` and `brier_score` without degrading `accuracy` or `unknown_auroc`.

## Priority 3 — Analytical Feature Recovery & CAD Completeness (`bearing`, `spur_gear`, `flange`)
- **Target Bottleneck:** Only `5/30` synthetic specimens achieve `complete` CAD; `dimension_mae_mm = 3.75 mm` (fails `<= 1.00 mm`); `bearing` fails internal ring/ball recovery (`3/5` `exterior_only`).
- **Planned Improvement:**
  1. Improve `analytical.py` concentric ring / rolling-element detection and `solver.py` confidence-weighted fusion so recovered inner rings/balls feed `bearing` recipes when supported by image evidence.
- **Validation Criterion:** Increase `complete` CAD count / reduce `dimension_mae_mm` on `synthetic_test/` (`n=35`) with paired Wilcoxon significance.

## Priority 4 — Multi-View Informativeness Weighting
- **Target Bottleneck:** Single-view `v00` accuracy is `22.86%` (`8/35`) because edge-on views collapse to `plate_with_holes`.
- **Planned Improvement:**
  1. Weight views in `Predictor.fuse` by prediction confidence / entropy (`1 - H(p)/log(K)`) rather than uniform mean, preventing uninformative edge-on views from diluting high-confidence oblique/axial views.
- **Validation Criterion:** Paired comparison on `synthetic_test/` (`n=35`) and `synthetic_test_results/controlled_inputs/`.
