# Failure Analysis

- **Clean Multi-View (`n=35`):** `3/35` `exterior_only` (`bearing` internals unrecovered), `22/35` `approximate` (assumed gear pressure angle / uncalibrated or partial features), `5/35` `complete`, `5/35` `unknown` correctly rejected.
- **Single Front-View (`n=35`):** `27/35` misclassified (`15/35` collapsed to `plate_with_holes` on edge-on `v00` silhouettes).
- **Patterned Background (`n=35`):** Pre-improvement `object_iou = 0.106`, `valid_cad = 0.567`; Stage 4 GrabCut localization + outline refinement raised `valid_cad` to `0.800` (`p = 0.0156`).
- **Targets Still Failing (`n=35` multi-view):** `classifier_ece` (`0.1073 > 0.05`), `semantic_miou_foreground` (`0.0956 < 0.50`), `dimension_mae_mm` (`3.75 mm > 1.00 mm`), `surface_fscore@0.02` (`0.7695 < 0.85`).
