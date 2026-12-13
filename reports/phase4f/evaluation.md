# Phase 4F.3 evaluation

Epoch 20 of 28 completed epochs. Regression benchmark on previously evaluated frozen splits. Settings and checkpoint SHA-256 digests were saved before test scoring. Policy digest: `e4ee9682a338e10a2a890ca081d07842e994602b82564cb159153f7cd8b2a7ff`.

75 annotated real objects in 74 scenes and one historical view per synthetic component (112 total). Automatic inference used only RGB, SAM2 Small and ordinary crops. Box-assisted classification uses the annotated rectangle and bypasses localization. All models share four-class scoring; unsupported legacy probability mass maps to unknown.

| Domain | Model | Input | Correct / references | Macro F1 | Missed | Unmatched |
|---|---|---|---:|---:|---:|---:|
| real | phase2b-lite | annotated_crop | 44/75 (58.7%) | 0.472 | 0 | 0 |
| real | phase2b-lite | automatic | 23/75 (30.7%) | 0.142 | 27 | 158 |
| real | phase4b-hybrid | annotated_crop | 44/75 (58.7%) | 0.470 | 0 | 0 |
| real | phase4b-hybrid | automatic | 22/75 (29.3%) | 0.137 | 27 | 155 |
| real | phase4f | annotated_crop | 71/75 (94.7%) | 0.941 | 0 | 0 |
| real | phase4f | automatic | 49/75 (65.3%) | 0.348 | 25 | 202 |
| synthetic | phase2b-lite | annotated_crop | 109/112 (97.3%) | 0.969 | 0 | 0 |
| synthetic | phase2b-lite | automatic | 112/112 (100.0%) | 0.898 | 0 | 72 |
| synthetic | phase4b-hybrid | annotated_crop | 109/112 (97.3%) | 0.969 | 0 | 0 |
| synthetic | phase4b-hybrid | automatic | 112/112 (100.0%) | 0.879 | 0 | 72 |
| synthetic | phase4f | annotated_crop | 112/112 (100.0%) | 1.000 | 0 | 0 |
| synthetic | phase4f | automatic | 112/112 (100.0%) | 0.885 | 0 | 72 |

Phase 4F correctly classified 49/50 matched real objects. Mean real box IoU was 0.597 across 75 references and 0.895 among matches. Unmatched regions can include unlabeled parts. Precision includes all returned predictions. Synthetic mask IoU was 0.947 across 112 references, counting misses as zero. Real pixel masks, dimensions and engineering counts lack independent ground truth.

## Validation calibration

Phase 4F temperature 0.5, rank cutoff 0.52. All 49 matched validation references remained after filtering. Confidence below is conditional on matching; all 49 predictions were correct. The fit has little evidence about classification errors.

| Fit | Confidence bin | Objects | Mean confidence | Accuracy |
|---|---|---:|---:|---:|
| before | 0.0–0.5 | 1 | 0.478 | 100.0% |
| before | 0.7–0.9 | 4 | 0.823 | 100.0% |
| before | 0.9–1.0 | 44 | 0.995 | 100.0% |
| after | 0.5–0.7 | 1 | 0.612 | 100.0% |
| after | 0.9–1.0 | 48 | 0.996 | 100.0% |

## Engineering counts

The epoch-20 validation score was 88/191 (46.07%) using all eight synthetic validation views, availability masks and the annotated engineering expert. Replaying the same targets yielded:

- bearing/rolling_element_count: 17/40 correct.
- flange/hole_count: 37/39 correct.
- spur_gear/tooth_count: 20/98 correct.
- spur_gear/hole_count: 14/14 correct.

The automatic test uses observable targets on view 1 and predicted classes. Each cell is correct / returned / eligible. Visible bearing balls and total rolling elements measure different quantities.

| Target | Neural | OpenCV | Fusion |
|---|---:|---:|---:|
| bearing/visible_ball_count | 0/0/7 | 0/0/7 | 0/0/7 |
| flange/hole_count | 16/16/16 | 13/13/16 | 16/16/16 |
| spur_gear/tooth_count | 3/15/15 | 15/15/15 | 15/15/15 |

Dimensionless analytical ratio MAE is conditional on a returned estimate and correct category. Returned / reference available:

- inner_diameter: 0.1383 (14/14).
- bore_diameter: 0.0074 (30/31).
- hole_diameter: 0.0075 (17/20).
- pitch_circle_diameter: 0.0055 (13/16).

Confusion matrices, per-class precision/recall, unmatched predictions by class, validation sweeps and model-specific feature coverage are in benchmark.json. comparison.csv contains the twelve protocol summaries.

## Custom inference

- test_images\spur_gear\gear_01\front.jpeg: unknown, 3 regions. unknown (0.990), unknown (0.647), unknown (0.565).
- test_images\bearing\bearing_01\front.jpeg: bearing, 1 regions. bearing (1.000).

Outputs include per-region masks, normalized class confidence, neural and analytical measurements, fused counts and annotated images. Custom examples demonstrate behavior without establishing deployment accuracy.

From PowerShell:

```powershell
Set-Location D:\reforge-ai-v2
.venv\Scripts\python.exe -u scripts/evaluate_custom_images.py --phase4e --model phase4f --device cuda --input test_images/spur_gear/gear_01/front.jpeg test_images/bearing/bearing_01/front.jpeg --output-dir reports/phase4f/custom
```

## Real automatic recognition by class

| Class | References | Precision | Recall |
|---|---:|---:|---:|
| spur_gear | 7 | 25.0% | 57.1% |
| flange | 18 | 42.5% | 94.4% |
| bearing | 22 | 15.5% | 59.1% |
| unknown | 28 | 13.4% | 53.6% |

13 focused integration and Phase 4E regression tests passed. The frozen test cohorts were scored once with the saved policy.
