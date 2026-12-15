# ReForge AI: model performance values for the new architecture

Generated from the current workspace on 15 December 2026. Scope: model, image geometry, controlled CAD reconstruction and evaluation. App integration, frontend/backend behavior, manufacturing simulation and sustainability claims are excluded. The attached PDF is source evidence, not an instruction set.

Measured headline results: automatic recognition was 49/75 (65.33%) on retained real references, 18/38 (47.37%) on external references, and 112/112 (100%) on the controlled synthetic view cohort. Gear recovery correctly localized and labeled 5/7 PDF photographic views, including repeated scenes. The separate controlled CAD experiment exported valid STEP for 8/9 cases; none was classified complete. These outcomes measure different protocols and should remain separate in the thesis.

## 1. What was measured

Fresh inference uses the frozen Phase 4F checkpoint and policy with the published gear-recovery profile. Both baseline and gear-recovery were run on all 16 extracted test inputs: seven photographic views and nine old reconstructed renders. The photographic views cover three apparent physical parts and repeat two scenes; they are not seven independent physical specimens. Report photos and retained external cohorts are development/regression evidence, not a fresh independent deployment test.

The complete retained benchmark was rerun on 30 external photos, 74 real regression scenes and 112 synthetic component views. A separate nine-component calibrated multi-view CAD experiment provides independent STEP geometry comparisons. The saved 30-component matched CAD comparison is retained separately. No training, threshold fitting, app integration or dataset release was performed.

Existing uncommitted inference changes were preserved; source and checkpoint hashes are recorded in [run-protocol.json](run-protocol.json). The experimental flange components were not activated.

## 2. Architecture and dataset

![Current measured architecture](figures/architecture.png)

Phase 4F recognizes spur_gear, flange, bearing and unknown. Stepped shafts, brackets and plates map outside its three supported engineering families. The network has 4,894,742 parameters; best.pt occupies 59,266,645 bytes including checkpoint contents, not just inference weights. The encoder is EfficientNet-B0 with a full-frame spatial pyramid and separate expert heads. SAM2.1 Small and analytical image geometry provide localization and feature observations. Depth is disabled in these measurements.

The dataset audit records 3,212 synthetic components and 25,696 rendered views. Real accepted/provisional records are not all independently verified: 250 verified objects versus 3637 provisional training objects. Dataset split counts below are component/object counts, not epoch sampling counts.

| split | category | synthetic_components | real_objects |
| --- | --- | --- | --- |
| train | spur_gear | 490 | 97 |
| train | flange | 419 | 549 |
| train | bearing | 320 | 1188 |
| train | unknown | 1768 | 1901 |
| validation | spur_gear | 15 | 9 |
| validation | flange | 13 | 15 |
| validation | bearing | 17 | 26 |
| validation | unknown | 58 | 27 |
| test | spur_gear | 15 | 7 |
| test | flange | 16 | 18 |
| test | bearing | 14 | 22 |
| test | unknown | 67 | 28 |

Source licenses, attribution and frozen manifests are preserved in evidence/. External photographs retain the original per-image source records; no new source acquisition was performed.

## 3. Fresh automatic recognition and timing

| cohort | images | references | correct | accuracy | matched | localization_recall | conditional_accuracy | mean_seconds | median_seconds | p95_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| external | 30 | 38 | 18 | 0.4737 | 25 | 0.6579 | 0.7200 | 0.5925 | 0.5378 | 0.9535 |
| real | 74 | 75 | 49 | 0.6533 | 50 | 0.6667 | 0.9800 | 0.3305 | 0.3389 | 0.4469 |
| synthetic | 112 | 112 | 112 | 1.0000 | 112 | 1.0000 | 1.0000 | 0.1786 | 0.1769 | 0.2299 |

Accuracy includes missed references. Conditional accuracy includes only localized references at box IoU >= 0.5. Crop-assisted accuracy uses reference boxes and is a separate diagnostic. External scenes include partial annotation: false-positive rates apply only to exhaustively annotated images; flange precision/F1 is not supported across the partial scenes. Retained real annotations may omit distractors, so unmatched regions are reported rather than assumed to be exhaustively known negatives.

| cohort | box_iou_all | box_iou_matched | crop_accuracy | fp_per_exhaustive_image | exhaustive_images |
| --- | --- | --- | --- | --- | --- |
| external | 0.5564 | 0.8458 | 0.5526 | 2.1818 | 11 |
| real | 0.5970 | 0.8954 | 0.9467 | 2.7297 | 74 |
| synthetic | 0.9931 | 0.9931 | 1.0000 | 0.6429 | 112 |

![Recognition denominators](figures/recognition-by-domain.png)

![Warm inference latency](figures/inference-latency.png)

Warm CUDA inference is synchronized and excludes image loading, reference-crop scoring and file export. Results are one sequential run on the GPU named in run-protocol.json, not a controlled speed comparison with the old PDF or a claim of sustained throughput. Peak allocated GPU bytes per report input are in tables/report-input-results.csv.

### Per-category recognition

| cohort | category | references | correct | matched | recall |
| --- | --- | --- | --- | --- | --- |
| external | spur_gear | 13 | 6 | 9 | 0.4615 |
| external | flange | 15 | 2 | 6 | 0.1333 |
| external | bearing | 10 | 10 | 10 | 1.0000 |
| external | unknown | 0 | 0 | 0 | N/A |
| real | spur_gear | 7 | 4 | 4 | 0.5714 |
| real | flange | 18 | 17 | 17 | 0.9444 |
| real | bearing | 22 | 13 | 13 | 0.5909 |
| real | unknown | 28 | 15 | 16 | 0.5357 |
| synthetic | spur_gear | 15 | 15 | 15 | 1.0000 |
| synthetic | flange | 16 | 16 | 16 | 1.0000 |
| synthetic | bearing | 14 | 14 | 14 | 1.0000 |
| synthetic | unknown | 67 | 67 | 67 | 1.0000 |

![Real confusion matrix](figures/confusion-real.png)

![External confusion matrix](figures/confusion-external.png)

![Synthetic confusion matrix](figures/confusion-synthetic.png)

Precision/F1 below use only exhaustively annotated scenes. Thus external support differs from the all-reference table above, and external flange performance cannot be inferred from this subset. Full matrices are in fresh-cohort-results.json. Missing/unsupported values are null, not zero measurements.

| cohort | category | support | assigned | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- | --- |
| external | spur_gear | 4 | 7 | 0.2857 | 0.5000 | 0.3636 |
| external | flange | 0 | 1 | 0.0000 | N/A | 0.0000 |
| external | bearing | 7 | 26 | 0.2692 | 1.0000 | 0.4242 |
| external | unknown | 0 | 5 | 0.0000 | N/A | 0.0000 |
| real | spur_gear | 7 | 16 | 0.2500 | 0.5714 | 0.3478 |
| real | flange | 18 | 40 | 0.4250 | 0.9444 | 0.5862 |
| real | bearing | 22 | 84 | 0.1548 | 0.5909 | 0.2453 |
| real | unknown | 28 | 112 | 0.1339 | 0.5357 | 0.2143 |
| synthetic | spur_gear | 15 | 15 | 1.0000 | 1.0000 | 1.0000 |
| synthetic | flange | 16 | 16 | 1.0000 | 1.0000 | 1.0000 |
| synthetic | bearing | 14 | 18 | 0.7778 | 1.0000 | 0.8750 |
| synthetic | unknown | 67 | 135 | 0.4963 | 1.0000 | 0.6634 |

## 4. Synthetic segmentation

| category | n | mean_iou | mean_f1 | mean_precision | mean_recall | micro_iou | micro_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all | 112 | 0.9467 | 0.9653 | 0.9836 | 0.9540 | 0.9509 | 0.9748 |
| spur_gear | 15 | 0.9857 | 0.9928 | 0.9955 | 0.9901 | 0.9856 | 0.9928 |
| flange | 16 | 0.9851 | 0.9924 | 0.9928 | 0.9923 | 0.9847 | 0.9923 |
| bearing | 14 | 0.8137 | 0.8854 | 0.9983 | 0.8150 | 0.8361 | 0.9107 |
| unknown | 67 | 0.9566 | 0.9694 | 0.9757 | 0.9658 | 0.9537 | 0.9763 |

![Independent silhouette measurements](figures/synthetic-segmentation.png)

Mask targets are the saved synthetic silhouettes. Image-wise F1 is computed directly from pixel TP/FP/FN, then averaged; it is not inferred from averaged IoU. Micro metrics pool pixels across images. Object silhouette overlap is separate from class recognition and feature-semantic quality. Real-photo segmentation accuracy is unavailable without reference masks.

## 5. Engineering counts and ratios

| cohort | target_method | correct | returned | eligible | accuracy_returned | end_to_end |
| --- | --- | --- | --- | --- | --- | --- |
| external | spur_gear/hole_count/neural | 0 | 1 | 2 | 0.0000 | 0.0000 |
| external | spur_gear/hole_count/analytical | 0 | 0 | 2 | N/A | 0.0000 |
| external | spur_gear/hole_count/fused | 0 | 1 | 2 | 0.0000 | 0.0000 |
| external | bearing/visible_ball_count/neural | 0 | 0 | 6 | N/A | 0.0000 |
| external | bearing/visible_ball_count/analytical | 0 | 0 | 6 | N/A | 0.0000 |
| external | bearing/visible_ball_count/fused | 0 | 0 | 6 | N/A | 0.0000 |
| synthetic | bearing/visible_ball_count/neural | 0 | 0 | 7 | N/A | 0.0000 |
| synthetic | bearing/visible_ball_count/analytical | 0 | 0 | 7 | N/A | 0.0000 |
| synthetic | bearing/visible_ball_count/fused | 0 | 0 | 7 | N/A | 0.0000 |
| synthetic | flange/hole_count/neural | 16 | 16 | 16 | 1.0000 | 1.0000 |
| synthetic | flange/hole_count/analytical | 13 | 13 | 16 | 1.0000 | 0.8125 |
| synthetic | flange/hole_count/fused | 16 | 16 | 16 | 1.0000 | 1.0000 |
| synthetic | spur_gear/tooth_count/neural | 3 | 15 | 15 | 0.2000 | 0.2000 |
| synthetic | spur_gear/tooth_count/analytical | 15 | 15 | 15 | 1.0000 | 1.0000 |
| synthetic | spur_gear/tooth_count/fused | 15 | 15 | 15 | 1.0000 | 1.0000 |

A returned estimate is not necessarily correct. End-to-end count accuracy is correct/eligible, including misses and abstentions. Visible ball count and total rolling elements are distinct quantities. No count from an old model terminal was adopted as ground truth.

| cohort | target | mae | returned | eligible |
| --- | --- | --- | --- | --- |
| synthetic | bearing/inner_diameter | 0.1383 | 14 | 14 |
| synthetic | unknown/hole_diameter | N/A | 0 | 39 |
| synthetic | flange/bore_diameter | 0.0081 | 15 | 16 |
| synthetic | flange/hole_diameter | 0.0079 | 13 | 16 |
| synthetic | flange/pitch_circle_diameter | 0.0055 | 13 | 16 |
| synthetic | spur_gear/bore_diameter | 0.0067 | 15 | 15 |
| synthetic | spur_gear/root_diameter | N/A | 0 | 15 |
| synthetic | spur_gear/hole_diameter | 0.0062 | 4 | 4 |

Ratio errors are dimensionless and conditional on a returned estimate and correct category; returned/eligible exposes missing coverage. Real ratio accuracy and hidden dimensions remain unmeasured.

## 6. Photographs extracted from the report

The PDF contains 72 pages and 30 embedded image occurrences. All images, full extracted text, image hashes and page renders are retained in source/. The three-view composite on PDF page 39 was split into individual photographic panels; PDF page 49 repeats the front scene and page 52 repeats the upright scene. Pages 53 and 54 supply the bearing and smaller gear.

| image | reference | automatic | correct | box_IoU | crop_assisted | regions | seconds | counts | confidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| p39-gear-upright | spur_gear | spur_gear | True | 0.5558 | spur_gear | 5 | 0.2879 | {'tooth_count': 37, 'hole_count': 5} | 1.0000 |
| p39-gear-front | spur_gear | spur_gear | True | 0.5919 | spur_gear | 4 | 0.5558 | {'tooth_count': 37, 'hole_count': 4} | 0.9998 |
| p39-gear-side | spur_gear | miss | False | 0.0000 | unknown | 5 | 0.2435 | N/A | N/A |
| p49-gear-front | spur_gear | spur_gear | True | 0.9601 | spur_gear | 2 | 0.6605 | {'tooth_count': 86, 'hole_count': 4} | 1.0000 |
| p52-gear-upright | spur_gear | spur_gear | True | 0.9040 | spur_gear | 5 | 0.2964 | {'tooth_count': 37, 'hole_count': 5} | 1.0000 |
| p53-bearing | bearing | miss | False | 0.0000 | bearing | 1 | 0.1455 | N/A | N/A |
| p54-spur-gear | spur_gear | spur_gear | True | 0.8435 | spur_gear | 2 | 0.4630 | {'tooth_count': 38, 'hole_count': 5} | 1.0000 |

Reference boxes are approximate visual annotations frozen before prediction; their box IoU is diagnostic and is not pixel-mask IoU. The only independently reviewed count labels are the four off-axis web holes in the four front-facing large-gear photographs. No millimetre scale, independent tooth counts, bearing ball total, masks, physical dimensions, reference surface or reference CAD is supplied for these photos. Predicted dimensions/ratios and feature status are retained in tables/report-feature-observations.csv and the raw region JSON files.

The paper resembles A4, but paper identity, corner geometry, part-plane offset and camera calibration are not independently established for all images. Absolute dimensions and their accuracy are therefore not inferred from that resemblance. Old 81.35%, 98.50%, 91.81% and similar scores are historical model-reported estimates, not new ground-truth accuracy measurements.

| profile | target | correct | returned | eligible | end_to_end |
| --- | --- | --- | --- | --- | --- |
| baseline | four off-axis web holes | 0 | 2 | 4 | 0.0000 |
| gear-recovery | four off-axis web holes | 2 | 4 | 4 | 0.5000 |

These four eligible views repeat one physical gear, so this is a view diagnostic, not a four-part population estimate. Class confidence does not quantify engineering-count or dimensional accuracy. The upright views return five holes while the independently reviewed visible web-hole reference is four. The large front image returns four.

### Photo outputs

**p39-gear-upright** - Repeated scene in PDF page 52; approximate manual box.

![p39-gear-upright fresh features](fresh/report-inputs/gear-recovery/p39-gear-upright/features.png)

[Raw predictions](fresh/report-inputs/gear-recovery/p39-gear-upright/predictions.json)

**p39-gear-front** - Repeated scene in PDF page 49; approximate manual box.

![p39-gear-front fresh features](fresh/report-inputs/gear-recovery/p39-gear-front/features.png)

[Raw predictions](fresh/report-inputs/gear-recovery/p39-gear-front/predictions.json)

**p39-gear-side** - Narrow side view; tooth and hole counts not visually independently labelled.

![p39-gear-side fresh features](fresh/report-inputs/gear-recovery/p39-gear-side/features.png)

[Raw predictions](fresh/report-inputs/gear-recovery/p39-gear-side/predictions.json)

**p49-gear-front** - Repeated scene of composite page 39 front view; approximate manual box.

![p49-gear-front fresh features](fresh/report-inputs/gear-recovery/p49-gear-front/features.png)

[Raw predictions](fresh/report-inputs/gear-recovery/p49-gear-front/predictions.json)

**p52-gear-upright** - Repeated scene of composite page 39 upright view; approximate manual box.

![p52-gear-upright fresh features](fresh/report-inputs/gear-recovery/p52-gear-upright/features.png)

[Raw predictions](fresh/report-inputs/gear-recovery/p52-gear-upright/predictions.json)

**p53-bearing** - Visible ball count not independently resolvable at embedded PDF resolution.

![p53-bearing fresh features](fresh/report-inputs/gear-recovery/p53-bearing/features.png)

[Raw predictions](fresh/report-inputs/gear-recovery/p53-bearing/predictions.json)

**p54-spur-gear** - Old terminal tooth count is a prediction, not independent ground truth.

![p54-spur-gear fresh features](fresh/report-inputs/gear-recovery/p54-spur-gear/features.png)

[Raw predictions](fresh/report-inputs/gear-recovery/p54-spur-gear/predictions.json)

### Old rendered benchmark images

| image | reference | automatic | correct | box_IoU | seconds |
| --- | --- | --- | --- | --- | --- |
| p51-render-01 | flange | flange | True | 0.9491 | 0.1753 |
| p51-render-02 | flange | flange | True | 0.9491 | 0.1696 |
| p51-render-03 | flange | flange | True | 0.9280 | 0.1688 |
| p51-render-04 | unknown | unknown | True | 0.8947 | 0.1763 |
| p51-render-05 | unknown | unknown | True | 0.8378 | 0.1523 |
| p51-render-06 | unknown | unknown | True | 0.8676 | 0.1664 |
| p51-render-07 | bearing | bearing | True | 0.9363 | 0.1387 |
| p51-render-08 | bearing | bearing | True | 0.9710 | 0.1380 |
| p51-render-09 | bearing | bearing | True | 0.9710 | 0.1582 |

These nine inputs are screenshots/renders of old reconstructions, not the original source images or reference geometry. Correctly labeling them does not reproduce their old reconstruction metrics. The three shaft renders are scored unknown in the current vocabulary.

## 7. Fresh nine-component controlled reconstruction table

This is a separate model-to-analytical-CAD experiment using all stored views and only loader input RGB/calibration. It does not connect the SAM gear-recovery observations to CAD. Three fixed test IDs per supported family were frozen before inference. Reference CAD and verified measurements are read after predicted STEP export. Millimetres and the canonical +Z frame are preserved; multi-solid bearing outputs are permitted.

| component | valid_STEP | status | count_exact | count_references | neural_mask_F1 | metric_IoU | Chamfer_mm | sampled_Hausdorff_mm | dim_MAE_mm | dimensions_matched | inference_export_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bearing-00009 | True | exterior_only | 0 | 1 | 0.9170 | 0.5459 | 2.2334 | 9.9194 | 1.7337 | 2 | 2.9869 |
| bearing-00016 | True | approximate | 0 | 1 | 0.9361 | 0.6425 | 0.9680 | 3.4083 | 0.7306 | 6 | 0.7913 |
| bearing-00023 | True | exterior_only | 0 | 1 | 0.9689 | 0.5817 | 1.6157 | 8.4115 | 0.1630 | 2 | 0.5258 |
| flange-00023 | True | approximate | 1 | 1 | 0.8102 | 0.8869 | 0.6211 | 1.7682 | 0.3821 | 7 | 0.4808 |
| flange-00030 | True | approximate | 1 | 1 | 0.9451 | 0.9598 | 0.8022 | 2.8493 | 0.3876 | 4 | 0.5681 |
| flange-00054 | True | approximate | 1 | 1 | 0.9561 | 0.9081 | 0.7085 | 2.3545 | 0.3071 | 4 | 0.6112 |
| spur_gear-00009 | True | approximate | 1 | 1 | 0.7824 | 0.9159 | 0.5430 | 1.7086 | 0.4476 | 6 | 1.4484 |
| spur_gear-00016 | True | approximate | 1 | 1 | 0.8943 | 0.5978 | 1.9676 | 4.8536 | 2.1236 | 3 | 1.4616 |
| spur_gear-00023 | False | insufficient_evidence | 1 | 1 | 0.6594 | N/A | N/A | N/A | 1.6109 | 4 | 0.3240 |

Count exactness uses independently verified named count parameters, with missing predictions counted against coverage. It is not a blanket feature-accuracy percentage. Neural mask F1 averages the multiple input views and comes from the legacy-layout CAD diagnostic; it differs from automatic SAM segmentation in section 4. Dimension MAE uses matched independent scalar dimensions and excludes calibration anchors. It must be read with matched/reference coverage from the CSV. Bounding-box dimension MAE in saved records is a different measure.

Per-parameter absolute errors, exclusions and missing estimates are in tables/fresh-cad-dimensions.csv; per-case RMSE and MAPE are in fresh-cad-results.json. Boolean feature presence and angular quantities are excluded from millimetre errors. Inference/export latency excludes reference scoring and preview rendering; the first CAD export can include library initialization overhead.

Eight valid exports from nine attempts gives an 88.89% export success rate. All eight returned STEP shapes passed validity checks (0/8 invalid generated outputs); the ninth attempt abstained because recipe evidence was insufficient. It is an end-to-end missing output rather than an invalid generated shape. No case was complete.

Chamfer_mm is half the sum of two mean nearest-neighbor Euclidean distances using 4,096 area-weighted surface samples per shape. sampled_Hausdorff_mm is the maximum of the sampled bidirectional distances, not exact continuous Hausdorff. A squared-distance sum in mm² is also retained in fresh-cad-results.json, matching the form of the old report equation; it must not be compared numerically to unsquared Chamfer in mm. Volumetric IoU uses 64³ voxel cell centers on the joint bounds with 0.5% padding. No rotation or translation is fitted. Normalized IoU separately divides each shape by its own largest span.

### Predicted and reference CAD previews

**bearing-00009** - exterior_only; STEP valid: True.

![Predicted bearing-00009](fresh/cad-cases/bearing-00009/prediction-preview.png)

![Reference bearing-00009](fresh/cad-cases/bearing-00009/reference-preview.png)

**bearing-00016** - approximate; STEP valid: True.

![Predicted bearing-00016](fresh/cad-cases/bearing-00016/prediction-preview.png)

![Reference bearing-00016](fresh/cad-cases/bearing-00016/reference-preview.png)

**bearing-00023** - exterior_only; STEP valid: True.

![Predicted bearing-00023](fresh/cad-cases/bearing-00023/prediction-preview.png)

![Reference bearing-00023](fresh/cad-cases/bearing-00023/reference-preview.png)

**flange-00023** - approximate; STEP valid: True.

![Predicted flange-00023](fresh/cad-cases/flange-00023/prediction-preview.png)

![Reference flange-00023](fresh/cad-cases/flange-00023/reference-preview.png)

**flange-00030** - approximate; STEP valid: True.

![Predicted flange-00030](fresh/cad-cases/flange-00030/prediction-preview.png)

![Reference flange-00030](fresh/cad-cases/flange-00030/reference-preview.png)

**flange-00054** - approximate; STEP valid: True.

![Predicted flange-00054](fresh/cad-cases/flange-00054/prediction-preview.png)

![Reference flange-00054](fresh/cad-cases/flange-00054/reference-preview.png)

**spur_gear-00009** - approximate; STEP valid: True.

![Predicted spur_gear-00009](fresh/cad-cases/spur_gear-00009/prediction-preview.png)

![Reference spur_gear-00009](fresh/cad-cases/spur_gear-00009/reference-preview.png)

**spur_gear-00016** - approximate; STEP valid: True.

![Predicted spur_gear-00016](fresh/cad-cases/spur_gear-00016/prediction-preview.png)

![Reference spur_gear-00016](fresh/cad-cases/spur_gear-00016/reference-preview.png)

**spur_gear-00023** - insufficient_evidence; STEP valid: False.

## 8. Saved matched 30-component CAD comparison

These are saved measurements, not a fresh rerun. Both models use the same 30 held-out supported components (ten per category), all stored views, analytical solver and no SAM. There are two scale modes, so each model has 60 attempts. A valid STEP does not imply complete or accurate reconstruction.

| model | mode | category | attempted | valid | complete | iou_normalized_all_attempts | metric_n | chamfer_mm | bounding_dimension_mae_mm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| phase4b-hybrid | calibrated_multi | spur_gear | 10 | 10 | 0 | 0.9128 | 10 | 0.7352 | 0.7794 |
| phase4b-hybrid | calibrated_multi | flange | 10 | 10 | 3 | 0.8798 | 10 | 1.0075 | 0.9500 |
| phase4b-hybrid | calibrated_multi | bearing | 10 | 10 | 1 | 0.6336 | 10 | 1.6645 | 1.0078 |
| phase4b-hybrid | uncalibrated_multi | spur_gear | 10 | 10 | 0 | 0.9042 | 0 | N/A | N/A |
| phase4b-hybrid | uncalibrated_multi | flange | 10 | 10 | 0 | 0.8678 | 0 | N/A | N/A |
| phase4b-hybrid | uncalibrated_multi | bearing | 10 | 10 | 0 | 0.6440 | 0 | N/A | N/A |
| phase4f | calibrated_multi | spur_gear | 10 | 9 | 0 | 0.8024 | 9 | 0.7683 | 0.8326 |
| phase4f | calibrated_multi | flange | 10 | 9 | 4 | 0.8383 | 9 | 0.8827 | 0.9309 |
| phase4f | calibrated_multi | bearing | 10 | 9 | 0 | 0.5795 | 9 | 1.4891 | 0.5742 |
| phase4f | uncalibrated_multi | spur_gear | 10 | 10 | 0 | 0.9084 | 0 | N/A | N/A |
| phase4f | uncalibrated_multi | flange | 10 | 10 | 0 | 0.9049 | 0 | N/A | N/A |
| phase4f | uncalibrated_multi | bearing | 10 | 9 | 0 | 0.5984 | 0 | N/A | N/A |

![Matched synthetic CAD comparison](figures/cad-comparison.png)

The all-attempt normalized IoU mean includes failures as zero; returned-only means and raw records are in the CSV files. Real-photo 3D accuracy remains unavailable. Improved classification does not establish improved CAD quality.

## 9. Saved checkpoint comparison and training

| cohort | model | mode | correct | references | accuracy | macro_f1 | missed | unmatched |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| real | phase2b-lite | automatic | 23 | 75 | 0.3067 | 0.1421 | 27 | 158 |
| real | phase2b-lite | annotated_crop | 44 | 75 | 0.5867 | 0.4721 | 0 | 0 |
| real | phase4b-hybrid | automatic | 22 | 75 | 0.2933 | 0.1373 | 27 | 155 |
| real | phase4b-hybrid | annotated_crop | 44 | 75 | 0.5867 | 0.4698 | 0 | 0 |
| real | phase4f | automatic | 49 | 75 | 0.6533 | 0.3484 | 25 | 202 |
| real | phase4f | annotated_crop | 71 | 75 | 0.9467 | 0.9412 | 0 | 0 |
| synthetic | phase2b-lite | automatic | 112 | 112 | 1.0000 | 0.8975 | 0 | 72 |
| synthetic | phase2b-lite | annotated_crop | 109 | 112 | 0.9732 | 0.9690 | 0 | 0 |
| synthetic | phase4b-hybrid | automatic | 112 | 112 | 1.0000 | 0.8788 | 0 | 72 |
| synthetic | phase4b-hybrid | annotated_crop | 109 | 112 | 0.9732 | 0.9690 | 0 | 0 |
| synthetic | phase4f | automatic | 112 | 112 | 1.0000 | 0.8846 | 0 | 72 |
| synthetic | phase4f | annotated_crop | 112 | 112 | 1.0000 | 1.0000 | 0 | 0 |

![Saved checkpoint comparisons](figures/checkpoint-comparison.png)

Training completed 28 epochs and selected epoch 20. Recorded epoch durations total 1788.5 s; this excludes unrecorded setup and interruptions. Selected-epoch validation count accuracy was 0.4607; ratio MAE was 0.0196; object IoU was 0.8678. These use their training-log availability masks and are not interchangeable with automatic test feature scores.

![Training losses](figures/training-loss.png)

![Validation curves](figures/validation-performance.png)

### Fresh new-model robustness

Phase 4F gear-recovery was freshly tested on the existing frozen 35-specimen set under ten single-image conditions (350 evaluations). Original RGB and transformed independent masks were reused without regeneration. Unsupported legacy families map to unknown, giving 20 unknown references and five each for gear, flange and bearing per condition. The nominal single front view is distinct from the centered/scaled perturbation inputs. These conditions change framing as specified in the saved benchmark; they are not independent new parts. Multi-view CAD and legacy probability-fusion scores are separate protocols.

| condition | n | correct | accuracy | localized | mask_iou | mask_f1 | mean_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| single | 35 | 4 | 0.1143 | 4 | 0.1031 | 0.1082 | 0.1890 |
| size80 | 35 | 33 | 0.9429 | 35 | 0.8241 | 0.8535 | 0.1785 |
| size50 | 35 | 29 | 0.8286 | 31 | 0.7970 | 0.8327 | 0.1938 |
| size25 | 35 | 16 | 0.4571 | 16 | 0.4108 | 0.4195 | 0.1618 |
| size10 | 35 | 12 | 0.3429 | 15 | 0.3860 | 0.3997 | 0.1286 |
| offcenter | 35 | 32 | 0.9143 | 34 | 0.8697 | 0.9101 | 0.1890 |
| background | 35 | 28 | 0.8000 | 30 | 0.8326 | 0.8446 | 0.2663 |
| brightness_contrast | 35 | 26 | 0.7429 | 31 | 0.7893 | 0.8284 | 0.1955 |
| shadow_blur | 35 | 27 | 0.7714 | 30 | 0.7575 | 0.7910 | 0.1873 |
| rotation | 35 | 30 | 0.8571 | 32 | 0.8341 | 0.8665 | 0.1868 |

![Fresh new-model robustness](figures/fresh-robustness.png)

Per-category robustness and all 350 raw predictions are in tables/fresh-robustness-per-category.csv and fresh-robustness-results.json. Historical six-family robustness tests for Phase 2B and Phase 4B are preserved as tables/historical-robustness_metrics.csv and tables/historical-category_metrics.csv. Their 12-condition legacy protocol is not a matched comparison to this automatic four-class SAM experiment.

## 10. Replacement guide for the old report

| old | subject | replacement |
| --- | --- | --- |
| 2.1, 2.2, 5.8, 5.11 | Literature survey | Retain with original attribution; not ReForge measurements; no cross-study improvement claim. |
| 2.3 | Metric definitions | Replace evidence status using the metric availability table below. |
| 4.1, 6.1; Figures 4.1-4.3 | Old subsystem and app diagrams | Replace model architecture with figures/architecture; omit app ERD and service sequence. |
| 5.1, 5.2 | Flange/gear SAM hypotheses | Use fresh region observations, confidence and measured box overlap; SAM predicted IoU is not measured accuracy. |
| 5.3 | Reference housing export | Outside current model cohort; use CAD STEP validity and shape metrics, not old housing claims. |
| 5.4, 5.5 | Tests and timing | Use pytest.log and fresh synchronized inference latency; omit old frontend tests. |
| 5.6, 5.7 | Displayed dimensions and qualitative comparison | Use raw feature observations. Real millimetres/3D accuracy unavailable without independent references. |
| 5.9 | Observed prototype results | Replace with domain-specific fresh measurements and separate saved CAD comparison. |
| 5.10, 5.13-5.15 | Photograph percentage scores | Replace with measured recognition/localization/count evidence; geometric/surface/dimensional percentage scores unsupported. |
| 5.12 | Nine-part geometry benchmark | Use fresh-nine-cad-cases.csv. Use supported gear/flange/bearing categories. Stepped shaft is outside four-class model scope. |
| Figures 5.1, 5.9; photo cells 5.13-5.15 | Photographic evidence | Extracted, page-traced and freshly tested; repeated scenes explicitly retained as diagnostics. |
| Figures 5.2-5.8, 5.10-5.13 | Old app/CAD/terminal screenshots | Preserved as extracted evidence, replaced for performance purposes by fresh outputs and generated figures. |

The exact extracted table/figure caption inventory with PDF page numbers is tables/old-report-table-figure-inventory.csv. Literature results are attributed source material, not new experiments. Old app screenshots are extracted for traceability but excluded from model performance conclusions.

## 11. Metric availability and remaining evidence

| metric | synthetic | real | PDF_photos |
| --- | --- | --- | --- |
| Category accuracy, precision, recall, F1 | Measured | Measured on retained cohorts | Approximate-box diagnostic, repeated scenes |
| Object mask IoU, segmentation precision/recall/F1 | Fresh independent saved masks | N/A: no independent pixel masks | N/A: no independent pixel masks |
| Engineering count exact accuracy and coverage | Measured with eligibility | Visible externally annotated counts only | Four off-axis holes on four front-facing views only |
| Dimension ratios MAE | Measured with returned/eligible | N/A: no independent ratios | Predictions only |
| Physical dimension MAE/RMSE/MAPE | Calibrated CAD diagnostic, anchors excluded | N/A: no metrology | N/A: A4-like paper alone is not a verified calibration |
| Volumetric IoU, Chamfer, sampled Hausdorff | Fresh CAD subset and saved 30-case comparison | N/A: no reference CAD/scan | N/A: no reference CAD/scan |
| STEP validity, positive volume, solid count | Fresh exports and saved comparison | No integrated gear-recovery CAD path measured | No integrated gear-recovery CAD path measured |
| Runtime and GPU allocated memory | Fresh single-run descriptive | Fresh single-run descriptive | Fresh single-run descriptive |
| Overall reconstruction percentage / surface accuracy | No defined validated composite score | Unavailable | Old percentages cannot be reproduced as accuracy |

To establish physical reconstruction accuracy on the report photographs, the missing evidence is: independently measured dimensions with uncertainties, registered reference CAD/scan, verified scale/camera evidence, independently traced pixel masks, and independently counted visible/total features with separate semantics. These missing values are recorded as unavailable rather than filled using synthetic results or old self-reported percentages.

## 12. Reproduction and verification

Run from the project root with the existing Python 3.11 environment and saved datasets/weights:

```powershell
.venv\Scripts\python.exe report-values/extract_report.py
.venv\Scripts\python.exe report-values/prepare_inputs.py
.venv\Scripts\python.exe -u report-values/run_measurements.py
.venv\Scripts\python.exe -u report-values/run_cad_cases.py
.venv\Scripts\python.exe -u report-values/run_robustness.py
.venv\Scripts\python.exe report-values/build_report.py
.venv\Scripts\python.exe -m pytest -q tests
```

PDF reading tools are isolated under report-values/_tools and do not change project dependencies or the Python 3.11 lock. The extraction script adds that path only for PDF parsing. Numerical inference uses the original environment. Reproduction overwrites outputs in report-values; retain a copy if comparing multiple hardware runs.

[Measurement log](measurement.log) | [CAD log](cad.log) | [Robustness log](robustness.log) | [Regression log](pytest.log) | [Evidence manifest](evidence-manifest.json) | [Frozen run protocol](run-protocol.json)

Generated PNG and SVG figures are suitable for report insertion. CSV files retain numeric values and explicit denominators; JSON records retain prediction details and provenance.

Regression suite result: `216 passed in 189.10s (0:03:09)`.
