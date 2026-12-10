# ReForge-AI V2 — Research Evaluation Report

## A. Executive Experiment Summary
- **Experiment ID:** `reforge_v2_phase4b_audit_20261208T231302Z`
- **Timestamp (UTC):** `2026-12-08T23:13:02.820834+00:00`
- **Git Commit:** `1129a59c88ed36c8d0b89f88096248ccd2efb62d`
- **Split:** `test`
- **Metric Registry Version:** `2.1.0`
- **Checkpoint SHA-256:** `93432a4fee0daf24d5cbfa28b782f69a484e22a78972b7d3db511f0902b6907a`
- **Specimens Evaluated:** `35`

## B. Dataset & Leakage Report
- **Manifest Integrity OK:** `True`
- **Split Counts:** `{'train': 835, 'validation': 103, 'test': 112, 'phase4a-train': 82, 'all': 1050}`
- **Manifest SHA-256:** `{'train': '4da031af8ec05ef98d6d3c7b434a2ea900373a351520ba0977016d1fbecbb318', 'validation': '2938fe4aedbbed8c30d29bc62d4e9b1791908708e094dd15ac687f011de2777f', 'test': '331595362634a43ef2a8709223ab4b1ca1f4d1d37fe461ddf6c8fc1e96532979', 'phase4a-train': 'cc441521dec88cb86b20af8da9a24de430bbac7693d8c8812eb2f7a045707439', 'all': 'e4463f20a9ce215748b59fa56aa8ce3161d47937fffdfecf080c575edf8ca8a1'}`
- **Warnings:** `['Optional manifest not present on disk: phase2b-train.jsonl']`

## C. Model Evaluation Summary
| Metric | n_scored | Coverage | Mean | Median | Std |
| --- | --- | --- | --- | --- | --- |
| accuracy | 35 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| brier_score | 35 | 1.0000 | 0.0332 | 0.0105 | 0.0528 |
| count_exact_accuracy | 0 | 0.0000 | N/A | N/A | N/A |
| dimension_mae_mm | 29 | 0.8286 | 2.5973 | 1.1330 | 3.2935 |
| mean_image_object_iou | 0 | 0.0000 | N/A | N/A | N/A |
| negative_log_likelihood | 35 | 1.0000 | 0.1186 | 0.0843 | 0.1095 |
| normalized_chamfer | 30 | 0.8571 | 0.0159 | 0.0153 | 0.0054 |
| normalized_volumetric_iou | 30 | 0.8571 | 0.8368 | 0.8320 | 0.1260 |
| object_iou | 35 | 1.0000 | 0.8646 | 0.9099 | 0.1108 |
| physical_chamfer_mm | 29 | 0.8286 | 1.1542 | 1.1134 | 0.4276 |
| physical_volumetric_iou | 29 | 0.8286 | 0.7444 | 0.7459 | 0.1274 |
| semantic_miou_foreground | 35 | 1.0000 | 0.0956 | 0.0940 | 0.0466 |
| valid_cad | 35 | 1.0000 | 0.8571 | 1.0000 | 0.3550 |

## D. Comparative Study Matrix
| Protocol | Baseline | Availability | Result Origin | Notes |
| --- | --- | --- | --- | --- |
| group1_multiview_calibrated | ReForge-AI Phase 4B Hybrid (Optimized) | AVAILABLE | ready_to_execute | Ready |
| group1_multiview_calibrated | ReForge-AI Phase 4B Hybrid (Analytical) | AVAILABLE | ready_to_execute | Ready |
| group1_multiview_calibrated | ReForge-AI Phase 4B Hybrid (Neural-Only) | AVAILABLE | ready_to_execute | Ready |
| group1_multiview_calibrated | ReForge-AI Phase 2B-Lite | BLOCKED | not_available | Missing checkpoint: ml/checkpoints/phase2b-lite/best.pt |
| group1_singleview_uncalibrated | ReForge-AI Phase 4B Hybrid (Optimized) | AVAILABLE | ready_to_execute | Ready |
| group1_singleview_uncalibrated | ReForge-AI Phase 4B Hybrid (Analytical) | AVAILABLE | ready_to_execute | Ready |
| group1_singleview_uncalibrated | ReForge-AI Phase 4B Hybrid (Neural-Only) | AVAILABLE | ready_to_execute | Ready |
| group1_singleview_uncalibrated | ReForge-AI Phase 2B-Lite | BLOCKED | not_available | Missing checkpoint: ml/checkpoints/phase2b-lite/best.pt |
| group2_external_normalized_3d | TripoSR | BLOCKED | not_available | Python package 'tsr' is not installed |
| group2_external_normalized_3d | InstantMesh | BLOCKED | not_available | Python package 'instantmesh' is not installed |
| group2_external_normalized_3d | Point-E | BLOCKED | not_available | Python package 'point_e' is not installed |
| group2_external_normalized_3d | DUSt3R | BLOCKED | not_available | Python package 'dust3r' is not installed |
| group3_external_image_to_cad | Img2CAD | BLOCKED | not_available | Python package 'img2cad' is not installed |
| group3_external_image_to_cad | CADCrafter | BLOCKED | not_available | Python package 'cadcrafter' is not installed |
| group3_external_image_to_cad | GenCAD | BLOCKED | not_available | Python package 'gencad' is not installed |
| group3_external_image_to_cad | Image-3D-CAD | BLOCKED | not_available | Python package 'image_3d_cad' is not installed |

## E. Ablation Study Design
- **ablation_view_count (Number of Input Views):** How much does multi-view fusion improve classification, segmentation, and 3D CAD reconstruction over single-view input? Levels: `1_front, 2_orthogonal, 4_views, 8_all`.
- **ablation_solver_mode (Neural vs. Analytical vs. Optimized Solver):** What is the isolated contribution of analytical contour/edge extraction and bounded least-squares optimization over raw neural regression? Levels: `neural, analytical, optimized`.
- **ablation_localization (Foreground Localization / Cropping Strategy):** To what extent does the border-median cropper degrade recognition and object IoU under cluttered or small-object conditions? Levels: `full_frame_only, border_median_crop, gt_oracle_crop_upper_bound`.
- **ablation_calibration (Calibration Mode (Uncalibrated vs. A4 vs. Manual)):** How reliably do A4 homography and manual reference chords recover physical scale compared to uncalibrated nominal CAD? Levels: `uncalibrated, a4, manual`.
- **ablation_cad_strictness (CAD Validation & Reconstruction Strictness):** How do strict geometric completeness checks affect valid STEP rate vs. feature completeness? Levels: `approximate_allowed, strict_reconstruction`.

## F. Failure Analysis
- **Total Specimens:** `35`
- **Specimens with Failures:** `3`
- **Counts by Category:** `{'reconstruction_incompleteness': 3}`
- **Figure:** `figures/failure_distribution.png`

## G. Scientific Discussion, Limitations & Threats to Validity
- Synthetic and real-world evaluations must remain strictly separated; real-world benchmarks currently lack dense segmentation masks and reference STEP files.
- External Group 2 baselines (`TripoSR`, `InstantMesh`, `Point-E`, `DUSt3R`) are marked `BLOCKED` where local packages/weights are absent and are never substituted with literature numbers.
- Structural CAD validity (`valid_cad_rate`) does not imply feature completeness or manufacturing tolerance compliance.
