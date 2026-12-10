# ReForge-AI V2 — Technical Project Handover Report

## 1. Project objective

Convert single or multiple photographs of mechanical components into dimensionally accurate parametric 3D CAD models. Automatically classify components and subtypes, segment objects and mechanical features, estimate dimensions, reconstruct geometry, export STEP/STL and validate results. Without calibration, explicitly identify outputs as relative-scale rather than physically accurate.

## 2. Current project status

- Repository: https://github.com/AdiEnigma/reforgev2
- Local directory: `D:\reforge-ai-v2`
- Phase 4C implemented and tested; Phase 4D is the recommended next stage.
- Functional research prototype, not manufacturing-ready.
- Supported categories: spur gear, bearing, flange, bracket, stepped shaft, plate with holes, and unknown/unsupported components.

## 3. What has been implemented

| Phase | Implementation | Status |
|---|---|---|
| 1 | Synthetic dataset, annotations, loaders and frozen splits | Implemented |
| 2 | Neural classification, segmentation and parameter prediction | Implemented |
| 2B | Lightweight trained model and inference | Implemented |
| 3 | Analytical geometry, calibration, multi-view fusion and CAD generation | Implemented |
| 4B | Hybrid model training and inference | Implemented |
| 4C | Custom-image evaluation CLI, metrics and reconstruction validation | Implemented |
| Synthetic benchmark | 35 specimens, both checkpoints | Completed |
| 4D | Real-world inference and geometry recovery improvements | Pending verification/implementation |

Capabilities include component/subtype classification, unknown rejection, binary and semantic segmentation, feature presence and visibility prediction, relative and calibrated dimension prediction, analytical measurements, multi-view fusion, bounded least-squares optimization, parameter provenance and confidence, category-specific CAD generation, STEP/STL export, STEP re-import and topology validation, completeness reporting and terminal evaluation. At completion of Phase 4C, all 116 regression tests passed.

## 4. Trained models

```text
ml/checkpoints/phase2b-lite/best.pt
ml/checkpoints/phase4b-hybrid/best.pt
```

Phase 4B Hybrid is the primary model.

| Training metric | Value |
|---|---:|
| Configured epochs | 50 |
| Early stopping epoch | 34 |
| Best checkpoint epoch | 24 |
| Final logged training accuracy | 98.3% |
| Final logged validation accuracy | 89.1% |
| Validation object IoU | 91.1% |
| Validation semantic mIoU | 38.6% |
| Validation normalized dimension MAE | 0.0732 |

These are epoch-34 logged metrics, not necessarily the metrics of the best checkpoint at epoch 24. No retraining is required merely to transfer the project if compatible trained weights are transferred.

## 5. System architecture

```text
Input photograph(s)
  -> Image preprocessing
  -> Neural inference (category, subtype, masks, features, ratios)
  -> Calibration and analytical measurements
  -> Multi-view fusion
  -> Geometry solver and optimization
  -> Parametric CAD recipe
  -> Category-specific CAD generator
  -> STEP/STL export
  -> Geometry validation and evaluation metrics
```

Solver modes: `neural`, `analytical`, `optimized`.

## 6. Important files and directories

| Path | Purpose |
|---|---|
| `ml/inference/predictor.py` | Neural inference and fusion |
| `ml/inference/analytical.py` | Analytical measurements |
| `ml/inference/solver.py` | Geometry optimization |
| `ml/inference/calibration.py` | Physical scale estimation |
| `ml/evaluation/custom_metrics.py` | Evaluation metrics |
| `scripts/evaluate_custom_images.py` | Custom-image CLI |
| `scripts/smoke_custom_images.py` | Smoke testing |
| `tests/test_phase4c.py` | Regression tests |
| `ml/checkpoints/` | Trained weights |
| `test_images/` | Real photographs |
| `test_results/` | Real evaluation outputs |
| `synthetic_test/` | Synthetic benchmark inputs |
| `synthetic_test_results/` | Synthetic benchmark outputs |
| `docs/custom_images/` | Documentation and templates |

Verify the latest repository structure before making changes.

## 7. Synthetic benchmark results

35 specimens, five per category.

| Metric | Phase 2B Lite | Phase 4B Hybrid | Assessment of 4B |
|---|---:|---:|---|
| Multi-view classification | 100% | 100% | Excellent |
| Single-view classification | 14.29% | 22.86% | Very poor |
| Object IoU | 88.44% | 86.46% | Good |
| Semantic mIoU | 9.13% | 9.56% | Very poor |
| Normalized CAD IoU | 83.27% | 83.68% | Good |
| Physical CAD IoU | 71.47% | 74.44% | Moderate |
| Dimension MAE | 4.09 mm | 3.75 mm | Poor for precision engineering |
| Dimension MAPE | 28.95% | 27.19% | Poor |
| Matched feature count accuracy | 96.30% | 96.30% | Very good |
| Valid CAD generation | 29/30 | 30/30 | Excellent |
| Complete reconstruction | 3/30 | 5/30 | Poor |
| Unknown rejection | 5/5 | 5/5 | Excellent |

### Category-wise Phase 4B normalized CAD IoU

| Component | IoU |
|---|---:|
| Stepped shaft | 91.84% |
| Flange | 91.38% |
| Bracket | 85.66% |
| Spur gear | 83.91% |
| Plate with holes | 77.34% |
| Bearing | 71.95% |

Reconstruction outcomes: 5 complete, 22 approximate, 3 exterior only, 5 unknown correctly rejected. Valid CAD does not imply accurate or complete geometry. Assessments are qualitative, not manufacturing acceptance grades.

## 8. Real-world evaluation

### Spur gear with four lightening holes

Actual outer diameter 137 mm, root diameter 122 mm, bore 23 mm, thickness 15 mm, 86 teeth, four 30 mm lightening holes.

Predicted category: bracket. Classification, geometry reconstruction and STEP/STL export failed. Dimensional accuracy and CAD IoU unavailable.

### Open ball bearing

| Actual parameter | Measurement |
|---|---:|
| Outer diameter | 34 mm |
| Inner diameter | 16 mm |
| Inner ring OD | 21 mm |
| Outer ring ID | 31 mm |
| Radial gap | 5 mm |
| Width | 10 mm |

| Metric | Original image | Tight crop |
|---|---|---|
| Classification | Unknown | Bearing |
| Bearing confidence | 1.73% | 64.82% |
| Subtype | Not reliably identified | Open |
| Object segmentation | Poor | Improved visually |
| Geometry solver | Failed | Passed |
| CAD solver | Failed | Passed |
| STEP export | Failed | Passed |
| Reconstruction | Insufficient evidence | Exterior only |
| Calibration | Unavailable | Unavailable |
| Processing time | 3.303 s | 3.162 s |

Moderate cropping also failed. Tight cropping improved recognition, including feature presence predictions for rings and balls. However, the CAD output was a hollow cylinder, not a complete bearing assembly.

### Scale-assisted bearing dimensional results

| Dimension | Actual | Rescaled prediction | Error |
|---|---:|---:|---:|
| Outer diameter | 34 mm | 34 mm | Calibration anchor |
| Inner diameter | 16 mm | 17.32 mm | 8.25% |
| Width | 10 mm | 8.30 mm | 17.03% |

MAE approximately 1.51 mm; MAPE approximately 12.64%. These are post-hoc scale-assisted diagnostic measurements across two dimensions, not independent physical accuracy results.

## 9. What is currently wrong?

1. **Single-view classification:** 22.86% versus 100% multi-view. Possible causes include preprocessing mismatch, view selection, fusion dependence and insufficient single-view supervision. Root cause not established.
2. **Localization/background interference:** The model segments paper, tables and shadows as foreground. Cropping helped the bearing, but synthetic object-size tests were not consistently improved by larger objects.
3. **Synthetic-to-real domain gap:** Rust, reflections, lighting, perspective and background variations may contribute to failures. Further controlled tests required.
4. **Semantic segmentation:** Benchmark mIoU only 9.56%, versus 38.6% logged validation mIoU. Audit label mappings, decoding, preprocessing and metric definitions.
5. **Calibration:** A4 reference was not used successfully; cropping removes the reference unless original coordinates are retained. CAD uses nominal scale.
6. **Analytical extraction:** Bearing observations contained empty `ratios` and `counts`; only an outer boundary observation was recovered. CAD relied mainly on neural estimates.
7. **Incomplete reconstruction:** Only 5/30 supported synthetic specimens complete. Feature presence does not establish dimensions, positions or counts. Bearing rings and balls were not reconstructed.
8. **Dimensional error:** MAE 3.75 mm, MAPE 27.19%, physical CAD IoU 74.44%; insufficient for precision manufacturing.

## 10. Recommended solution and development roadmap

### Phase 4D.1 — Audit inference (critical)

Compare training, validation and inference preprocessing; resizing, normalization and aspect ratios; single-view selection; per-view versus fused predictions; rejection logic; semantic label IDs and mask decoding; metric definitions. Run controlled experiments on identical images before retraining.

### Phase 4D.2 — Automatic localization (critical)

Evaluate OpenCV contours, connected components, GrabCut and optional pretrained SAM2. Use category-independent candidate regions and confidence-based selection. Preserve holes, fine features, aspect ratio and reversible original-image coordinates. No fixed crop coordinates or specimen-specific rules. Evaluate localization independently.

### Phase 4D.3 — Independent calibration (critical)

```text
Original photograph
  |-- Calibration branch: A4/reference detection -> perspective correction -> scale
  |-- Recognition branch: localization -> cropping -> neural inference
  -> Combined geometry estimation
```

Use A4 dimensions (210 x 297 mm), homography, manual references, reversible coordinate transforms, uncertainty and reference-plane/component-height corrections. Do not transfer pixel-to-mm scale between unrelated views without geometric justification.

### Phase 4D.4 — High-resolution analytical feature extraction (critical)

| Category | Required feature recovery |
|---|---|
| Spur gear | Teeth, profile, bore, root diameter, keyway, thickness |
| Bearing | Concentric rings, bore, balls, race dimensions, width |
| Flange | Bolt holes, PCD, bore, thickness |
| Bracket | Profile, holes, angles, thickness |
| Stepped shaft | Step count, diameters, axial lengths |
| Plate with holes | Profile, hole count, diameters, spacing |

Use original-resolution Canny edges, Hough transforms, ellipse fitting, contour hierarchy, radial intensity/Fourier periodicity, robust fitting and least-squares optimization. Apply category-specific constraints after classification.

### Phase 4D.5 — Geometry and CAD improvements (high)

Audit neural and analytical parameter mapping to recipes and generators. Recover detailed features, support multi-solid assemblies where justified, enforce geometric constraints, report uncertainty and completeness. Generate separate bearing rings and rolling elements only when sufficient evidence exists. Do not invent unsupported features.

### Phase 4E — Targeted retraining (conditional)

Only after inference and evaluation audits, consider fine-tuning existing weights with real photographs, randomized backgrounds, textures, reflections, scale, translation, perspective, lighting, rotation, occlusion, explicit single-view supervision and improved class-balanced semantic losses. Maintain independent validation and test sets.

### Phase 4F — Final evaluation

Repeat identical synthetic benchmark and expand real-world testing. Compare classification, object/semantic IoU, physical/normalized CAD IoU, MAE, MAPE, counts, completeness, STEP validity and runtime. Report measured improvements only.

## 11. Execution order

| Order | Task | Retraining? |
|---:|---|---|
| 1 | Audit single-view inference | No |
| 2 | Audit semantic segmentation discrepancy | No |
| 3 | Automatic localization | No |
| 4 | Original-image calibration | No |
| 5 | Analytical feature extraction | No |
| 6 | Geometry/CAD improvements | No |
| 7 | Repeat benchmarks | No |
| 8 | Targeted fine-tuning if necessary | Yes |
| 9 | Final validation | No |

## 12. Running the system

Recreate the Python environment using repository dependency specifications. Run from the repository root in PowerShell.

```powershell
# All custom images
.\.venv\Scripts\python.exe scripts\evaluate_custom_images.py --input test_images
# Bearing
.\.venv\Scripts\python.exe scripts\evaluate_custom_images.py --input test_images\bearing\bearing_01
# Gear
.\.venv\Scripts\python.exe scripts\evaluate_custom_images.py --input test_images\spur_gear\gear_01
# Checkpoint comparison
.\.venv\Scripts\python.exe scripts\evaluate_custom_images.py --input test_images --device cuda --solver analytical --checkpoint ml/checkpoints/phase4b-hybrid/best.pt --compare-checkpoint ml/checkpoints/phase2b-lite/best.pt
# Smoke and regression tests
.\.venv\Scripts\python.exe scripts\smoke_custom_images.py
.\.venv\Scripts\python.exe -m pytest -q tests
# Basic synthetic evaluation
.\.venv\Scripts\python.exe scripts\evaluate_custom_images.py --input synthetic_test --output-dir synthetic_test_results\rerun
```

Consult the synthetic benchmark implementation for exact commands to reproduce all scenarios.

## 13. Evaluation outputs and metrics

```text
predictions.json
metrics.json
dimensions.csv
reconstruction.json
*.annotated.png
*.object_mask.png
*.semantic_mask.png
model.step
model.stl
preview.png
```

CAD files are generated only when reconstruction succeeds.

| Metric | Meaning | Desired direction |
|---|---|---|
| Classification accuracy | Correctly identified components | Higher |
| Object IoU | Foreground mask overlap | Higher |
| Semantic mIoU | Mean individual feature mask overlap | Higher |
| CAD IoU | Volumetric overlap with reference geometry | Higher |
| MAE | Average absolute dimensional error | Lower |
| MAPE | Average percentage dimensional error | Lower |
| Chamfer distance | Reconstructed/reference surface distance | Lower |
| Feature count accuracy | Correct feature counts | Higher |
| Completeness | Recovery of required features | Higher |
| CAD validity | Topologically valid exported geometry | Higher |

Unavailable metrics must be N/A, not zero.

## 14. Transferring the project

Transfer the latest Git repository and branch, both checkpoints, dependency specifications, dataset manifests and frozen splits, dataset or reproducible generators, synthetic inputs/results, real photos and ground truth, evaluation scripts, documentation and regression results.

Do not transfer the Windows `.venv` as the primary installation method; recreate it. Check `.gitignore` because a Git clone may omit weights and datasets. Transfer large files separately via shared storage, external drive, Git LFS or release assets. Verify checkpoint hashes. Retraining is unnecessary if compatible trained weights load successfully.

## 15. Strict development constraints

- No specimen-specific hardcoding or classification from folder names/filenames.
- No ground-truth leakage, fabricated metrics or arbitrary lowering of rejection thresholds.
- No assumed dimensions presented as measurements or unsupported features presented as accurate.
- No changes to frozen benchmark splits.
- No unnecessary retraining before diagnosis.
- No frontend development until core reconstruction is reliable.
- Preserve regression tests and add tests for new functionality.

## 16. Final assessment

Training and CAD export are functional. Multi-view synthetic recognition is excellent, object segmentation good on clean synthetic images, general shape recovery good to moderate. Single-view recognition, semantic segmentation, physical dimensional accuracy and real-world generalization are poor. Detailed reconstruction is incomplete. The system is not manufacturing-ready.

**Start with Phase 4D.1. Do not restart the project or immediately retrain. Preserve checkpoints, reproduce benchmarks, diagnose inference failures, then improve localization, calibration, feature extraction and CAD generation.**

## 17. Handover limitations

Based on previously reported implementation details, terminal outputs and benchmark results. Latest local repository state, dependency versions, Git branch, checkpoint availability and subsequent Phase 4D changes must be verified. Only two physical specimens were tested; general real-world accuracy is not established.
