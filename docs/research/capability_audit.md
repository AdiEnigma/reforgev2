# ReForge-AI V2 — Complete Technical Capability Audit

**Audit Date:** 2026-12-09  
**Repository Commit:** `1129a59` (`main`) + Phases 1–7 evaluation framework  
**Scope:** Photograph(s) -> preprocessing -> neural inference -> calibration & analytical geometry -> multi-view fusion -> optimization -> CAD recipe -> B-Rep STEP/STL export -> evaluation & dashboard.

---

## 1. End-to-End Execution Path & Subsystem Audit

| # | Stage | Source Files & Symbols | Inputs -> Outputs | Current Algorithm & Dependencies | Hardcoded Values / Assumptions | Failure Conditions | Tests & Measured Performance |
|---|---|---|---|---|---|---|---|
| 1 | **Dataset & Splits** | `ml/datasets/loader.py` (`ComponentDataset`), `ml/datasets/splits/*.jsonl` | Manifest JSONL -> `inputs` (`rgb`, `calibration`), `targets` | Component-grouped JSONL manifests (`train`: 835, `validation`: 103, `test`: 112, `phase4a`: 82, `damage`: 3). | `ml/datasets/processed/` & `phase2b-train.jsonl` are gitignored; `synthetic_test/` has 35 test specimens. | `FileNotFoundError` when `processed/` is absent. | `test_phase1_integrity.py` (5 passed); `test_phase_one.py` blocked on missing `processed/`. |
| 2 | **Preprocessing & Crop** | `ml/inference/preprocessing.py` (`preprocess_image`) | `rgb`, `evidence` -> `full` (384), `crop` (256), `evidence` (12-d), `bbox` | Border-median color distance (`rgb[:,:2]` & `rgb[:,-2:]`, `norm > 26`), largest connected component x `1.25` square pad. | Thresholds `26` (non-A4), `32` (A4), `1.25` pad; assumes uniform left/right image borders. | Patterned/cluttered backgrounds break border median (`object_iou` drops to `0.106`). | `ablation_localization`: clean `1.0` acc vs patterned bg `0.486` acc. |
| 3 | **Neural Backbone & Heads** | `ml/models/multitask.py` (`MultiTaskModel`), `parameter_registry.py` | `(full, crop, evidence)` -> logits & dense maps | `efficientnet_b0` on `crop` (1280-d) + 3-stage pyramid on `full` (`1+23` maps @ stride 2, 64-d) -> 256-d neck -> `category`, 7 routed `experts`, `observation`. | `tooth_count` capped `(20, 38)`, `hole_count` `(1, 12)`, `stage_count` `(2, 8)`, `rolling_element_count` `(7, 12)`. | Real gears with >38 teeth (e.g. `gear_01` has 86 teeth) cannot be represented by neural head. | `test_phase2_inference.py` passed; 4B multi-view acc `1.000`, single-view `0.229`. |
| 4 | **Calibration** | `ml/inference/calibration.py` (`homography`, `normalize_evidence`, `scale_evidence`, `paper_pose`) | `calibration` JSON -> `scale_mm`, homography | 4-corner A4 (`210x297 mm`) perspective transform / `SOLVEPNP_IPPE`, or manual chord/dimension ratio division. | A4 corners must be convex, uncropped, and coplanar (or elevated pose provided). | Cropping before inference discards A4; uncalibrated falls back to `100 mm` nominal scale. | `test_phase3.py` passed; 29/30 synthetic parts calibrated in multi-view. |
| 5 | **Analytical Extraction** | `ml/inference/analytical.py` (`outline`, `ellipse`, `radial`, `teeth`, `keyed_bore`, `extract`, `bracket_side`) | `rgb`, `object_mask`, `cat`, `sub` -> `ratios`, `counts` | Multi-threshold (`28,16,8,42`) connected components matching neural `mask`, ellipse fitting, radial FFT (`12..100` teeth), circle+notch keyway fit. | Assumes clean foreground separation (`best IoU > 0.45`) and non-border-touching object (`x*y==0` rejected). | Real photos / cluttered backgrounds fail `outline()` (`best <= 0.45`) or touch image edges. | `test_phase3.py` passed; empty observations on real `bearing_01`. |
| 6 | **Multi-View Fusion & Solver** | `ml/inference/predictor.py` (`fuse`), `ml/inference/solver.py` (`refine`, `optimize`, `check_refinement`) | Views -> fused `ratios`, `counts`, `physical_parameters`, `recipe` | Mean category probs, `1 - max(probs[:-1]) >= threshold` rejection, weighted median ratios, `scipy.optimize.least_squares` (`soft_l1`, max 45 evals). | `threshold=1.0`; flange/plate tie-breaker at `0.22`; scale conflict threshold `1.25x`. | Single edge-on view (`v00`) misclassifies `spur_gear` (5/5), `bracket` (3/5), `flange` (3/5) as `plate_with_holes`. | `ablation_solver_mode` (`phase3/test.zip`): `analytical`/`optimized` outperform `neural`. |
| 7 | **CAD Recipe & Export** | `ml/inference/recipe_adapter.py`, `cad_export.py` (`export_verified`, `export_prediction`), `python-engine/cad/generators/components.py` | `recipe` -> CadQuery B-Rep -> STEP/STL | Category-specific CadQuery solids, STEP export -> re-import -> `isValid()`, `Volume() > 0`, solid count, interior void probes, `rel_tol=1e-5`. | Assumes `pressure_angle=20 deg` and nominal keyway (`20%`/`10%` bore) unless `strict=True`; nominal `100 mm` when uncalibrated. | Only 5/30 synthetic specimens reach `complete` status; bearings fall back to `exterior_only`. | `valid_cad_rate = 1.000` (approx) vs `0.833` (strict, `p=0.0625`). |
| 8 | **Evaluation & Dashboard** | `ml/evaluation/*`, `ml/reporting/*`, `scripts/build_dashboard.py` | Specimen records -> metrics, stats, HTML/PDF/CSV/JSON | Unified registry (`2.1.0`), `targets.json`, `enrich_metrics.py`, Wilcoxon/McNemar/Holm stats, interactive dashboard. | `pck` blocked (`keypoints` not saved in `predictions.json`); `phase2b-lite` checkpoint absent on disk (historical CSV present). | External Group 2 baselines (`TripoSR`, `InstantMesh`, `Point-E`, `DUSt3R`) `BLOCKED` (packages not installed). | 52/52 tests pass across Phases 1–6 + ablations. |

---

## 2. Critical Value Traceability (Example: `bore_diameter`)

1. **Prediction:** `MultiTaskModel.forward` predicts normalized `bore_diameter` ratio in `ratios[:, idx]` -> `Predictor.fuse` takes weighted median across views where `presence["bore"] >= 0.5` and `visibility["bore"] >= 0.5`.
2. **Analytical & Solver:** `analytical.extract` fits inner hole ellipse (`bore_diameter` ratio to `outer_diameter`), `solver.optimize` refines `bore_diameter` jointly with clearance penalty (`bore_diameter < outer_diameter`), and `solver.refine` maps to `physical_parameters["bore_diameter"] = ratio * scale_mm`.
3. **CAD Generation:** `recipe_from_parameters` validates `0 < bore_diameter < root_diameter` (gear) or `< outer_diameter` (flange) and passes it to `python-engine/cad/generators/components.py`, which cuts the cylindrical bore in the final B-Rep solid.
4. **Validation:** `cad_export.export_verified` probes `(0, 0, height/2)` after STEP re-import to verify the bore is actually open (no material inside).

**Where Information Is Lost or Overwritten:**
- `object` and `semantic` segmentation heads **ignore** `t["crop"]` completely (`MultiTaskModel.forward` uses `t["full"]` only).
- On `bearing`, if `rolling_element_count` or ring dimensions fail validation, `solver.py` overwrites `recipe` with `"exterior_only"` (hollow cylinder), discarding internal ring/ball predictions.
- `spur_gear` without user-confirmed `pressure_angle` assumes `20 deg` (marking `approximate`).
- Uncalibrated inputs assume `scale = 100 mm` nominal bounding dimension.

---

## 3. Ranked Technical Bottlenecks & Failure Modes

| Rank | Bottleneck / Failure Mode | Measured Evidence | Expected Impact of Fix | Difficulty |
|---:|---|---|---:|---|
| 1 | **Patterned/Cluttered Background Collapse** | `object_iou` drops `0.865 -> 0.106`; accuracy drops `1.000 -> 0.486` (`0.314` without crop). | **Very High** | Medium |
| 2 | **Semantic Feature Segmentation Collapse** | `semantic_miou_foreground = 0.0956` on test (target `>= 0.50`, val `0.386`). | **High** | Medium-High |
| 3 | **Single-View Classification Collapse** | `0.2286` (`8/35`) on `v00` edge-on view (`15/35` misclassified as `plate_with_holes`). | **High** | Medium |
| 4 | **Dimensional Error & Incomplete CAD** | `dimension_mae_mm = 3.75 mm` (target `<= 1.00 mm`); only `5/30` `complete` CAD. | **High** | Medium-High |
| 5 | **Classification Calibration (`ECE`)** | `classifier_ece = 0.1073` (target `<= 0.05`); overconfident errors. | **Medium** | Low-Medium |
| 6 | **Real-World Benchmark Size (`n=2`)** | `test_images/` has 2 uncalibrated photos (`0/2` uncropped); `benchmarks/real_world/` has 0 cases. | **High (Research)** | Manual/Data |
