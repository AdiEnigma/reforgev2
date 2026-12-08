# ReForge AI V2

ReForge AI V2 is a command-line pipeline for reconstructing mechanical components from one or more photographs. It recognizes spur gears, bearings, flanges, brackets, stepped shafts and plates with holes, and can reject unknown components. It predicts object and feature masks, dimension ratios and feature counts. When the solver recovers a usable construction recipe, it exports STEP and STL geometry.

## Implemented through Phase 4C

| Stage | Implemented capability | Details |
|---|---|---|
| Phase 1 — Dataset | Six parametric CAD families, unknown objects, STEP round-trip validation, multi-view rendering, masks, calibration evidence and frozen splits. The validated primary release contains 1,050 components and 8,400 views. | [Release report](docs/PHASE_1_REPORT.md) · [Dataset loader guide](docs/PHASE_2_HANDOFF.md) |
| Phases 2 and 2B — Learned prediction | Training, checkpoint resume and offline inference for category, subtype, segmentation, dimension ratios, feature counts, presence and visibility. The Phase 2B-Lite checkpoint serves as the comparison baseline. | [Training guide](docs/TRAINING_GUIDE.md) |
| Phases 3 and 3B — Reconstruction | Multi-view fusion, manual and A4 calibration, image-based geometric measurements, category-specific CAD recipes and verified STEP export. Checks cover topology, positive volume, expected solid count and STEP re-import, including multi-solid bearings. | [Analytical solver](ml/inference/solver.py) · [CAD verification](ml/inference/cad_export.py) |
| Phase 4A — External geometry | Screened official ABC models, recorded source attribution and prepared additional training records with supervision limited to available labels. | [Release record](benchmarks/results/phase4a/release.json) · [Attribution](docs/abc_attribution.json) |
| Phase 4B — Hybrid checkpoint | Fine-tuned from Phase 2B-Lite using the frozen training components and ABC additions. Compared checkpoints on fixed validation views and ran an expanded frozen-test CAD regression. | [Training and evaluation protocol](docs/PHASE_4B.md) |
| Phase 4C — Custom images and evaluation | Single-image, component and batch evaluation with per-view and fused predictions, annotated masks, CAD previews, independent reference scoring and checkpoint comparison. A separate benchmark measures sensitivity to framing, background, lighting, blur and rotation. | [Custom image guide](docs/custom_images/README.md) · [Synthetic benchmark report](synthetic_test_results/report.md) |

## Windows environment

Run from the project root in PowerShell. The Phase 1 setup creates the Python 3.11 environment for dataset preparation. The Phase 2 setup adds training and inference dependencies to that environment.

```powershell
.\scripts\setup_phase1.ps1 -SetupOnly
.\scripts\setup_phase2.ps1
.\.venv\Scripts\python.exe -m pytest -q tests
.\.venv\Scripts\python.exe scripts\prepare_dataset.py --validate-only
```

## Dataset preparation

```powershell
.\.venv\Scripts\python.exe scripts\prepare_dataset.py --tier pilot --resume --workers 3
.\.venv\Scripts\python.exe scripts\prepare_dataset.py --tier sprint --resume --workers 3 --abc
.\.venv\Scripts\python.exe scripts\prepare_dataset.py --tier extended --resume --workers 3 --abc
.\.venv\Scripts\python.exe scripts\prepare_dataset.py --report-only
```

The pilot gate protects larger runs. The three tiers are configured in `configs/tiers.json`. The default output is eight 256-pixel square views. The CLI accepts sample counts, view count, resolution, seed, workers, unknown count, renderer, time limit in seconds and a storage limit in bytes. Generation settings must match the existing release on resume. Time-limited runs can be continued with the same command. The CPU renderer is available on a fresh release via `--renderer cpu`.

For a fresh selective ABC acquisition, add `--abc --abc-members 1360`. This uses the official v00 size and checksum indexes, screens bounded small STEP members and releases the processed archive cache. Source licensing and rejection details remain in `ml/datasets/raw/abc/`. Network access is required for new downloads. The three ABC components in the prepared sprint release are usable offline.

Include `--damage-count 3` on a generation run for a separate chipped-tooth diagnostic subset. High-resolution renders can be regenerated for inspection without creating another dataset.

```powershell
.\.venv\Scripts\python.exe scripts\render_diagnostic.py spur_gear-00000 --view 6 --resolution 768 --output "$env:TEMP\reforge-gear.png"
```

## Evaluate custom component photographs

Place each physical component's views in its own folder under `test_images/<category>/`.

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_custom_images.py --input test_images
```

The CLI defaults to `ml/checkpoints/phase4b-hybrid/best.pt` and the analytical solver. Open `test_results/summary.csv` for the batch comparison or a component's `metrics.json` for its measurements and reconstruction status. Manual or A4 evidence can establish millimetre scale. Uncalibrated exports use a nominal scale and report relative geometry.

On the two supplied real-photo cases, both checkpoints classified the gear as a bracket and rejected the bearing as unknown. Neither case produced a verified reconstruction. The synthetic results below provide a controlled baseline for those observations.

The [custom image guide](docs/custom_images/README.md) covers calibration, independent reference files, checkpoint comparison, metric denominators and the reproducible STEP smoke test.

## Reproduce the synthetic benchmark

Run from the repository root with the prepared dataset, both trained checkpoints and a CUDA-capable GPU. The first command evaluates the checkpoints and resumes completed cases. The second checks prediction independence from reference files and folder labels, then adds the findings to the report.

```powershell
.\.venv\Scripts\python.exe scripts\synthetic_benchmark.py
.\.venv\Scripts\python.exe scripts\synthetic_benchmark_report.py
```

Seed `4719` selected 35 frozen-test specimens, five per category including unknowns. The benchmark evaluated both checkpoints under 12 conditions for 840 primary evaluations. [Specimen IDs, source images and checkpoint hashes](synthetic_test_results/selection.json)

| Measured result | Phase 4B hybrid | Phase 2B lite |
|---|---:|---:|
| Correct classifications, single uncalibrated front view | 8/35 | 5/35 |
| Correct classifications, clean multi-view | 35/35 | 35/35 |
| Verified CAD, clean multi-view, supported specimens | 30/30 | 29/30 |
| Mean object IoU, clean multi-view | 0.865 | 0.884 |
| Mean foreground semantic IoU, clean multi-view | 0.096 | 0.091 |
| Dimension MAE, excluding calibration anchors | 3.75 mm (207 matched) | 4.09 mm (205 matched) |

Both checkpoints missed all five bearings in the original front views and recognized all five with multiple views. Smaller object size did not consistently reduce classification accuracy. At 50% image width, adding a patterned background reduced mean bearing object IoU from 0.746 to 0.126 for Phase 4B and from 0.715 to 0.130 for Phase 2B. [Full report and reconstruction previews](synthetic_test_results/report.md) · [Category metrics and denominators](synthetic_test_results/category_metrics.csv)

