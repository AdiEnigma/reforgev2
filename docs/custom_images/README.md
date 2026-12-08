# Custom image evaluation

Run from the repository root in PowerShell. Each immediate child of a category folder represents one physical part. Place all views of that part directly inside its folder. JPG, JPEG, PNG and WEBP are supported. Empty examples are skipped. For a single loose image, the evaluator looks for sidecars in the same directory.

```powershell
Set-Location D:\reforge-ai-v2
.\.venv\Scripts\python.exe scripts/evaluate_custom_images.py --input test_images
.\.venv\Scripts\python.exe scripts/evaluate_custom_images.py --input test_images/spur_gear
.\.venv\Scripts\python.exe scripts/evaluate_custom_images.py --input test_images/spur_gear/gear_01
.\.venv\Scripts\python.exe scripts/evaluate_custom_images.py --input test_images/spur_gear/gear_01/front.jpeg --output-dir test_results/single
.\.venv\Scripts\python.exe scripts/evaluate_custom_images.py --input test_images --device cuda --solver analytical --checkpoint ml/checkpoints/phase4b-hybrid/best.pt --compare-checkpoint ml/checkpoints/phase2b-lite/best.pt
.\.venv\Scripts\python.exe scripts/smoke_custom_images.py
.\.venv\Scripts\python.exe -m pytest -q tests
```

The default is CPU, Phase 4B hybrid and the analytical solver. The alternatives are `neural` and `optimized`. Each checkpoint loads once per run. A comparison produces its own per-component outputs and summary under `comparison/`. Use a different output directory to keep separate runs of the same component. Per-component timings include image processing, fusion and reference evaluation as indicated. They exclude checkpoint loading and batch summary writing.

## Calibration and independent references

The six category directories under [templates](templates/) contain editable `calibration.json` and `ground_truth.json` examples. Copy the files you need into the component directory. Replace the example view filename and null calibration value with the measured reference. Omit unknown ground-truth fields or leave them null. Physical lengths use millimetres and counts use integers. Registry names such as `stage_lengths[0]` refer to individual scalars. Shaft stages follow ascending +Z. Use a separately measured reference for each scoring target. Named features used for scale are excluded from dimensional error. The report retains supplied reference notes.

Calibration is optional. The `views` object maps **full filenames including extension** to evidence for that photograph. Omitted views are uncalibrated. For one component, override the sidecar using `--calibration path/to/calibration.json`. A batch override applies the same file to every component. Use local sidecars for part-specific evidence.

```json
{
  "views": {
    "front.jpeg": {"scenario":"manual","feature_id":"outer_diameter","value":50,"units":"mm"},
    "side.jpeg": {"scenario":"a4"}
  }
}
```

The analytical solver can detect an indicated A4 sheet or use supplied `corners_px` in cyclic 210, 297, 210, 297 mm edge order. A named coplanar feature can supply scale through `coplanar_reference` with `feature_id`, two `endpoints_px` and `confirmed_on_reference_plane: true`. Pixel coordinates are [x,y] in the original photograph. A sheet alone may leave object scale unresolved. Relative STEP/STL files use the solver's nominal 100-unit convention. Only calibrated runs produce physical dimension errors, physical volume or physical mesh comparison.

Use the following optional references inside a component folder.

- `ground_truth.json` supplies `dimensions_mm`, `feature_counts`, optional `category` and `notes`. The category folder provides the evaluation label when available. `unknown` is an explicit rejection target. An unlabeled loose image has no classification denominator.
- `masks/front.jpeg.object.png` is a single-channel image with zero background and nonzero foreground. `masks/front.jpeg.semantic.png` stores integer class IDs in the exact [loader vocabulary](../../ml/datasets/loader.py), with 0 for background and 255 for ignored pixels. Supply either or both, at original resolution, for each view. Include the photograph extension in both filenames. Instance IDs need conversion to semantic IDs.
- `reference.step` or `reference.stl` supplies independent geometry. STEP takes precedence. Provide geometry in the generator's canonical frame and origin, with rotary axes along +Z and lengths in mm. STL must contain consistently oriented closed manifold triangles in mm.
- `cameras.json` optionally maps each full filename to its calibrated camera in the reconstructed CAD frame. Supply `size: [width,height]`, `world_to_camera` (4×4, +Z forward, +Y down) and `projection`. Orthographic cameras require `parallel_half_height` in mm. Perspective cameras require the 3×3 pixel `intrinsics`. Square undistorted views with the mesh in front of the camera are supported. Compose any known object pose into the world-to-camera transform. Without registration the CLI still renders a canonical preview. Projected silhouettes are compared with **predicted masks** and reported as self-consistency.

## Reading the results

Open `metrics.json` for scored observations and `predictions.json` for per-view and fused ratios, counts, physical estimates, probabilities, rejection decisions and recipes. Confidence is the class score assigned to the selected category, including for rejected cases. Top-3 lists the highest class scores. The fraction of views agreeing with the fused decision is a diagnostic. It can also be measured on unlabeled inputs.

`reconstruction.json` records unresolved features, recipe assumptions, validity, STEP re-import and STL export. The verified exporter checks expected solid counts (including bearing assemblies), positive volume, topology and category-specific features. Completeness comes from the solver's evidence criteria and export verification. Relative geometry has nominal CAD volume only. The preview depicts the mesh tessellated from the verified STEP.

Object IoU, Dice, precision and recall pool original-image pixels over referenced views of a component. Semantic mIoU averages foreground classes with a nonempty union. Dimensional MAE and RMSE are in mm. MAPE is in percent and excludes zero-valued references. Count exact-match accuracy and MAE use matched counts. JSON null and empty numeric CSV cells mean unavailable. Reference counts, matched counts, eligible percentage-error counts and mask coverage describe each denominator.

The repository geometry evaluator measures volumetric IoU on a padded joint 64³ grid, symmetric mean Chamfer distance from 4,096 area-weighted surface samples per shape, relative volume error and bounding dimension MAE. Normalization divides each mesh by its own maximum bounding span. Both modes retain the supplied orientation and origin. Physical comparison uses native millimetres with no fitted translation, rotation or scale.

`summary.json` includes component records, category groups and an overall group. `summary.csv` contains the group rows. Classification accuracy uses completed, labeled predictions. Failed components also appear in the attempted and labeled totals. Dimension and count summaries pool matched scalar observations. Segmentation and geometry summaries average eligible component scores and include their component denominators.
