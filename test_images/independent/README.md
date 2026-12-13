# Independent real-photo evaluation

**Independent evaluation pending fresh annotated photos.** The evaluator reads `annotations.json`. The empty manifest is valid. `scene.template.json` is a blank form to copy into its `images` list.

1. Collect fresh physical parts. Put each photo once in a category folder. A multi-part scene can go in any one folder. Keep previous training, validation, test and custom examples, including alternate views of those parts, outside this cohort.
2. Fill one scene form per photo. Set `image` relative to this directory and describe the viewpoint, lighting, occlusion and background in `viewing_conditions`. List every visible mechanical component, including out-of-scope parts as `unknown`. Mark `exhaustive` true only after checking the entire scene. For a reviewed empty scene use an empty object list.
3. Give each physical part a stable `component_id` across views, one of the four folder names as its category, and an integer box [left, top, right, bottom) in original image pixels. For an optional reference silhouette, supply a relative grayscale PNG path in `mask`, using nonzero foreground in the original image dimensions.
4. Enter only independently verified visible counts. Supported keys are `tooth_count` (visible complete gear profile), `hole_count` (visible gear web holes or flange bolt holes), and `visible_ball_count` (bearing). Omit uncertain counts. Zero is a verified count. The neural bearing head estimates total rolling elements and cannot supply visible-ball coverage.
5. Optional `ratios` are dimensionless measurements relative to outer diameter, using names such as `bore_diameter`, `hole_diameter`, `pitch_circle_diameter` or `inner_diameter`. Enter measured millimetres in `dimensions_mm`. Providing an outer diameter with a second dimension allows evaluation of their ratio. The frozen RGB pipeline returns relative measurements and its absolute mm MAE is unavailable. Use empty dictionaries for missing measurements.
6. Finish annotations before scoring. For manual failure attribution after inspecting outputs, optionally add `review_failure` and `review_note` to an object in a separate manifest copy and score to a fresh directory. Use “incorrect crop” only when review shows the crop lost or selected the wrong part. A correct annotated-crop classification alone cannot establish that cause.

Run from PowerShell:

```powershell
Set-Location D:\reforge-ai-v2
.venv\Scripts\python.exe -m ml.vision4e.independent --validate-only
.venv\Scripts\python.exe -m ml.vision4e.independent --device cuda --output reports/phase4g/independent
```

Both commands verify the pinned Phase 4F.3 policy and checkpoint. An empty manifest prints pending status and creates no evaluation output. For a populated run, select a fresh output folder. Input annotations are read only for scoring and the separate reference-box classification pass.

The run writes aggregate `evaluation.json` and numbered scene folders with the original image, proposal overlay, masks, accepted crops, reference crops, predictions, confidence, transforms, rejection reasons, feature estimates and per-reference findings. Raw proposals can require substantial disk space for high-resolution photos.

Localization uses the frozen one-to-one box match at IoU ≥ 0.50. Reported accuracy counts object appearances; repeated views share a physical ID. Automatic precision, macro F1 and false positives per image use exhaustive scenes, including reviewed empty scenes. Unmatched regions in partial scenes have a separate count. Confusion rows follow spur gear, flange, bearing, unknown; the final column counts missed references. Four-class macro F1 requires support in all four categories. Missing denominators produce null. Count coverage includes misses and incorrect classifications in the eligible denominator. The optional mask IoU < 0.50 diagnostic flags partial or incorrect segmentation for review; it does not affect inference or localization matching.
