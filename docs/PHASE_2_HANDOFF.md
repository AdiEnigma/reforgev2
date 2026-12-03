# Phase 2 handoff

Use the frozen Phase 1 release via `ml.datasets.loader.ComponentDataset`. The split manifest indexes components. `ds.view(i, j)` loads one view, and `ds[i]` loads the grouped views of the same part. RGB is uint8 HWC. Binary masks are HW. The global semantic vocabulary and class order are exported as `SEMANTICS` and `CLASSES`.

```python
from ml.datasets.loader import ComponentDataset

ds = ComponentDataset("train")
sample = ds.view(0, 6)
rgb = sample["inputs"]["rgb"]
scale_evidence = sample["inputs"]["calibration"]
category = sample["targets"]["class_index"]
semantic_mask = sample["targets"]["semantic_mask"]
```

Use only `inputs` at inference. Consume masked continuous and discrete targets from `targets`. Prefer normalized dimensional ratios for uncalibrated views. A shielded bearing's internal count, ball diameter and pitch diameter have invalid single-image regression masks. Restrict keypoint loss to visible landmarks. An indexed `hole` feature represents its material wall; the opening may show background. Feature indices and the semantic vocabulary serve different losses.

Splits group geometry families and all views. Use the separate damage manifest only for an explicitly labeled condition-assessment experiment. Collect measured photographic cases in `benchmarks/real_world` before evaluating real-image reconstruction. The available benchmark evaluates authored geometry and rendering consistency. It provides no measured real-camera reconstruction error.

The CAD entry points are `sample(category,index,seed)` and `build(recipe)` in the production CAD package. Preserve the axis, units, pressure-angle and diameter conventions when connecting a predicted recipe. STEP carries the geometry, and the recipe carries construction intent when available.

