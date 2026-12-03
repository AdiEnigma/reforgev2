# Dataset schema, version 1

Paths are relative to `ml/datasets` and use forward slashes. Read `manifests/all.jsonl` or a split manifest, then the referenced component JSON. Each record contains one `component`, its `images`, generation settings, worker timing and a SHA-256 inventory of geometry and raster files.

## Components

The six supported IDs are `spur_gear`, `flange`, `stepped_shaft`, `bracket`, `bearing` and `plate_with_holes`. Unsupported objects use `unknown`. A synthetic recipe expresses dimensions before construction. `verified_parameters` contains STEP-derived measurements. `label_valid` masks individual parameters. Unverified dimensions, disabled feature settings and their placeholder construction values are excluded from regression. The unknown class carries zero regression labels. An ABC feature model describes recognized surfaces; its native recipe is null.

Round-trip checks use CAD tolerance of 0.0003 mm plus a small relative tolerance for directly measured dimensions. Gear diameters use analytic cylindrical faces. Involute base diameter is fitted from flank-normal distances, with a 0.025 mm flank interpolation tolerance and a 0.08 degree pressure-angle tolerance. Module and pitch diameter are derived under the documented unshifted standard tooth construction. Each bearing has two grooved races, its spherical elements and optional separate shields. Measured rolling-element counts belong to assembly ground truth.

## Rasters and cameras

RGB uses WebP. Object masks use 0/255 PNG. Feature PNG values index the component feature table, with zero reserved for background and reference pixels. Hole labels identify the material surface of the hole wall. Empty space visible through a hole receives the label of the visible surface behind it. The object mask is the union of all nonzero feature IDs. The A4 mask covers visible paper. Derive the background mask by complementing the union of object and paper.

Only the closest surface owns a pixel. Each feature observation supplies its indexed visible pixel count and isolated projected footprint. Dividing them gives a visibility fraction, with null for a zero-pixel projection. A feature listed in the component and absent from the view silhouette is occluded or below raster resolution. A feature missing from the component table is absent. Pixel-level semantics are mapped by `ml/datasets/loader.py`; instance numbering is local to a component. Each stable surface keypoint includes its world position, projected pixel and visibility flag.

The camera frame uses +X right, +Y down, +Z forward. World-to-camera homogeneous transforms use column vectors. Pixel centers use integer coordinates. The principal point is ((width-1)/2, (height-1)/2). Parallel projection stores its half-height in mm. Perspective projection stores focal lengths in pixels. The object pose is the identity in its canonical frame. Camera roll changes the object's orientation in the image.

Depth PNGs are unsigned 16-bit camera-space Z in units of **0.1 mm**. Zero denotes invalid background. VTK normalized depth z is converted using nf/(f−z(f−n)) for perspective and n+z(f−n) for parallel projection, where n and f are clipping distances. At exceptional raster boundary pixels the matched CPU triangle intersection supplies depth. Perspective CPU triangles interpolate reciprocal Z.

## Calibration and loading

A4 corners are ordered around the 210 by 297 mm sheet. The stored plane and camera allow full projection during evaluation. A planar homography determines scale on that plane; out-of-plane measurement requires 3D pose or additional evidence. Manual calibration identifies two visible endpoints and supplies their physical chord length. The model input contains only pixel endpoints and their known measurement. In the uncalibrated scenario the loader emits RGB and the scenario flag. For those images, dimensional supervision uses ratios relative to the largest measured bounding dimension. Discrete targets carry their validity masks.

Regenerate diagnostics with `scripts/render_diagnostic.py`. All primary depth images are stored. Higher-resolution images, meshes for individual views and augmented copies are generated only when requested.

