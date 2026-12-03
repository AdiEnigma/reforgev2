# ReForge Phase 1 dataset card

The release contains 1,050 independently indexed CAD components and 8,400 views. 3 components come from verified ABC geometry and 1,047 were generated from deterministic CAD recipes. The separate condition-assessment subset contains 3 chipped gears and 24 diagnostic views.

| Category | Components | Primary images |
|---|---:|---:|
| bearing | 150 | 1200 |
| bracket | 150 | 1200 |
| flange | 150 | 1200 |
| plate_with_holes | 150 | 1200 |
| spur_gear | 150 | 1200 |
| stepped_shaft | 150 | 1200 |
| unknown | 150 | 1200 |

Each primary view includes RGB, object and indexed feature segmentation, camera-space depth, calibration evidence and projected feature observations. Each component has compressed STEP, surface area, volume, source information and a split. Supported categories contain all three calibration scenarios. The unknown subset contains nuts, cups, knobs, bolts, pulleys, springs and housings.

The component splits contain 835 training, 103 validation and 112 test members. Near-family grouping used scale-normalized dimensions and shape descriptors, circular-pattern invariants and a 0.015 Chebyshev tolerance. The audit found 53 nearby pairs and 0 cross-split pairs under this definition. Use the published split manifests for evaluation.

Detailed subtype counts, calibration frequencies, missing-label counts, per-category split counts, renderer use and rejection reasons are in [dataset statistics](../benchmarks/results/dataset_statistics.json). The [schema guide](DATASET_SCHEMA.md) defines label semantics and precision.

## Real CAD sources

The official ABC documentation attributes model copyright to its creators and refers readers to the Onshape terms. The preprocessing audit inspected one official STEP example and screened 1,360 bounded archive members. Three accepted shapes entered this release. One additional verified plate was held out because it shares a source document and closely resembles another candidate. The example is an ambiguous annular part. Creator names and source documents are in [model attribution](abc_attribution.json). [ABC dataset, Koch et al., CVPR 2019](https://deep-geometry.github.io/abc-dataset/)

## Intended use and limitations

Use this release for grouped multi-view loading, training pipeline development and synthetic evaluation. All images are renders, including those made from real CAD. A4 views trade component pixel coverage for visibility of the full sheet. Clean and perturbed VTK views simplify real surface finishes, wear, backgrounds and lighting. Gear flanks use interpolated involutes with simplified root transitions. Bearing assemblies omit the cage. Unknown examples cover a small set of authored families. No measured real-photograph accuracy is available.
