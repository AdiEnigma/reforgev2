# Shared engineering contracts

Version 1 JSON schemas live in `configs/schemas/`. Every length is in millimetres, every angle in degrees and every pixel coordinate uses the top-left origin. IDs refer to a component, then to a stable feature within that component.

| Contract | Meaning |
|---|---|
| ComponentAnnotation | One CAD component with source, verified geometry, optional recipe, nominal parameters, regression masks, features and group split |
| ImageAnnotation | One view, relative artifact paths, pose, camera evidence, visibility and indexed feature observations |
| CalibrationEvidence | A4 corners with known paper dimensions, a manual surface chord with two indicated endpoints, or an uncalibrated view |
| FeatureObservation | Component-local instance index, visible and projected pixel counts, visibility fraction and a projected surface point |
| GeometryRecipe | Generator category, subtype, version and native dimensional parameters |
| ParameterEstimate | Scalar estimate with units, origin, confidence, absolute uncertainty and provenance |
| ReconstructionResult | Component identity, optional inferred recipe, parameter estimates, validation status and warnings |
| ExportRequest / ExportResult | Requested engineering format and resulting artifact or diagnostics |

Parameter origins are `measured`, `model_predicted`, `geometrically_derived`, `user_provided`, `assumed` and `unknown`. Unknown scalar values are null. An uncertainty of null means it has not been quantified. Confidence is in [0,1]. The producer must identify the instrument, input view, model or assumption behind a value.

A successful STEP export contains CAD boundary representation geometry. The original native parametric feature history may be unavailable. Synthetic components keep their ReForge recipe separately. ABC imports keep a surface model and verified measurements. Feature modeling of an imported part does not establish how its author originally constructed it.

Image camera transforms, true poses, hidden dimensions, true camera distances, world-space points, physical depth and construction recipes are privileged supervision. The inference-facing entry point is `ml.datasets.loader.ComponentDataset`, using only its inputs dictionary.

