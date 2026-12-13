# Automatic gear recovery and feature-role separation

The supplied photograph is development data. Inference consumes RGB only. Its reference box and visible-feature labels are used exclusively after inference for comparison. The original full-photo and crop-assisted outputs are preserved.

## Root cause and implementation

The original grid-prompted segmentation selected a surrounding support region. A bounded RGB component proposer now looks for closed, unclipped elliptical components supported by repeated off-axis openings or the existing periodic-tooth test inside unknown parent regions. Local SAM refinement is performed at component scale. Duplicate-mask selection prefers an otherwise valid boundary that passes the unchanged analytical tooth test. Known mechanical detections and unknown parent detections are preserved.

The original five-hole output came from the frozen neural expert. Analytical web-hole extraction was unavailable because it required holes in a segmentation mask that filled the openings. The new branch observes enclosed regions consistent with nearby background illumination, splits central openings from off-axis repeated openings, and uses edge barriers around the central opening to separate bore and reflective material. It never subtracts one from a neural count or assumes a number of holes.

The bore uses the existing arc-and-notch fit when supported. The hub is a distinct outer concentric material boundary within clearance from web openings. Hub height remains unmeasured. Existing confirmed quantities and the successful tooth-counting method are preserved.

## Retention decisions

| Change | Retained | Regressions |
|---|---|---|
| gear_localization | True | Passed paired checks |
| gear_features | True | Passed paired checks |

## Photograph before and after

| Quantity | Baseline full photograph | Final automatic photograph |
|---|---|---|
| classification | unknown | spur_gear |
| localization | None | [337, 508, 986, 1158] |
| tooth_count | Unavailable | 86 |
| hole_count | Unavailable | 4 |
| bore | Unavailable | 96.75 pixels |
| keyway | Unavailable | Detected by arc-and-notch fit |
| hub | Unavailable | 180.76 pixels |

For context, the previous manually cropped baseline returned tooth_count=86 and hole_count=5. Its bore and hub assignments were ambiguous and keyway extraction was unavailable. The new result is automatic on the full original photograph. The surrounding support region is retained as a secondary unknown detection to preserve unknown-class behavior, while the complete gear is the selected mechanical component.

Matched gear-box IoU changed from 0.0000 to 0.9788 against a manually reviewed approximate image box. Four web holes and a keyway are visually verified. Tooth count has no independently verified ground truth. The earlier crop-assisted analytical estimate was 86. The frozen neural tooth head supports 20–38 and its raw output must be interpreted separately from the analytical estimate.

Dimensionless geometric ratios are relative to outer diameter. Their physical accuracy on this photograph is unverified and manual confirmation is required. Absolute millimetres, hub height and hidden dimensions remain unavailable.

```json
{
  "bore_diameter": 0.148060123612561,
  "keyway_depth": 0.012175264782261224,
  "keyway_width": 0.057802293587362386,
  "hub_diameter": 0.27662117668845476,
  "web_pitch_circle_diameter": 0.5489626194503029,
  "hole_diameter": 0.21631112517151657
}
```

## Regression comparison

| Stage | Cohort | Correct / references | Matched / references | FP / exhaustive image | Mean seconds |
|---|---|---|---|---|---|
| baseline | external | 18/38 | 25/38 | 2.1818 | 0.4872 |
| baseline | real | 49/75 | 50/75 | 2.7297 | 0.2273 |
| baseline | synthetic | 112/112 | 112/112 | 0.6429 | 0.1398 |
| gear_localization | external | 18/38 | 25/38 | 2.1818 | 0.4586 |
| gear_localization | real | 49/75 | 50/75 | 2.7297 | 0.2349 |
| gear_localization | synthetic | 112/112 | 112/112 | 0.6429 | 0.1457 |
| gear_features | external | 18/38 | 25/38 | 2.1818 | 0.5026 |
| gear_features | real | 49/75 | 50/75 | 2.7297 | 0.2378 |
| gear_features | synthetic | 112/112 | 112/112 | 0.6429 | 0.1437 |

Full per-category confusion, engineering correct/returned/eligible, ratio MAE/coverage, latency distributions and per-image findings are in comparison.json. Both profiles use identical frozen references and the same two audit omissions. Newly considered hub and keyway ratio references come from existing saved synthetic measurements. External ratio ground truth remains unavailable.

## Per-category regression results

| Cohort and category | Baseline correct / references | Final correct / references | Baseline / final localized |
|---|---|---|---|
| external/spur_gear | 6 / 13 | 6 / 13 | 9 / 9 |
| external/flange | 2 / 15 | 2 / 15 | 6 / 6 |
| external/bearing | 10 / 10 | 10 / 10 | 10 / 10 |
| external/unknown | 0 / 0 | 0 / 0 | 0 / 0 |
| real/spur_gear | 4 / 7 | 4 / 7 | 4 / 4 |
| real/flange | 17 / 18 | 17 / 18 | 17 / 17 |
| real/bearing | 13 / 22 | 13 / 22 | 13 / 13 |
| real/unknown | 15 / 28 | 15 / 28 | 16 / 16 |
| synthetic/spur_gear | 15 / 15 | 15 / 15 | 15 / 15 |
| synthetic/flange | 16 / 16 | 16 / 16 | 16 / 16 |
| synthetic/bearing | 14 / 14 | 14 / 14 | 14 / 14 |
| synthetic/unknown | 67 / 67 | 67 / 67 | 67 / 67 |

## Synthetic ratio verification

| Target | Baseline MAE, returned / eligible | Final MAE, returned / eligible |
|---|---|---|
| bearing/inner_diameter | 0.13825900982420372, 14 / 14 | 0.13825900982420372, 14 / 14 |
| flange/bore_diameter | 0.008101425841730656, 15 / 16 | 0.008101425841730656, 15 / 16 |
| flange/hole_diameter | 0.007904649202274792, 13 / 16 | 0.007904649202274792, 13 / 16 |
| flange/pitch_circle_diameter | 0.005524053844183871, 13 / 16 | 0.005524053844183871, 13 / 16 |
| flange/hub_diameter | None, 0 / 4 | None, 0 / 4 |
| spur_gear/bore_diameter | 0.006679527339844375, 15 / 15 | 0.006679527339844375, 15 / 15 |
| spur_gear/root_diameter | None, 0 / 15 | None, 0 / 15 |
| spur_gear/hub_diameter | None, 0 / 4 | None, 0 / 4 |
| spur_gear/hole_diameter | 0.00616435058949507, 4 / 4 | 0.00616435058949507, 4 / 4 |
| spur_gear/keyway_width | 0.003113640888548948, 4 / 4 | 0.003113640888548948, 4 / 4 |
| spur_gear/keyway_depth | 0.002022609003249969, 4 / 4 | 0.002022609003249969, 4 / 4 |

The benchmark ratios retain their existing accuracy and coverage. Hub ratio references exist for four gears, with no returned hub ratios on those benchmark views. The photograph's new hub and keyway ratios therefore remain image estimates requiring physical confirmation.

## Use and limitations

```powershell
.venv\Scripts\python.exe -m ml.vision4e.pipeline --model phase4f --inference-profile gear-recovery --input <photo> --output-dir <fresh-output>
```

The baseline profile remains reproducible. The gear-recovery profile is published only with validated components. The geometric proposal path is bounded to components nested in unknown regions, so it does not solve every localization failure. Part identity and physical depth cannot be established from appearance alone. Fresh photographs remain reserved for independent validation. All new feature observations require manual confirmation before CAD use.

## Verification

53 focused inference tests passed, along with 3 saved STEP checks and 2 saved-image/input/schema checks. The normal gear-recovery inference entry point reproduces the photograph result. The original analytical tooth module and CAD sources have no changes.

SHA256 verification checked 2949 protected original artifacts with 0 changes. The source photograph also retains its recorded hash. No retraining, dataset downloads or archive screening were performed.
