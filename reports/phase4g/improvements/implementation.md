# Phase 4G.2B implementation and bounded comparison

One fixed candidate per subsystem was implemented and measured sequentially against the last accepted profile. The three candidates failed acceptance. Runtime selection reverts each rejected component to baseline, and the phase4g2b entry point refuses activation when its accepted component list is empty. Experimental implementations remain in the comparison runner for reproduction.

Baseline reproduction matches external recognition/localization/confusion and the saved real/synthetic object, correct, matched and unmatched totals.

Both branches use the frozen external annotations with the same two audit omissions of unverified occupied-bolt counts. The cohort remains development data. There are 30 external photographs, 75 real regression references in 74 scenes and 112 synthetic regression references.

## Component decisions

| Candidate | Retained | Evidence |
|---|---|---|
| localization | False | external/automatic_accuracy decreased. external/localization_recall decreased. external/spur_gear recognition or localization decreased. external/flange recognition or localization decreased. external/bearing recognition or localization decreased. real/automatic_accuracy decreased. real/localization_recall decreased. real/spur_gear recognition or localization decreased. real/flange recognition or localization decreased. synthetic/false positives increased. No measured acceptance gain |
| classification | False | No measured acceptance gain |
| engineering | False | No measured acceptance gain |

The localization candidate reduced external false positives from 24 to 1 but lost five correct recognitions and nine matches. External flange correct recognition fell from 2/15 to 0/15, gear recognition from 6/13 to 4/13, and bearing recognition from 10/10 to 9/10. Real recognition fell from 49/75 to 47/75. Synthetic recognition stayed 112/112 while unmatched detections rose from 72 to 78. The candidate therefore fails the category and regression gates.

The framing candidate changed no scored recognition outcome and introduced inference overhead. The engineering candidate passed controlled fixtures for analytical zero and open-bearing shield conflicts, but produced no additional correct eligible counts on the external or synthetic references. Fixture success is insufficient to enable either candidate. The installed-flange failure remains unresolved.

## Paired recognition and latency

| Stage | Cohort | Correct / references | Matched / references | Accuracy given match | FP / exhaustive image | Mean / median / p95 seconds |
|---|---|---:|---:|---:|---:|---|
| baseline | external | 18/38 | 25/38 | 0.7200 | 2.1818 | 0.9281 / 0.8805 / 1.2493 |
| baseline | real | 49/75 | 50/75 | 0.9800 | 2.7297 | 0.6210 / 0.6207 / 0.7663 |
| baseline | synthetic | 112/112 | 112/112 | 1.0000 | 0.6429 | 0.2368 / 0.2080 / 0.4518 |
| localization | external | 13/38 | 16/38 | 0.8125 | 0.0909 | 2.2683 / 2.1562 / 4.2610 |
| localization | real | 47/75 | 48/75 | 0.9792 | 1.7297 | 1.3926 / 1.3764 / 1.8890 |
| localization | synthetic | 112/112 | 112/112 | 1.0000 | 0.6964 | 0.7706 / 0.7709 / 1.1232 |
| classification | external | 18/38 | 25/38 | 0.7200 | 2.1818 | 0.9853 / 0.9796 / 1.4239 |
| classification | real | 49/75 | 50/75 | 0.9800 | 2.7297 | 0.8278 / 0.8098 / 1.2040 |
| classification | synthetic | 112/112 | 112/112 | 1.0000 | 0.6429 | 0.4818 / 0.4314 / 0.8010 |
| engineering | external | 18/38 | 25/38 | 0.7200 | 2.1818 | 0.9482 / 0.9324 / 1.4186 |
| engineering | real | 49/75 | 50/75 | 0.9800 | 2.7297 | 0.5556 / 0.5660 / 0.7356 |
| engineering | synthetic | 112/112 | 112/112 | 1.0000 | 0.6429 | 0.3422 / 0.3353 / 0.4393 |

Timing uses synchronized CUDA and a warm-up image for each stage, excludes dataset loading, reference-crop diagnostics and export. Measurements are from one sequential cycle and are descriptive. The final accepted configuration is baseline.

## Per-category baseline and final

| Cohort | Category | Correct baseline / final | Localized baseline / final | References |
|---|---|---|---|---:|
| external | spur_gear | 6 / 6 | 9 / 9 | 13 |
| external | flange | 2 / 2 | 6 / 6 | 15 |
| external | bearing | 10 / 10 | 10 / 10 | 10 |
| external | unknown | 0 / 0 | 0 / 0 | 0 |
| real | spur_gear | 4 / 4 | 4 / 4 | 7 |
| real | flange | 17 / 17 | 17 / 17 | 18 |
| real | bearing | 13 / 13 | 13 / 13 | 22 |
| real | unknown | 15 / 15 | 16 / 16 | 28 |
| synthetic | spur_gear | 15 / 15 | 15 / 15 | 15 |
| synthetic | flange | 16 / 16 | 16 / 16 | 16 |
| synthetic | bearing | 14 / 14 | 14 / 14 | 14 |
| synthetic | unknown | 67 / 67 | 67 / 67 | 67 |

Exhaustive-scene per-class precision/F1 and confusion matrices for every candidate are in comparison.json. External flange precision/F1 remain unsupported because all flange scenes are partial. External false positives cover eleven exhaustive scenes. Unknown predictions are preserved and scored according to the original protocol.

## Engineering counts

| Cohort | Method and target | Baseline correct / returned / eligible | Engineering candidate |
|---|---|---|---|
| external | spur_gear/hole_count/neural | 0 / 1 / 2 | 0 / 1 / 2 |
| external | spur_gear/hole_count/analytical | 0 / 0 / 2 | 0 / 0 / 2 |
| external | spur_gear/hole_count/fused | 0 / 1 / 2 | 0 / 1 / 2 |
| external | bearing/visible_ball_count/neural | 0 / 0 / 6 | 0 / 0 / 6 |
| external | bearing/visible_ball_count/analytical | 0 / 0 / 6 | 0 / 0 / 6 |
| external | bearing/visible_ball_count/fused | 0 / 0 / 6 | 0 / 0 / 6 |
| synthetic | bearing/visible_ball_count/neural | 0 / 0 / 7 | 0 / 0 / 7 |
| synthetic | bearing/visible_ball_count/analytical | 0 / 0 / 7 | 0 / 0 / 7 |
| synthetic | bearing/visible_ball_count/fused | 0 / 0 / 7 | 0 / 0 / 7 |
| synthetic | flange/hole_count/neural | 16 / 16 / 16 | 16 / 16 / 16 |
| synthetic | flange/hole_count/analytical | 13 / 13 / 16 | 13 / 13 / 16 |
| synthetic | flange/hole_count/fused | 16 / 16 / 16 | 16 / 16 / 16 |
| synthetic | spur_gear/tooth_count/neural | 3 / 15 / 15 | 3 / 15 / 15 |
| synthetic | spur_gear/tooth_count/analytical | 15 / 15 / 15 | 15 / 15 / 15 |
| synthetic | spur_gear/tooth_count/fused | 15 / 15 / 15 | 15 / 15 / 15 |

Baseline neural heads retain their trained ranges and total-element semantics. The experimental analytical branch requires complete, supported image evidence for zero and abstains when it cannot establish absence. Its additional provenance, uncertainty and manual-confirmation fields remain experimental. Incorrect predictions are identified through scored ground truth, while inference outputs remain estimates. No tooth or positive flange-hole gains were established.

## Ratios

| Cohort and target | Baseline MAE / returned / eligible | Final MAE / returned / eligible |
|---|---|---|
| synthetic/bearing/inner_diameter | 0.13825900982420372 / 14 / 14 | 0.13825900982420372 / 14 / 14 |
| synthetic/unknown/hole_diameter | None / 0 / 39 | None / 0 / 39 |
| synthetic/flange/bore_diameter | 0.008101425841730656 / 15 / 16 | 0.008101425841730656 / 15 / 16 |
| synthetic/flange/hole_diameter | 0.007904649202274792 / 13 / 16 | 0.007904649202274792 / 13 / 16 |
| synthetic/flange/pitch_circle_diameter | 0.005524053844183871 / 13 / 16 | 0.005524053844183871 / 13 / 16 |
| synthetic/spur_gear/bore_diameter | 0.006679527339844375 / 15 / 15 | 0.006679527339844375 / 15 / 15 |
| synthetic/spur_gear/root_diameter | None / 0 / 15 | None / 0 / 15 |
| synthetic/spur_gear/hole_diameter | 0.00616435058949507 / 4 / 4 | 0.00616435058949507 / 4 / 4 |

External ratio and absolute-millimetre accuracy remain unavailable. Existing synthetic targets supply ratio comparisons. Ratio coverage and error regression reasons for rejected candidates are preserved in comparison.json.

## Outputs and reproduction

Each stage directory contains the thirty external images with masks, contextual and neutral crops, localization overlays and feature overlays. comparison.json retains per-image findings for all three cohorts. The frozen source manifest retains original authors, licenses and source URLs at test_images/independent/external/annotations.json.

The production baseline remains the normal inference default. Its saved configuration is the policy object in comparison.json and profile.json. Running an explicit phase4g2b profile fails with a clear message because no candidate was accepted. Rejected candidates are reachable only through the explicit comparison experiment.

```powershell
.venv\Scripts\python.exe -m ml.vision4e.improve4g --output reports/phase4g/improvements-reproduction
.venv\Scripts\python.exe -m ml.vision4e.pipeline --model phase4f --input <existing-photo> --inference-profile baseline --output-dir <fresh-directory>
```

## Remaining limitations and Phase 4G.3

Automatic CAD integration is blocked by flange recognition, localization losses, false positives, unavailable engineering outputs and missing independent real scale/ratio evidence. Current results support manual inspection of candidate observations. A later improvement cycle needs stronger whole-part evidence and validated visibility checks before CAD hand-off. Fresh photographs remain reserved for independent validation after development decisions. Weights and original inference thresholds are preserved, and CAD implementations were untouched.

## Verification

Focused inference tests passed 42 checks, saved STEP verification passed 3 checks, and saved-image/input/schema contracts passed 2 checks. One unrelated depth integration test was deselected. The normal baseline inference entry point was smoke-tested on an existing bearing photograph.

SHA256 comparison verified 2949 original artifacts, including frozen annotations, policy and checkpoint, with zero changed files.
