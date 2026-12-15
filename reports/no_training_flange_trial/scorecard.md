# Frozen-model photographic comparison

All results use existing checkpoints without training. These retained photographs are development/regression data. They do not establish accuracy on new physical parts.

flange_candidate retained: False. External flange gain: False. Regressions: synthetic/bearing recognition decreased.

flange_proposals retained: False. External flange gain: False. Regressions: synthetic/bearing recognition decreased.

| Profile | Cohort | Category | Metric | Result | At least 80% |
|---|---|---|---|---|---|
| baseline | external | spur_gear | end-to-end recognition recall | 46.2% (6/13) | No |
| baseline | external | spur_gear | localization recall | 69.2% (9/13) | No |
| baseline | external | flange | end-to-end recognition recall | 13.3% (2/15) | No |
| baseline | external | flange | localization recall | 40.0% (6/15) | No |
| baseline | external | bearing | end-to-end recognition recall | 100.0% (10/10) | Yes |
| baseline | external | bearing | localization recall | 100.0% (10/10) | Yes |
| baseline | external | spur_gear | hole_count exact accuracy | 0.0% (0/2) | No |
| baseline | external | bearing | visible_ball_count exact accuracy | 0.0% (0/6) | No |
| baseline | real | spur_gear | end-to-end recognition recall | 57.1% (4/7) | No |
| baseline | real | spur_gear | localization recall | 57.1% (4/7) | No |
| baseline | real | spur_gear | precision | 25.0% | No |
| baseline | real | spur_gear | f1 | 34.8% | No |
| baseline | real | flange | end-to-end recognition recall | 94.4% (17/18) | Yes |
| baseline | real | flange | localization recall | 94.4% (17/18) | Yes |
| baseline | real | flange | precision | 42.5% | No |
| baseline | real | flange | f1 | 58.6% | No |
| baseline | real | bearing | end-to-end recognition recall | 59.1% (13/22) | No |
| baseline | real | bearing | localization recall | 59.1% (13/22) | No |
| baseline | real | bearing | precision | 15.5% | No |
| baseline | real | bearing | f1 | 24.5% | No |
| flange_candidate | external | spur_gear | end-to-end recognition recall | 46.2% (6/13) | No |
| flange_candidate | external | spur_gear | localization recall | 69.2% (9/13) | No |
| flange_candidate | external | flange | end-to-end recognition recall | 13.3% (2/15) | No |
| flange_candidate | external | flange | localization recall | 40.0% (6/15) | No |
| flange_candidate | external | bearing | end-to-end recognition recall | 100.0% (10/10) | Yes |
| flange_candidate | external | bearing | localization recall | 100.0% (10/10) | Yes |
| flange_candidate | external | spur_gear | hole_count exact accuracy | 0.0% (0/2) | No |
| flange_candidate | external | bearing | visible_ball_count exact accuracy | 0.0% (0/6) | No |
| flange_candidate | real | spur_gear | end-to-end recognition recall | 57.1% (4/7) | No |
| flange_candidate | real | spur_gear | localization recall | 57.1% (4/7) | No |
| flange_candidate | real | spur_gear | precision | 25.0% | No |
| flange_candidate | real | spur_gear | f1 | 34.8% | No |
| flange_candidate | real | flange | end-to-end recognition recall | 94.4% (17/18) | Yes |
| flange_candidate | real | flange | localization recall | 94.4% (17/18) | Yes |
| flange_candidate | real | flange | precision | 39.5% | No |
| flange_candidate | real | flange | f1 | 55.7% | No |
| flange_candidate | real | bearing | end-to-end recognition recall | 59.1% (13/22) | No |
| flange_candidate | real | bearing | localization recall | 59.1% (13/22) | No |
| flange_candidate | real | bearing | precision | 15.9% | No |
| flange_candidate | real | bearing | f1 | 25.0% | No |
| flange_proposals | external | spur_gear | end-to-end recognition recall | 46.2% (6/13) | No |
| flange_proposals | external | spur_gear | localization recall | 69.2% (9/13) | No |
| flange_proposals | external | flange | end-to-end recognition recall | 13.3% (2/15) | No |
| flange_proposals | external | flange | localization recall | 40.0% (6/15) | No |
| flange_proposals | external | bearing | end-to-end recognition recall | 100.0% (10/10) | Yes |
| flange_proposals | external | bearing | localization recall | 100.0% (10/10) | Yes |
| flange_proposals | external | spur_gear | hole_count exact accuracy | 0.0% (0/2) | No |
| flange_proposals | external | bearing | visible_ball_count exact accuracy | 0.0% (0/6) | No |
| flange_proposals | real | spur_gear | end-to-end recognition recall | 57.1% (4/7) | No |
| flange_proposals | real | spur_gear | localization recall | 57.1% (4/7) | No |
| flange_proposals | real | spur_gear | precision | 25.0% | No |
| flange_proposals | real | spur_gear | f1 | 34.8% | No |
| flange_proposals | real | flange | end-to-end recognition recall | 94.4% (17/18) | Yes |
| flange_proposals | real | flange | localization recall | 94.4% (17/18) | Yes |
| flange_proposals | real | flange | precision | 41.5% | No |
| flange_proposals | real | flange | f1 | 57.6% | No |
| flange_proposals | real | bearing | end-to-end recognition recall | 59.1% (13/22) | No |
| flange_proposals | real | bearing | localization recall | 63.6% (14/22) | No |
| flange_proposals | real | bearing | precision | 15.5% | No |
| flange_proposals | real | bearing | f1 | 24.5% | No |

Missing eligible predictions and localization failures count as failures in recognition and feature accuracy.

External flange scenes are partially annotated, so full-cohort flange precision and F1 are unavailable. Empty-scene controls are absent.

Object/semantic mask IoU, feature-presence F1, real dimension-ratio accuracy, normalized 3D IoU and correct complete CAD success are unverified by this run. Photographic box overlap cannot establish mask or CAD correctness. The photographs have no independent reference CAD or verified ratio measurements.

The experiment does not activate a candidate in the default inference profile. Compare per-category gains and regressions before using a candidate.
