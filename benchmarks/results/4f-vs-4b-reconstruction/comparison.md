# Matched 4B and 4F reconstruction

Held-out synthetic components, ten per category. Both checkpoints use all stored views, the analytical CAD solver and no SAM. Four-class logits map into the legacy category slots without changing expert outputs or training weights. Temperature is 1 for both models.

Shape IoU is volumetric overlap after each shape is normalized by its own maximum bounding span. Origins and orientations remain fixed. Failures contribute zero to the reported mean and threshold success rate.

| Mode | Model | Category | Valid STEP | Complete | Mean normalized IoU, all attempts | Cases with IoU >= 0.80 |
|---|---|---|---|---|---|---|
| calibrated_multi | phase4b-hybrid | spur_gear | 10/10 | 0/10 | 91.3% | 9/10 |
| calibrated_multi | phase4b-hybrid | bearing | 10/10 | 1/10 | 63.4% | 1/10 |
| calibrated_multi | phase4b-hybrid | flange | 10/10 | 3/10 | 88.0% | 7/10 |
| uncalibrated_multi | phase4b-hybrid | spur_gear | 10/10 | 0/10 | 90.4% | 8/10 |
| uncalibrated_multi | phase4b-hybrid | bearing | 10/10 | 0/10 | 64.4% | 1/10 |
| uncalibrated_multi | phase4b-hybrid | flange | 10/10 | 0/10 | 86.8% | 6/10 |
| calibrated_multi | phase4f | spur_gear | 9/10 | 0/10 | 80.2% | 8/10 |
| calibrated_multi | phase4f | bearing | 9/10 | 0/10 | 58.0% | 0/10 |
| calibrated_multi | phase4f | flange | 9/10 | 4/10 | 83.8% | 8/10 |
| uncalibrated_multi | phase4f | spur_gear | 10/10 | 0/10 | 90.8% | 9/10 |
| uncalibrated_multi | phase4f | bearing | 9/10 | 0/10 | 59.8% | 1/10 |
| uncalibrated_multi | phase4f | flange | 10/10 | 0/10 | 90.5% | 8/10 |

These measurements establish synthetic reconstruction performance. The retained real photographs lack reference CAD, so real-photo 3D accuracy remains unmeasured. The Phase 4G RGB feature-recovery path does not feed this CAD solver and is not evaluated as an end-to-end reconstruction system.
