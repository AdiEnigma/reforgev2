# Bounded Phase 4G audit amendment

The original report, frozen annotations and benchmark outputs are preserved. This amendment replays saved predictions with the current evaluator. The cohort is development data. Fresh photographs are reserved for final independent validation.

## Corrected evidence

Automatic accuracy remains 18/38 (47.4%) and localization recall remains 25/38 (65.8%). Two occupied-bolt hole-count labels are omitted as unverified, reducing engineering reference counts from ten to eight. Their original values and the omission reasons are in evaluation.json. Class labels and boxes retain their original values and uncertainties.

All eight remaining neural count references are unsupported by the current output vocabulary/ranges. The analytical and fused paths support two of the remaining references, returning no estimates for either. Six targets require zero outputs that those analytical paths do not emit. Supported numerical count accuracy is unavailable. The original raw count statistics remain preserved.

Physical-part totals count annotation IDs. Identity, full-inventory duplicate independence and ambiguous component boundaries remain unresolved. All flange scenes are partial, leaving flange exhaustive precision/F1 unsupported. False positives apply only to eleven exhaustive scenes. Ratio and tooth-count errors remain unmeasured.

## Localization misses

| Scene and component | Reviewed loss stage |
|---|---|
| scene-0001/external-spur_gear-007-0 | decoder_quality |
| scene-0005/external-spur_gear-015-0 | candidate_limit |
| scene-0008/external-spur_gear-033-0 | decoder_quality |
| scene-0008/external-spur_gear-033-1 | decoder_quality |
| scene-0010/external-flange-001-0 | no_matching_whole_part_box |
| scene-0013/external-flange-007-0 | overlap_suppression |
| scene-0014/external-flange-008-0 | no_matching_whole_part_box |
| scene-0014/external-flange-008-1 | no_matching_whole_part_box |
| scene-0015/external-flange-009-0 | no_matching_whole_part_box |
| scene-0017/external-flange-013-0 | decoder_quality |
| scene-0018/external-flange-021-0 | decoder_quality |
| scene-0019/external-flange-024-0 | decoder_quality |
| scene-0019/external-flange-024-2 | decoder_quality |

Seven references have matching decoder-rejected masks, one reaches the candidate cap and one loses matching proposals through suppression. Four have no matching whole-part box. No missed reference has a matching final-cutoff rejection. Matching box overlap alone does not verify a useful mask. In scene-0005, the largest-overlap decoder mask covers background, while a later candidate contains the clipped gear. Scene-0013 includes a selected shaft/flange assembly whose box is just below matching IoU, making the component boundary relevant to its apparent miss.

## Matched classification errors

| Scene and component | Finding |
|---|---|
| scene-0000/external-spur_gear-001-0 | prediction_changes_with_framing |
| scene-0006/external-spur_gear-018-0 | reference_crop_also_incorrect |
| scene-0009/external-spur_gear-039-0 | reference_crop_also_incorrect |
| scene-0012/external-flange-005-0 | reference_crop_also_incorrect |
| scene-0016/external-flange-010-0 | reference_crop_also_incorrect |
| scene-0018/external-flange-021-1 | reference_crop_also_incorrect |
| scene-0019/external-flange-024-1 | prediction_changes_with_framing |

Five errors persist on reference crops. Two change class with framing while retaining the visible target. Their cause remains unresolved. Twelve of fifteen flange reference crops become bearing. Five of seven matched errors exceed 99% confidence, so confidence alone provides weak error protection on this cohort.

## Provisional flange sample

Reviewed 25 distinct filename groups, five from each bounding-box area quintile. All 548 provisional flange rows come from the same source archive. The sample contains plausible flange components and four studded wheel adapters, with no definite bearing mislabels. Product/catalogue imagery dominates. Eight sampled crops carry existing mask-quality flags. The sample supports investigation of a visual-domain gap with installed, occluded external parts. Label-corruption prevalence and retraining necessity remain unresolved. Exact sample IDs, cached crop paths and flags are retained in evaluation.json.

## Ranked inference fixes

1. Whole-part proposal retention and nested-part suppression. Investigate decoder-quality false rejection, cap consumption by fragments and suppression by larger assemblies. Affected file `ml/vision4e/models.py`. Retraining is unnecessary for these logic investigations.
2. Background and fragment verification before accepting a mechanical detection. Eighteen of twenty-four exhaustive-scene target false positives become bearing. Affected files `ml/vision4e/models.py` and `ml/vision4e/pipeline.py`. The need for learned verification remains unresolved.
3. Crop-framing consistency for the two framing-sensitive errors, followed by flange recognition under installed views. Affected files `ml/vision4e/pipeline.py`, `ml/inference/preprocessing.py` and, if later justified, `ml/training/phase4f.py`. Retraining is unresolved.
4. Evidence-aware shield handling and explicit engineering abstention reasons. Investigate the open-bearing false shield before extending numerical outputs. Affected files `ml/vision4e/features.py` and `ml/vision4e/four_class.py`. Reporting and analytical fixes need no retraining. New learned zero/visible-ball outputs would need training and compatibility verification.

The implemented changes add evaluator diagnostics and this separate amendment. Inference fixes listed above are subsequent work. Original scalar metrics and failure labels remain available for compatibility. The new engineering evidence distinguishes unsupported targets, upstream misses, unavailable outputs and numerical errors. No inference rerun is required to reproduce this audit.
