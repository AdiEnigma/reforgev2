# Synthetic held-out benchmark

Seed 4719. Native multi-view calibrated successes are also indexed in calibrated/. Size and interference tests use one uncalibrated composited front view. Compare interference to size50. See category_metrics.csv and specimen_metrics.csv for coverage and individual errors.

|Checkpoint|Scenario|Correct / classified|Verified CAD / attempted|Mean object IoU|
|---|---|---|---|---|
|phase4b-hybrid|background|17/35|20/35|0.10621839193106114|
|phase4b-hybrid|brightness_contrast|15/35|10/35|0.6104454228661549|
|phase4b-hybrid|calibrated|29/29|29/29|0.8602929912897489|
|phase4b-hybrid|multi|35/35|30/35|0.8646068448876676|
|phase4b-hybrid|offcenter|19/35|11/35|0.6277297927217023|
|phase4b-hybrid|relative|35/35|30/35|0.8646068448876676|
|phase4b-hybrid|rotation|17/35|6/35|0.6291410611487996|
|phase4b-hybrid|shadow_blur|20/35|17/35|0.4578662729607148|
|phase4b-hybrid|single|8/35|7/35|0.9310228827157203|
|phase4b-hybrid|size10|21/35|11/35|0.704269916864218|
|phase4b-hybrid|size25|20/35|13/35|0.7269480476939307|
|phase4b-hybrid|size50|20/35|11/35|0.6235199720091152|
|phase4b-hybrid|size80|18/35|15/35|0.4929507242597957|
|phase2b-lite|background|16/35|20/35|0.11898004513190237|
|phase2b-lite|brightness_contrast|14/35|11/35|0.611273538044887|
|phase2b-lite|calibrated|29/29|28/29|0.8797775072394048|
|phase2b-lite|multi|35/35|29/35|0.8844301410232837|
|phase2b-lite|offcenter|16/35|13/35|0.6503836488486795|
|phase2b-lite|relative|34/35|27/35|0.8844301410232837|
|phase2b-lite|rotation|15/35|7/35|0.6349145665361802|
|phase2b-lite|shadow_blur|18/35|18/35|0.4130674568261907|
|phase2b-lite|single|5/35|9/35|0.9361933402396488|
|phase2b-lite|size10|19/35|11/35|0.683581770904746|
|phase2b-lite|size25|17/35|10/35|0.7128513551671344|
|phase2b-lite|size50|16/35|8/35|0.6365227169896022|
|phase2b-lite|size80|16/35|12/35|0.562479272833228|
## Source specimens

- spur_gear — [spur_gear-00054](../synthetic_test/spur_gear/spur_gear-00054/source.json), [spur_gear-00061](../synthetic_test/spur_gear/spur_gear-00061/source.json), [spur_gear-00085](../synthetic_test/spur_gear/spur_gear-00085/source.json), [spur_gear-00116](../synthetic_test/spur_gear/spur_gear-00116/source.json), [spur_gear-00147](../synthetic_test/spur_gear/spur_gear-00147/source.json)
- flange — [flange-00009](../synthetic_test/flange/flange-00009/source.json), [flange-00016](../synthetic_test/flange/flange-00016/source.json), [flange-00047](../synthetic_test/flange/flange-00047/source.json), [flange-00139](../synthetic_test/flange/flange-00139/source.json), [flange-00147](../synthetic_test/flange/flange-00147/source.json)
- stepped_shaft — [stepped_shaft-00054](../synthetic_test/stepped_shaft/stepped_shaft-00054/source.json), [stepped_shaft-00061](../synthetic_test/stepped_shaft/stepped_shaft-00061/source.json), [stepped_shaft-00078](../synthetic_test/stepped_shaft/stepped_shaft-00078/source.json), [stepped_shaft-00085](../synthetic_test/stepped_shaft/stepped_shaft-00085/source.json), [stepped_shaft-00147](../synthetic_test/stepped_shaft/stepped_shaft-00147/source.json)
- bracket — [bracket-00009](../synthetic_test/bracket/bracket-00009/source.json), [bracket-00016](../synthetic_test/bracket/bracket-00016/source.json), [bracket-00023](../synthetic_test/bracket/bracket-00023/source.json), [bracket-00054](../synthetic_test/bracket/bracket-00054/source.json), [bracket-00130](../synthetic_test/bracket/bracket-00130/source.json)
- bearing — [bearing-00078](../synthetic_test/bearing/bearing-00078/source.json), [bearing-00085](../synthetic_test/bearing/bearing-00085/source.json), [bearing-00092](../synthetic_test/bearing/bearing-00092/source.json), [bearing-00109](../synthetic_test/bearing/bearing-00109/source.json), [bearing-00130](../synthetic_test/bearing/bearing-00130/source.json)
- plate_with_holes — [plate_with_holes-00030](../synthetic_test/plate_with_holes/plate_with_holes-00030/source.json), [plate_with_holes-00047](../synthetic_test/plate_with_holes/plate_with_holes-00047/source.json), [plate_with_holes-00054](../synthetic_test/plate_with_holes/plate_with_holes-00054/source.json), [plate_with_holes-00066](../synthetic_test/plate_with_holes/plate_with_holes-00066/source.json), [plate_with_holes-00123](../synthetic_test/plate_with_holes/plate_with_holes-00123/source.json)
- unknown — [unknown-00023](../synthetic_test/unknown/unknown-00023/source.json), [unknown-00047](../synthetic_test/unknown/unknown-00047/source.json), [unknown-00078](../synthetic_test/unknown/unknown-00078/source.json), [unknown-00116](../synthetic_test/unknown/unknown-00116/source.json), [unknown-00147](../synthetic_test/unknown/unknown-00147/source.json)

## Clean multi-view results

|Checkpoint|Category|Correct / attempted|Verified CAD / attempted|Object IoU|Semantic mIoU|Normalized CAD IoU (n)|
|---|---|---|---|---|---|---|
|phase4b-hybrid|spur_gear|5/5|5/5|0.8425936058500056|0.1590179724580862|0.8391262863817521 (5)|
|phase4b-hybrid|flange|5/5|5/5|0.8655184662522419|0.14068362076612528|0.9138302521798976 (5)|
|phase4b-hybrid|stepped_shaft|5/5|5/5|0.8645780939765937|0.06135749941353106|0.91839832410166 (5)|
|phase4b-hybrid|bracket|5/5|5/5|0.7404843529563474|0.08910593412640974|0.8565973366105831 (5)|
|phase4b-hybrid|bearing|5/5|5/5|0.943824029443005|0.10754982284029646|0.7195086775996501 (5)|
|phase4b-hybrid|plate_with_holes|5/5|5/5|0.8770817053529957|0.08526706538573539|0.7734473889230655 (5)|
|phase4b-hybrid|unknown|5/5|0/5|0.9181676603824845|0.026225443097659663| (0)|
|phase2b-lite|spur_gear|5/5|5/5|0.864112406838078|0.1599925535258754|0.7965728838050662 (5)|
|phase2b-lite|flange|5/5|5/5|0.8706613416922089|0.13129979340802417|0.9163429105168646 (5)|
|phase2b-lite|stepped_shaft|5/5|4/5|0.8984320121980497|0.05593874067303741|0.9001693522831509 (4)|
|phase2b-lite|bracket|5/5|5/5|0.8008325519485006|0.07865416692193347|0.8502439007657994 (5)|
|phase2b-lite|bearing|5/5|5/5|0.9440116864120407|0.10974611741183664|0.7088631039970903 (5)|
|phase2b-lite|plate_with_holes|5/5|5/5|0.8905773856930518|0.07958604820584303|0.837327444302528 (5)|
|phase2b-lite|unknown|5/5|0/5|0.9223836023810545|0.024185384185150087| (0)|

## Bearing interference

|Checkpoint|Front view condition|Correct / attempted|Unknown decisions|Mean object IoU|
|---|---|---|---|---|
|phase4b-hybrid|single|0/5|2|0.881|
|phase4b-hybrid|size80|3/5|1|0.625|
|phase4b-hybrid|size50|3/5|0|0.746|
|phase4b-hybrid|size25|3/5|0|0.773|
|phase4b-hybrid|size10|4/5|1|0.681|
|phase4b-hybrid|offcenter|3/5|0|0.742|
|phase4b-hybrid|background|5/5|0|0.126|
|phase4b-hybrid|brightness_contrast|3/5|0|0.709|
|phase4b-hybrid|shadow_blur|5/5|0|0.529|
|phase4b-hybrid|rotation|3/5|1|0.743|
|phase2b-lite|single|0/5|4|0.897|
|phase2b-lite|size80|3/5|1|0.647|
|phase2b-lite|size50|3/5|0|0.715|
|phase2b-lite|size25|3/5|0|0.762|
|phase2b-lite|size10|4/5|1|0.704|
|phase2b-lite|offcenter|3/5|0|0.727|
|phase2b-lite|background|4/5|1|0.130|
|phase2b-lite|brightness_contrast|3/5|0|0.664|
|phase2b-lite|shadow_blur|5/5|0|0.484|
|phase2b-lite|rotation|3/5|0|0.711|

## Best and worst scored clean multi-view reconstructions

- phase4b-hybrid, Lowest: [bearing-00085 preview](phase4b-hybrid/multi/bearing/bearing-00085/preview.png), normalized IoU 0.575.
- phase4b-hybrid, Highest: [spur_gear-00054 preview](phase4b-hybrid/multi/spur_gear/spur_gear-00054/preview.png), normalized IoU 0.979.
- phase2b-lite, Lowest: [spur_gear-00116 preview](phase2b-lite/multi/spur_gear/spur_gear-00116/preview.png), normalized IoU 0.575.
- phase2b-lite, Highest: [spur_gear-00054 preview](phase2b-lite/multi/spur_gear/spur_gear-00054/preview.png), normalized IoU 0.979.

## Clean multi-view failures

- phase4b-hybrid: reconstruction outcomes {'approximate': 22, 'exterior_only': 3, 'complete': 5, 'insufficient_evidence': 5}. Classification errors {}.
- phase2b-lite: reconstruction outcomes {'approximate': 23, 'exterior_only': 3, 'complete': 3, 'insufficient_evidence': 6}. Classification errors {}.

## Interpretation

All CAD means condition on an exported measurable shape. The CAD coverage columns include abstentions and failures. Unknowns are rejection targets and lack a supported reconstruction family. A calibrated multi-view entry reuses exactly the native multi-view result when scale was recovered. The calibrated directory is a subset, not an independent experiment.

Size controls vary projected width while preserving aspect ratio and fitting the frame. Other perturbations vary one condition around size50, except shadow and blur, which are combined. Object-mask cutouts and synthetic backgrounds are controlled interventions. They cannot establish the cause of a failure on an individual photograph.

The two original real-photo cases yielded zero correct decisions for both checkpoints: gear classified as bracket, bearing rejected. Use the bearing table to distinguish the same rejection from other misclassifications. Phase 4D should test paired real photographs at controlled framing, backgrounds and exposure, and collect independent object and semantic masks before estimating real-world accuracy.

See independence.json for paired reference-removal and folder-rename checks. Calibration uncertainty is recorded only when supplied or quantified by the solver.