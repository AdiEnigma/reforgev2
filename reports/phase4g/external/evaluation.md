# Phase 4G.1 external real-photo evaluation

Frozen cohort of 30 Commons photographs, ten per target category, containing 38 annotated part appearances. 11 scenes are exhaustive. Complex scenes use partial annotations and contribute to recognition/localization and feature coverage, with unmatched predictions reported separately.

Annotations and images were frozen before inference. The evaluator verified the cohort lock and pinned policy/checkpoint. The completed archive eligibility ledger was reused for duplicate comparison. A known archive duplicate, bearing/035.jpg, was excluded before freezing. Photographic review and source/model descriptions excluded alternate views of the same identified parts, drawings, loose balls and dismantled bearing components from the cohort. Duplicate checks compared all 104 downloaded candidates against 1,998 existing archive/custom images using RGB SHA256 and DCT pHash. The bearing/019 nearest match was visually reviewed and depicts different parts. Residual identity uncertainty remains for anonymous public-source parts and unrecognized crops.

## Measurements

| Metric | Result |
|---|---:|
| images | 30 |
| physical_parts | 38 |
| objects | 38 |
| exhaustive_images | 11 |
| matched | 25 |
| missed | 13 |
| automatic_accuracy | 0.47368421052631576 |
| annotated_crop_accuracy | 0.5526315789473685 |
| accuracy_given_match | 0.72 |
| localization_recall | 0.6578947368421053 |
| box_iou_matched | 0.8457636959694683 |
| false_positives_per_exhaustive_image | 2.1818181818181817 |
| unmatched_in_partial_scenes | 35 |
| unknown_predictions_on_targets | 1 |

Per-category recognition recall includes localization misses and incorrect classifications.

| Category | References | Correct automatic | Recall |
|---|---:|---:|---:|
| spur_gear | 13 | 6 | 0.4615 |
| flange | 15 | 2 | 0.1333 |
| bearing | 10 | 10 | 1.0000 |

Confusion columns follow spur gear, flange, bearing, unknown and missed reference.

```json
[[6, 0, 3, 0, 4], [0, 2, 3, 1, 9], [0, 0, 10, 0, 0], [0, 0, 0, 0, 0]]
```

Exhaustive-scene precision and F1 are in results/evaluation.json. Three-target exhaustive macro F1 is unavailable because the flange scenes have partial annotations. False-positive measurements cover only the exhaustive subset. The cohort has no dedicated empty-scene controls.

## Engineering features

| Feature and method | Eligible | Returned | Correct |
|---|---:|---:|---:|
| spur_gear/hole_count/neural | 2 | 1 | 0 |
| spur_gear/hole_count/analytical | 2 | 0 | 0 |
| spur_gear/hole_count/fused | 2 | 1 | 0 |
| flange/hole_count/neural | 2 | 0 | 0 |
| flange/hole_count/analytical | 2 | 0 | 0 |
| flange/hole_count/fused | 2 | 0 | 0 |
| bearing/visible_ball_count/neural | 6 | 0 | 0 |
| bearing/visible_ball_count/analytical | 6 | 0 | 0 |
| bearing/visible_ball_count/fused | 6 | 0 | 0 |

Reference counts include verified absence of visible balls in shielded bearings, eight visible balls in bearing/000 and seven in bearing/005, zero web holes in two gears, and four bolt positions on each of two visible flange faces. Occupied bolt positions are counted as holes. Hidden teeth, holes and rolling elements were left unlabelled. Bearing visible-ball coverage follows the evaluator's distinction from the neural head's total rolling-element estimate. Ratios and absolute millimetres have no eligible references. Perspective, bevels, occlusion and missing dimensional references prevented dependable measurements. Their errors are unavailable.

## Phase 4G.2 failure evidence

- candidate filtering rejection affects 9 references. scene-0001/external-spur_gear-007-0, scene-0005/external-spur_gear-015-0, scene-0008/external-spur_gear-033-0, scene-0008/external-spur_gear-033-1, scene-0013/external-flange-007-0, scene-0017/external-flange-013-0, scene-0018/external-flange-021-0, scene-0019/external-flange-024-0, scene-0019/external-flange-024-2.
- classification error affects 7 references. scene-0000/external-spur_gear-001-0, scene-0006/external-spur_gear-018-0, scene-0009/external-spur_gear-039-0, scene-0012/external-flange-005-0, scene-0016/external-flange-010-0, scene-0018/external-flange-021-1, scene-0019/external-flange-024-1.
- engineering feature extraction failure affects 7 references. scene-0002/external-spur_gear-009-0, scene-0020/external-bearing-000-0, scene-0021/external-bearing-004-0, scene-0022/external-bearing-005-0, scene-0024/external-bearing-012-0, scene-0026/external-bearing-017-0, scene-0029/external-bearing-036-0.
- no suitable proposal affects 4 references. scene-0010/external-flange-001-0, scene-0014/external-flange-008-0, scene-0014/external-flange-008-1, scene-0015/external-flange-009-0.
- unresolved affects 2 references. scene-0000/external-spur_gear-001-0, scene-0019/external-flange-024-1.

Phase 4G.2 should investigate flange localization first, with nine of fifteen flange references missed. Reference crops still classify twelve of fifteen flanges as bearing, so flange recognition also needs investigation independent of localization. Three matched gears are classified as bearing. Visible-ball extraction returns no values on six eligible bearing references despite correct classification, while the returned gear-hole count is incorrect. Distinguish unsupported visible-ball output from numerical count errors when prioritizing engineering work. Use saved proposal overlays, rejection traces and reference-crop predictions to investigate each listed reference. Failure labels are evaluator diagnostics. A correct reference-crop prediction alone does not establish incorrect cropping. This run ends at evaluation.

## Reproduction

Run from the project root using the retained frozen files and a fresh output directory.

```powershell
.venv\Scripts\python.exe -m ml.vision4e.independent --annotations test_images/independent/external/annotations.json --archive-lock test_images/independent/external/cohort.lock.json --validate-only
.venv\Scripts\python.exe -m ml.vision4e.independent --annotations test_images/independent/external/annotations.json --archive-lock test_images/independent/external/cohort.lock.json --device cuda --output reports/phase4g/external/reproduction
```

Seven focused Phase 4G tests passed before scoring. The frozen cohort was rechecked after scoring.

## Source attribution

Downloaded files are Commons photographic renditions. The frozen manifest preserves original and rendition URLs, source-page metadata, authors, licenses and hashes. The table below credits the 30 scored photographs.

| Image | Source | Author | License |
|---|---|---|---|
| spur_gear/001.jpg | [File:Danziger Bridge Giant Gear at Night.jpg](https://commons.wikimedia.org/wiki/File:Danziger_Bridge_Giant_Gear_at_Night.jpg) | thepipe26 | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0) |
| spur_gear/007.jpg | [File:Gare de la Para 82.jpg](https://commons.wikimedia.org/wiki/File:Gare_de_la_Para_82.jpg) | Rémih | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0) |
| spur_gear/009.jpg | [File:Laserschneiden Zahnradritel.jpg](https://commons.wikimedia.org/wiki/File:Laserschneiden_Zahnradritel.jpg) | Florian Finster | [CC BY-SA 3.0](http://creativecommons.org/licenses/by-sa/3.0/) |
| spur_gear/012.jpg | [File:Charles Babbage Difference Engine No2 Gears on Drawing.jpg](https://commons.wikimedia.org/wiki/File:Charles_Babbage_Difference_Engine_No2_Gears_on_Drawing.jpg) | Marcin Wichary | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0) |
| spur_gear/013.jpg | [File:2009-08-19-kranbau-eberswalde-by-RalfR-08.jpg](https://commons.wikimedia.org/wiki/File:2009-08-19-kranbau-eberswalde-by-RalfR-08.jpg) | Ralf Roletschek (talk) | [CC BY-SA 2.5](https://creativecommons.org/licenses/by-sa/2.5) |
| spur_gear/015.jpg | [File:Aluminium STM-close-ups.jpg](https://commons.wikimedia.org/wiki/File:Aluminium_STM-close-ups.jpg) | STM Stein-Moser GmbH | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0) |
| spur_gear/018.jpg | [File:Engrenagem de antiga usina de açúcar (Gear former sugar mill) (13138679445).jpg](https://commons.wikimedia.org/wiki/File:Engrenagem_de_antiga_usina_de_a%C3%A7%C3%BAcar_(Gear_former_sugar_mill)_(13138679445).jpg) | Cícero R. C. Omena | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0) |
| spur_gear/022.jpg | [File:Gears on Tide Predicting Machine No. 2-2.jpg](https://commons.wikimedia.org/wiki/File:Gears_on_Tide_Predicting_Machine_No._2-2.jpg) | Steven Fine | [CC0](http://creativecommons.org/publicdomain/zero/1.0/deed.en) |
| spur_gear/033.jpg | [File:Gears - Astronomical clock in Copenhagen City Hall - Denmark.jpg](https://commons.wikimedia.org/wiki/File:Gears_-_Astronomical_clock_in_Copenhagen_City_Hall_-_Denmark.jpg) | Stefan W from Wien, Österreich | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0) |
| spur_gear/039.jpg | [File:Herman Goovaerts.jpg](https://commons.wikimedia.org/wiki/File:Herman_Goovaerts.jpg) | BulbaHopper | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0) |
| flange/001.jpg | [File:Ischgl - Hängebrücke Kitzloch 04.jpg](https://commons.wikimedia.org/wiki/File:Ischgl_-_H%C3%A4ngebr%C3%BCcke_Kitzloch_04.jpg) | Basotxerri | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0) |
| flange/004.jpg | [File:Flanged Rubber Bellows.jpg](https://commons.wikimedia.org/wiki/File:Flanged_Rubber_Bellows.jpg) | The Yeti (talk) | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0) |
| flange/005.jpg | [File:Toilet flange.jpg](https://commons.wikimedia.org/wiki/File:Toilet_flange.jpg) | Achim Hering | [Public domain](https://commons.wikimedia.org/wiki/File:Toilet_flange.jpg) |
| flange/007.jpg | [File:733 Coupled shaft.jpg](https://commons.wikimedia.org/wiki/File:733_Coupled_shaft.jpg) | Brinki | [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0) |
| flange/008.jpg | [File:Pipes 042 (ubt).JPG](https://commons.wikimedia.org/wiki/File:Pipes_042_(ubt).JPG) | Tomasz Sienicki [user: tsca, mail: tomasz.sienicki at gmail.com] | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) |
| flange/009.jpg | [File:Dortmund - Zeche Zollern24 - Schrottplatz 30 ies.jpg](https://commons.wikimedia.org/wiki/File:Dortmund_-_Zeche_Zollern24_-_Schrottplatz_30_ies.jpg) | Frank Vincentz | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0) |
| flange/010.jpg | [File:Verbinding baggertransportleiding 01.jpg](https://commons.wikimedia.org/wiki/File:Verbinding_baggertransportleiding_01.jpg) | Agnes Monkelbaan | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0) |
| flange/013.jpg | [File:WCapao bonito flange-saida-escap..JPG](https://commons.wikimedia.org/wiki/File:WCapao_bonito_flange-saida-escap..JPG) | Raul Campo s Nascimento (rautopia) | [CC BY-SA 3.0](http://creativecommons.org/licenses/by-sa/3.0/) |
| flange/021.jpg | [File:Ontmantelde zandtransport leidingen 04.jpg](https://commons.wikimedia.org/wiki/File:Ontmantelde_zandtransport_leidingen_04.jpg) | Agnes Monkelbaan | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0) |
| flange/024.jpg | [File:Электромагнитный клапан регулирования.jpg](https://commons.wikimedia.org/wiki/File:%D0%AD%D0%BB%D0%B5%D0%BA%D1%82%D1%80%D0%BE%D0%BC%D0%B0%D0%B3%D0%BD%D0%B8%D1%82%D0%BD%D1%8B%D0%B9_%D0%BA%D0%BB%D0%B0%D0%BF%D0%B0%D0%BD_%D1%80%D0%B5%D0%B3%D1%83%D0%BB%D0%B8%D1%80%D0%BE%D0%B2%D0%B0%D0%BD%D0%B8%D1%8F.jpg) | Sergevz | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0) |
| bearing/000.jpg | [File:Inline bearings-TRUE Swiss-Bones REDS-alike-Plastic retainer removed-IMG 7468-FRD.jpg](https://commons.wikimedia.org/wiki/File:Inline_bearings-TRUE_Swiss-Bones_REDS-alike-Plastic_retainer_removed-IMG_7468-FRD.jpg) | Fred Hsu on en.wikipedia | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0) |
| bearing/004.jpg | [File:1990s FAG 6304 RSR single row deep groove ball bearing made in Germany view 2.jpg](https://commons.wikimedia.org/wiki/File:1990s_FAG_6304_RSR_single_row_deep_groove_ball_bearing_made_in_Germany_view_2.jpg) | R. Henrik Nilsson | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0) |
| bearing/005.jpg | [File:Inline bearings-Bauer ZZ metal gap shield-Dirt trapped inside-IMG 7681-FRD.jpg](https://commons.wikimedia.org/wiki/File:Inline_bearings-Bauer_ZZ_metal_gap_shield-Dirt_trapped_inside-IMG_7681-FRD.jpg) | Fred Hsu on en.wikipedia | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0) |
| bearing/009.jpg | [File:Ball Bearing2.jpg](https://commons.wikimedia.org/wiki/File:Ball_Bearing2.jpg) | Solaris2006 | [CC BY-SA 3.0](http://creativecommons.org/licenses/by-sa/3.0/) |
| bearing/012.jpg | [File:1990s NSK Nippon Seiko Kabushiki gaisha ball bearing 608Z made in Japan.jpg](https://commons.wikimedia.org/wiki/File:1990s_NSK_Nippon_Seiko_Kabushiki_gaisha_ball_bearing_608Z_made_in_Japan.jpg) | R. Henrik Nilsson | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0) |
| bearing/013.jpg | [File:Second half of 20th century ball bearing 6203 C3 M7 by RKW.jpg](https://commons.wikimedia.org/wiki/File:Second_half_of_20th_century_ball_bearing_6203_C3_M7_by_RKW.jpg) | R. Henrik Nilsson | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0) |
| bearing/017.jpg | [File:Inline bearings-Max ILQ-like Abec 3-C ring removed-IMG 7536-FRD.jpg](https://commons.wikimedia.org/wiki/File:Inline_bearings-Max_ILQ-like_Abec_3-C_ring_removed-IMG_7536-FRD.jpg) | Fred Hsu on en.wikipedia | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0) |
| bearing/019.jpg | [File:Kugellager (565687652).jpg](https://commons.wikimedia.org/wiki/File:Kugellager_(565687652).jpg) | Joachim Fenkes from Tübingen, Germany | [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0) |
| bearing/021.jpg | [File:B7009CTA P4UL.jpg](https://commons.wikimedia.org/wiki/File:B7009CTA_P4UL.jpg) | KINEX | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0) |
| bearing/036.jpg | [File:1990s deep groove ball bearing with metal shields G007-2Z by Slovakian company ZVL.jpg](https://commons.wikimedia.org/wiki/File:1990s_deep_groove_ball_bearing_with_metal_shields_G007-2Z_by_Slovakian_company_ZVL.jpg) | R. Henrik Nilsson | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0) |
