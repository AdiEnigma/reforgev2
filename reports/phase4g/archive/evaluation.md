# Phase 4G.1 archive-first evaluation

**Outcome: insufficient evidence of independence.** The approved cohort contains zero images. The evaluator stopped at the frozen manifest check. Classification, localization, count coverage and ratio errors are unavailable.

| Target | Candidate images after recorded exclusions | Approved part groups | Shortfall against 20 |
|---|---:|---:|---:|
| Spur gear (archive label: gear) | 167 | 0 | 20 |
| Flange | 37 | 0 | 20 |
| Bearing | 149 | 0 | 20 |

The screen verified both archive checksums and examined 1,995 distinct pixel hashes among target-labelled objects in the deduplicated review queue. It resolved historical review decisions to 614 archive members, including decisions for objects absent from the active release. It also checked active train, validation and test groups, member aliases, known exact/near duplicate links, cached source members, reviewed filename stems and local custom-image pixel hashes. Each ledger entry identifies the source member(s), source annotation IDs, pixel hash, group and exclusion evidence. Counts above describe source labels before photographic or engineering verification.

The Phase 4D handover documents visual review of contact sheets and selected full frames. The available decision files identify reviewed objects and duplicate pairs but provide no exhaustive membership list for images displayed during development. The residual candidates also lack physical-part IDs. The records therefore leave prior exposure unresolved for all remaining candidates. The screening decision does not imply all candidates were used. No images or engineering measurements were admitted on that assumption.

The approved annotations are frozen in annotations.json with their digest and asset list in cohort.lock.json. Archive scoring retains the four-class predictor. An unknown prediction on a matched target counts as a recognition failure; a missed localization has its own confusion column. Exhaustive-scene false positives include unmatched predictions of the three target classes. Three-target macro F1 requires support for all three. Verified counts use correct / returned / eligible; verified ratios use returned / eligible and MAE. Seven focused tests passed.

To reproduce the empty-cohort evaluation from PowerShell:

```powershell
Set-Location D:\reforge-ai-v2
.venv\Scripts\python.exe -m ml.vision4e.independent --annotations reports/phase4g/archive/annotations.json --archive-lock reports/phase4g/archive/cohort.lock.json --output reports/phase4g/archive/results
```

For a later external cohort, source original photographs from distinct part groups, verify subtype and provenance, and check against archive and prior custom photos before labeling. Candidate sources include [Wikimedia Commons spur gears](https://commons.wikimedia.org/wiki/Category:Spur_gears), [flanges](https://commons.wikimedia.org/wiki/Category:Flanges) and [ball bearings](https://commons.wikimedia.org/wiki/Category:Ball_bearings). Choose photographs, retain file-specific author/license and record external results separately. A complete historical review-sheet inventory or documented capture provenance could also support a new archive eligibility decision.

Archive credit and source checksums appear in screening.json. [Mechanical Parts Detection by abdalrahmangamal](https://universe.roboflow.com/abdalrahmangamal/mechanical-parts-detection-rrbfx) and [0428Parts by new-workspace-jdteu](https://universe.roboflow.com/new-workspace-jdteu/0428parts) use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This report filters and groups archive metadata.
