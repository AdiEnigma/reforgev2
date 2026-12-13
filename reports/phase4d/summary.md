# Phase 4D · Offline release and baseline

Both local COCO exports were processed. Real validation and test manifests are frozen. No network access, training, checkpoint changes or Phase 4E work occurred during this continuation. The real baseline is ready for comparison. The data still needs review before it can support a fully verified training set.

## Real classification results

Each checkpoint received the same 75 reviewed object crops from 74 test images. The reader used the original COCO boxes and supplied no calibration. Scores measure classification given an object location. They do not measure full-scene detection or CAD reconstruction.

| Checkpoint | Correct | Real accuracy | Spur gear | Flange | Bearing | Unknown | Synthetic accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Phase 2B Lite | 44/75 | 58.67% | 3/7 | 0/18 | 22/22 | 19/28 | 108/112 · 96.43% |
| Phase 4B Hybrid | 43/75 | 57.33% | 3/7 | 0/18 | 20/22 | 20/28 | 110/112 · 98.21% |

**Neither checkpoint recognized a flange.** The one-object accuracy difference is too small to establish superiority. Seven gear boxes came from six photos. Treat the scores as a lightweight baseline on a visually selected sample. Both legacy heads retained their indices and rejection thresholds (0.95 and 0.60). Unsupported winners route to unknown. The future four-class configuration remains inactive.

## Active real manifests

| Category | Source images | Visually reviewed images | Training boxes | Validation boxes | Test boxes |
|---|---:|---:|---:|---:|---:|
| Spur gear | 112 | 112 | 97 | 9 | 7 |
| Flange | 367 | 34 | 549 | 15 | 18 |
| Bearing | 588 | 48 | 1,188 | 26 | 22 |
| Unknown | 500 | 55 | 1,901 | 27 | 28 |
| Unique images or total boxes | 1,542 | 249 | 3,735 | 77 | 75 |

Classes can share a source image. The release contains 3,887 object records, including 250 visually accepted boxes and 3,637 provisional training boxes. Product listings, illustrations, renders and real photographs occur in these exports. The source-image column cannot be interpreted as confirmed real photographs. Visual screening cannot establish camera provenance or guarantee physical identity. No category has 500 independently verified photographs.

Source groups were assigned deterministically toward 80/10/10. The remaining candidate groups numbered 2,564/316/328 after review and filtering. Only reviewed labels entered evaluation, leaving 1,391/77/74 active images. No group, pixel hash, member or object ID crossed active partitions. Boxes in the original pixel coordinates remain available for future segmentation. Real samples disable engineering feature, dimension, depth and segmentation supervision.

## Inputs and cleaning

| Local v1 COCO ZIP | Images counted | Boxes | Export resolution |
|---|---:|---:|---:|
| [Mechanical Parts Detection](https://universe.roboflow.com/abdalrahmangamal/mechanical-parts-detection-rrbfx) by abdalrahmangamal | 5,914 | 24,049 | 640 × 640 |
| [0428Parts](https://universe.roboflow.com/new-workspace-jdteu/0428parts) by new-workspace-jdteu | 3,665 | 13,755 | 416 × 416 |

Both bundled READMEs specify [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), auto-orientation, stretched resizing and no augmentation. The 0428Parts README says 3,711 images. Its ZIP and COCO tables both contain 3,665. Retain author, project and license links and disclose grouping, filtering, crops and relabeling.

All 3,665 lower-resolution images matched higher-resolution originals. The manifests reference the 640-pixel versions and record matching aliases. One source image had no eligible boxes. The pipeline removed 197 exact and 5,197 near-duplicate images including 78 additional renamed copies confirmed by visual comparison. Of 37,804 boxes, 20,677 were duplicate records, 674 were filtered and 16,453 remained for consideration. No corrupt annotated images or invalid boxes were detected.

The review queue contains 16,203 unverified boxes, including the provisional training subset. Of these, 5,924 are unresolved, including 2,522 generic gear boxes. Clear bevel, helical and worm gears and selected drawings were excluded. Unresolved conflicts and ambiguous gear types remain outside active data. Large transformations, reused products and unmarked related scenes may escape grouping.

## Synthetic data and storage

Retained 3,212 synthetic components and 25,696 verified views in place. Spur gear, flange, bearing and unknown account for 520, 448, 351 and 1,893 components respectively. Original train/validation/test counts remain 2,997/103/112. The base and Phase 2B extension were reused without regenerating data. ABC overlays are excluded.

Logical dataset size was 1,580,108,849 bytes. Estimated allocated storage was 1,876,180,992 bytes, peaking at a conservative 1,890,009,088 of 8,000,000,000 bytes including temporary review files. Local ZIP hard links avoid physical copies.

## Verification and changes

17 focused tests passed, 0 failed. Checks covered checkpoint compatibility, category routing, COCO boxes, task masks, grouping, storage, freeze protection and resolution changes. The offline continuation updated `ml/preprocessing/phase4d.py`, `ml/preprocessing/release4d.py`, `tests/test_phase4d.py`, local manifests and these reports. Prior scope, loader and inference changes remain in place.

See [the audit](dataset_audit.json) for measurements and [the handover](handover.md) for commands and remaining limits.

Offline validate-only passed. Recomputed manifest contents, split distributions, real counts and storage matched the published release.
