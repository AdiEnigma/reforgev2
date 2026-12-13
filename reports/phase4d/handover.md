# Phase 4D offline handover

The baseline and frozen cohorts are available locally. No API key, network request or extraction is required. Keep the two original ZIPs in downloads and the existing NTFS hard links in ml/datasets/incoming. Editing either name changes the same underlying file.

| Original ZIP | Incoming hard link |
|---|---|
| `mechanical parts detection.v1i.coco.zip` | `mechanical-v1.zip` |
| `0428parts.v1-part_class12_2022-04-28-10-45pm.coco.zip` | `0428parts-v1.zip` |

Preserve `ml/datasets/incoming/reviews.json` and `duplicates.json` with the archives. Both are local dataset inputs excluded from Git. Reviews map archive digest, COCO member and annotation ID to a category or rejection. Duplicate decisions contain two RGB hashes and a boolean. True merges copies, false keeps related photos in one group. A fresh checkout alone cannot reproduce these visual decisions.

## Validate or reproduce

Use PowerShell at D:\reforge-ai-v2. Run one writer at a time. The first command checks the frozen release without writing. The second also evaluates both checkpoints without replacing the audit.

```powershell
.venv\Scripts\python.exe scripts/prepare_dataset.py --phase4d --validate-only --storage-limit 8000000000
.venv\Scripts\python.exe scripts/prepare_dataset.py --phase4d --validate-only --baseline --storage-limit 8000000000
.venv\Scripts\python.exe -m pytest -q tests/test_phase4d.py tests/test_phase2_inference.py tests/test_phase2_checkpoint.py
```

The original offline publication command below rewrites the generated audit. Preserve the measured report and manual review metadata before making a new release.

```powershell
.venv\Scripts\python.exe scripts/prepare_dataset.py --phase4d --offline --resume --freeze-real --baseline --storage-limit 8000000000
```

In `ml/datasets/phase4d`, use real-train.jsonl, real-validation.jsonl and real-test.jsonl beside the corresponding synthetic manifests. Each real row references the unchanged ZIP member, pixel-space COCO box, label origin and supervision mask. Use `ml.datasets.phase4d.sample` with only its inputs entering the classifier. Unknown is capped at 500 distinct active source images. Multiple boxes may share a photo.

## Review method and outstanding work

Original stems and normalized RGB comparisons caught repeated exports. For renamed copies, candidate pairs came from nearest-neighbor searches on 32 × 32 grayscale thumbnails with RMS distance under 8. Visual review grouped 117 pairs, including one related color variant kept separate. Multiple edges can describe one cluster. Workshop and tray series were grouped conservatively. No serial numbers or physical IDs establish complete identity separation.

Visual review used contact sheets of annotated crops and selected full frames. Larger crops were prioritized, generally one per group and source class, plus additional test gear boxes. Only explicit accepted decisions qualify for evaluation. These are visual judgments, without independent expert adjudication. The review queue overlaps provisional training. Avoid adding it to training as a separate dataset.

The measured release supports a small baseline. Broader Phase 4E readiness remains limited by unverified training labels, mixed media, sparse confirmed spur gears and zero flange recall. Recheck ambiguous gear types, washer versus bearing, and flange versus plate. Review before using provisional labels as ground truth. Preserve both frozen files and use a separate release for any revised evaluation cohort. No training or Phase 4E work was performed.
