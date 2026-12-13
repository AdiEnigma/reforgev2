# Phase 4F.1 — Training preparation

Prepared only; no pilot or full training started. Reused the frozen Phase 4D manifests, existing synthetic renders/source archives and default Small Phase 4E crop/mask bundles. No downloads, dataset regeneration, dependency changes or CAD/SAM2/Depth Anything edits.

## Usable training data

Counts below are measured from the existing training manifests and cache metadata. Synthetic components each have eight existing views. Real units are annotated objects, not independent photographs.

| Category | Synthetic components | Synthetic views | Real RGB crops | Verified real | Provisional real | Real masks excluded |
|---|---:|---:|---:|---:|---:|---:|
| spur_gear | 490 | 3,920 | 97 | 97 | 0 | 31 |
| flange | 419 | 3,352 | 549 | 1 | 548 | 101 |
| bearing | 320 | 2,560 | 1,188 | 0 | 1,188 | 379 |
| unknown | 1,768 | 14,144 | 1,901 | 0 | 1,901 | 268 |
| **Total** | **2,997** | **23,976** | **3,735** | **98** | **3,637** | **779** |

All accepted training RGB samples remain usable; one empty-mask object uses its existing source-image box crop because no cached crop exists. The 779 flagged training masks receive zero mask weight while retaining RGB classification. The remaining 2,956 real masks are provisional and receive weight 0.25, not ground-truth status. Verified classification weight is 1.0; provisional weight is 0.35. Contributions are divided by available example count so these weights actually reduce supervision.

No additional active-manifest class exclusions were necessary. Invalid categories, missing classification availability, ambiguous or rejected labels receive zero classification eligibility. The frozen review pool leaves **9,942 train objects outside supervised training**, including **5,130 ambiguous labels** and 4,812 other review-only objects; these were already outside the accepted release. The prior audit records 5,924 ambiguous and 674 rejected/filtered objects across the source inventory; these global counts are not additional train exclusions. Provisional accepted objects also occur in review.jsonl and must not be counted twice.

## Loader and model

Implementation: `ml/training/phase4f.py`; configuration: `configs/training/phase4f.yaml`.

Each epoch draws **1,552 samples**, exactly 776 real and 776 synthetic. Every domain/category cell contributes 194 draws: **388 per category (25%)**, or 12.5% per cell. The quota is limited by 97 real gears × two draws. Each real gear repeats twice; other current cells sample without replacement. Every object/component has a hard cap of two draws per epoch, with distinct synthetic views. Pools and view choices shuffle deterministically each epoch. This deliberately undersamples larger pools rather than heavily repeating gears; an epoch is not a full dataset traversal.

Synthetic feature, count, semantic, observation and dimension-ratio supervision reuses the existing adapter and losses for the three engineering classes. Collapsed unknown categories receive classification/object supervision. Real feature, subtype, dimension, count and semantic targets are unavailable and masked out. Only RGB and existing calibration evidence enter the forward call. Real crops use synchronized mask flips, mild brightness changes, noise and occasional blur; synthetic augmentation reuses the existing lightweight implementation. Validation has no augmentation or balanced resampling.

EfficientNet-B0 and compatible engineering heads initialize strictly from Phase 2B Lite `inference.pt`. A fresh four-output classification head uses `spur_gear, flange, bearing, unknown`. Engineering experts retain the seven-class legacy order; a separate target mapping prevents bearing/unknown index errors. New checkpoints record both vocabularies and require this training path, rather than the legacy seven-class checkpoint loader. Both legacy inference checkpoint SHA-256 values match Phase 4D; their files are unchanged and their output directories are protected.

AdamW uses 3e-5 for the backbone/existing heads and 3e-4 for the new classification head, weight decay 1e-4, batch 8, 384-pixel full images and 256-pixel encoder crops. CUDA mixed precision uses BF16 when supported, with FP16/gradient scaling fallback. Maximum 40 epochs; early stopping patience 8. Best checkpoint selection uses argmax **real validation macro F1 over all four classes** on all 77 frozen real validation objects. No test selection or threshold tuning occurs. SAM2 and Depth Anything are absent from the optimizer and training process; only cached results are read. No depth supervision is introduced.

All six train/validation/test manifest hashes match the frozen audit. Real test objects (75) and synthetic validation/test components (103/112) remain unchanged. Existing provenance and attribution stay alongside the source geometry/images.

## Verification and memory

**37 passed, 0 failed, 0 skipped**:

- `tests/test_phase4f.py`: 10 passed, covering quality policy, class/expert mapping, balanced sampling/caps, real target masking, synthetic feature supervision, flagged-mask RGB retention, empty-mask source fallback, Windows two-worker loading, split hashes, macro F1, and CPU/CUDA forward/backward plus AdamW steps.
- `tests/test_phase4d.py tests/test_phase2_adapter.py tests/test_phase2_checkpoint.py tests/test_phase4e.py`: 27 passed. CLI `--help` also succeeded.

**Measured:** the CUDA BF16 batch-eight mixed-domain smoke step peaked at **841.0 MiB allocated / 1,112.0 MiB reserved** by PyTorch, including optimizer initialization. This is a short smoke measurement, excludes driver/other-process usage, and is not an epoch measurement. No training epochs ran.

**Estimated:** budget approximately **2–4 GiB total GPU memory** for training at this configuration, allowing for driver/context, allocator workspace and batch variation. This is an engineering allowance, not measured total VRAM. The configuration fits the intended RTX 5050 8 GB envelope in the smoke test; sustained pilot usage and epoch timing remain unmeasured. SAM/depth weights need no concurrent GPU allocation.

## Exact PowerShell commands

Run the three-epoch pilot later in a fresh directory:

```powershell
Set-Location D:\reforge-ai-v2
.venv\Scripts\python.exe -m ml.training.phase4f --config configs/training/phase4f.yaml --device cuda --epochs 3 --output-dir ml/checkpoints/phase4f-pilot
```

Start the full run separately from the default Phase 2B Lite initialization:

```powershell
Set-Location D:\reforge-ai-v2
.venv\Scripts\python.exe -m ml.training.phase4f --config configs/training/phase4f.yaml --device cuda --epochs 40 --output-dir ml/checkpoints/phase4f
```

These commands write best.pt/last.pt and validation history, use a single training writer lock, and refuse an existing last.pt. Automatic resume is not implemented. Review pilot validation and sustained memory before launching the full run. Phase 4F.1 stops here.
