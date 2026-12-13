# Phase 4F.2 — Manual training ready

Implemented and verified configuration only. No pilot/full training epochs or frozen-test evaluation ran. Hyperparameters, architecture, training pools, cached SAM/depth outputs and frozen splits remain unchanged. This handover supersedes Phase 4F.1's statement that resume is unavailable.

## Behavior

- Entry point remains `python -m ml.training.phase4f`; runtime logic is in `ml/training/phase4f_run.py`.
- Phase 2B Lite initialization, EfficientNet-B0, four-class head, AdamW, 3e-5 existing/backbone learning rate, 3e-4 classification learning rate, batch 8, mixed precision, 40 total epochs and patience 8 are unchanged. Synthetic engineering losses, real target masking, class weight 0.35 for provisional labels and mask weight 0.25 for unflagged provisional masks are preserved. SAM2/Depth Anything are never loaded for training.
- Balanced sampling stays at **1,552 samples / 194 batches per epoch** at batch 8: 776 real, 776 synthetic; 388 draws per class. There are 1,455 distinct objects/components and 97 repeated draws; no object exceeds two draws. Startup reports these counts and all eight domain/class cells for every epoch. Larger pools remain undersampled rather than extending epochs through minority repetition.
- Validation uses 77 real objects and all 824 existing views of 103 synthetic validation components: **901 samples / 113 batches** at batch 8. Selection uses only real validation macro F1. The frozen test set is not evaluated.
- Terminal progress includes batch progress/ETA and epoch estimates, train/validation loss, real/synthetic accuracy, recall in class order (spur_gear/flange/bearing/unknown), macro F1, synthetic engineering ratio MAE/count accuracy/object IoU, peak CUDA allocated/reserved MiB, best epoch and stopping counter. Unavailable measurements show `n/a`; real class metrics include provisional labels when reporting training accuracy.
- Each completed epoch atomically commits `last.pt`, updates `best.pt` on strictly improved real F1, and writes `training_history.json`/`.csv`. Checkpoints contain model, optimizer moments, scaler, RNG states, epoch, best epoch, stopping counter, history, vocabularies and train/validation release hashes. A saved initialization supports recovery if epoch one fails. A single writer lock protects the destination; existing runs require `--resume`; legacy checkpoint directories are protected.
- Resume restores the last completed epoch and restarts any incomplete epoch. The epoch limit is total, not additional. Configuration/release mismatches are rejected; batch size, worker count and total epochs may differ. Interrupted metrics/best-checkpoint publication is repaired from the committed last checkpoint.
- Non-finite losses or gradients stop before an optimizer update/checkpoint publication. CUDA OOM and Ctrl+C stop without saving partial-epoch weights. The prior committed checkpoint remains recoverable. An intentional batch-size change alters batching and the subsequent optimization trajectory; it does not alter samples per epoch.

## Verification

**18 distinct focused cases passed, 0 failed, 0 skipped.** The combined focused run passed 17 cases; the added interrupted-publication recovery test and eight other non-CUDA runtime cases subsequently passed. Two older forward/backward cases were deselected to avoid repeating the new CUDA smoke.

Covered quality/mapping/masking and sampler caps, Windows two-worker loading, frozen split integrity, metric denominators and engineering masks, validation without backward, early stopping/ties, AdamW/scaler/RNG round-trip, equivalent next optimizer step after resume, config/release rejection, non-finite loss/gradient protection, interrupted publication recovery, and results CLI execution. CLI help and compilation succeeded.

One mixed-domain batch-eight CUDA training step and one fixture validation forward pass exercised the updated runtime. **Measured peak: 841.0 MiB allocated / 1,112.0 MiB reserved** by PyTorch. These exclude driver and other processes. Sustained training usage/timing remain unmeasured; the prior **2–4 GiB total VRAM allowance is an estimate**. No new production training checkpoint was created during verification; checkpoint tests used temporary directories.

## PowerShell commands

Run from the project root. Start the full run manually:

```powershell
Set-Location D:\reforge-ai-v2
.venv\Scripts\python.exe -m ml.training.phase4f --config configs/training/phase4f.yaml --device cuda --epochs 40 --output-dir ml/checkpoints/phase4f
```

Resume after interruption:

```powershell
.venv\Scripts\python.exe -m ml.training.phase4f --config configs/training/phase4f.yaml --device cuda --epochs 40 --output-dir ml/checkpoints/phase4f --resume
```

Recover from OOM using batch 4 (388 training batches, same 1,552 samples per epoch):

```powershell
.venv\Scripts\python.exe -m ml.training.phase4f --config configs/training/phase4f.yaml --device cuda --epochs 40 --output-dir ml/checkpoints/phase4f --resume --batch-size 4
```

Continue specifying `--batch-size 4` on later resumes to retain that override. For a fresh lower-memory run, use `--batch-size 4` without `--resume` and a fresh output directory.

Read saved results without loading datasets or running inference:

```powershell
.venv\Scripts\python.exe -m ml.training.phase4f --output-dir ml/checkpoints/phase4f --results
```

The summary reads committed `last.pt` and prints completed epochs, best epoch/F1, stopping counter and latest metrics. JSON/CSV history files are also available in the output directory. Resume/summary interfaces were verified using temporary fixture checkpoints; the production training commands were not launched.
