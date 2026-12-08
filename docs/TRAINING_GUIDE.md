# Training the mechanical prediction baseline

Use Windows PowerShell in the repository root. The training and inference dependencies are pinned separately from the Phase 1 lock. The setup script targets the existing Python 3.11 environment and checks RTX 5050 support.

```powershell
.\scripts\setup_phase2.ps1
.\.venv\Scripts\python.exe scripts\verify_training_release.py
.\.venv\Scripts\python.exe scripts\train_model.py --smoke-test --resume
.\.venv\Scripts\python.exe scripts\train_model.py --resume
```

The default schedule samples two rotating views of each training component per epoch. An epoch therefore covers 1,670 training views. Four successive full epochs cover the eight views. The validation monitor uses a fixed two-view sample per validation component. The final evaluation uses every view in the selected split. Keep validation and test manifests unchanged when comparing runs.

The warm-up epoch freezes the ImageNet EfficientNet-B0 crop encoder. Joint training uses a lower encoder learning rate. The full-frame convolutional pyramid predicts indexed surface segmentation and object masks. The category heads predict normalized dimensional ratios and count distributions. Feature presence, visibility and keypoint heads also receive masked supervision. The ratio loss matches the four plate holes across permutations. The foreground crop proposal uses RGB and optional supplied paper corners. Calibration lengths enter physical conversion after network prediction.

The default target is 100 total epochs with patience 10 and no wall-clock limit. The first run resumes from the original `ml/checkpoints/last.pt` and writes to `ml/checkpoints/phase2`. After Ctrl+C, rerun the same command to resume from the last committed epoch. Optional `--epochs` and `--patience` flags override the config, so repeat any overrides when resuming. A target change extends the cosine schedule from the restored learning rates.

The trainer saves `last.pt` every epoch, updates `best.pt` and `inference.pt` on validation improvement, and exports `training_history.json` and `training_history.csv` alongside them. Checkpoint selection weights normalized dimensional MAE and foreground IoU more heavily than classification accuracy and also considers validation loss. The original checkpoint and reports retain epoch 19 as recorded, including its time-limited training pass.

```powershell
.\.venv\Scripts\python.exe scripts\train_model.py --resume --epochs 120 --patience 10
.\.venv\Scripts\python.exe scripts\evaluate_model.py --checkpoint ml/checkpoints/phase2/best.pt --split test --output-dir benchmarks/results/phase2-continuation
.\.venv\Scripts\python.exe scripts\predict_component.py --checkpoint ml/checkpoints/phase2/inference.pt --image sample.jpg --output-dir prediction
.\.venv\Scripts\python.exe scripts\predict_component.py --checkpoint ml/checkpoints/phase2/inference.pt --image front.jpg side.jpg --reference-feature outer_diameter --reference-value 50 --reference-unit mm
```

The example commands accept user-supplied images. Use a named diameter only when that feature is identified and measured. Uncalibrated recipes, when feasible, use an explicitly assumed visualization size. A4 corners alone define a map on the paper plane. Absolute object dimensions require compatible physical evidence.
