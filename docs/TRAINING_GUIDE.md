# Training the mechanical prediction baseline

Use Windows PowerShell in the repository root. The training and inference dependencies are pinned separately from the Phase 1 lock. The setup script targets the existing Python 3.11 environment and checks RTX 5050 support.

```powershell
.\scripts\setup_phase2.ps1
.\.venv\Scripts\python.exe scripts\verify_training_release.py
.\.venv\Scripts\python.exe scripts\train_model.py --config configs/training/baseline.yaml --smoke-test
.\.venv\Scripts\python.exe scripts\train_model.py --config configs/training/baseline.yaml --time-limit 2700
.\.venv\Scripts\python.exe scripts\train_model.py --config configs/training/baseline.yaml --resume --time-limit 2700
```

The default schedule samples two rotating views of each training component per epoch. An epoch therefore covers 1,670 training views. Four successive full epochs cover the eight views. The validation monitor uses a fixed two-view sample per validation component. The final evaluation uses every view in the selected split. Keep validation and test manifests unchanged when comparing runs.

The warm-up epoch freezes the ImageNet EfficientNet-B0 crop encoder. Joint training uses a lower encoder learning rate. The full-frame convolutional pyramid predicts indexed surface segmentation and object masks. The category heads predict normalized dimensional ratios and count distributions. Feature presence, visibility and keypoint heads also receive masked supervision. The ratio loss matches the four plate holes across permutations. The foreground crop proposal uses RGB and optional supplied paper corners. Calibration lengths enter physical conversion after network prediction.

The trainer writes atomic checkpoints in `ml/checkpoints`. Resume from `last.pt` with the same architecture, seed and split fingerprint. The deployment checkpoint is `inference.pt`. Select checkpoints on validation before evaluating the frozen test set.

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_model.py --checkpoint ml/checkpoints/best.pt --split test
.\.venv\Scripts\python.exe scripts\predict_component.py --checkpoint ml/checkpoints/inference.pt --image sample.jpg --output-dir prediction
.\.venv\Scripts\python.exe scripts\predict_component.py --checkpoint ml/checkpoints/inference.pt --image front.jpg side.jpg --reference-feature outer_diameter --reference-value 50 --reference-unit mm
```

The example commands accept user-supplied images. Use a named diameter only when that feature is identified and measured. Uncalibrated recipes, when feasible, use an explicitly assumed visualization size. A4 corners alone define a map on the paper plane. Absolute object dimensions require compatible physical evidence.
