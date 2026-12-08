# Phase 4B controlled hybrid fine-tuning

Run the following commands in PowerShell from `D:\reforge-ai-v2`. Fresh training uses only the model weights from `ml/checkpoints/phase2b-lite/best.pt`. Resume restores the last completed epoch, optimizer, schedule, early-stopping state, and RNG states from the separate Phase 4B destination.

## Full training

~~~powershell
.\.venv\Scripts\python.exe scripts\train_model.py --config configs\training\phase4b-hybrid.yaml --no-resume
~~~

## Resume after interruption

~~~powershell
.\.venv\Scripts\python.exe scripts\train_model.py --config configs\training\phase4b-hybrid.yaml --resume
~~~

## Training protocol

Use 384-pixel full frames, 256-pixel crops, batch 16, seed 42, four training workers and two validation workers. Use fused AdamW, weight decay 0.0001, gradient clipping at norm 5, and BF16 when supported. The encoder and head learning rates are one quarter of the Phase 2B-Lite values to limit drift while adapting to the small external overlay. Start at half the target rates, reach 0.0000025 and 0.000025 in epoch two, then cosine-decay to 10% of those rates by epoch 50. Keep the Phase 2B loss weights and balanced stride-two semantic targets.

Each epoch covers all 3,000 frozen components once. The default `abc_fraction` of 0.09 adds 297 component draws. Shuffled rounds cover the overlay before repeating eligible parts. The configured `category_draw_caps` limit added gears and flanges to one draw per component per epoch. Each draw selects two rotating views without repeating an image within an epoch. Requested contributions saturate when the caps or available views are exhausted. Epoch history records actual source and category draws, overlay annotation availability and the number of views contributing to each head.

Select the highest fixed-validation score across completed training epochs. The score is 1.2 times foreground semantic mIoU, minus twice ratio MAE, plus 0.35 times count accuracy, plus 0.25 times object IoU, plus 0.2 times classification accuracy, minus 0.035 times validation loss. Stop after ten consecutive epochs without strict improvement. The 412 validation views are the same four seeded views per component used by Phase 2B-Lite. Compare the selected model with the recorded initialization baseline, including macro F1, per-class recall, unknown rejection and dimension coverage before adopting it.

Physical dimensions use the existing ratio and calibration pipeline. Stored XYZ bounds provide target normalization. Manual surface-chord views supervise the compatible reference ratio when metric geometry and valid millimetre evidence are available. The training-time physical monitor scores routed dimension slots using the predicted chord ratio and public reference length. A4 and multi-view solver results are measured separately by the standalone evaluator. The 20 unclassified additions supervise the object mask only.

## Standalone validation for both checkpoints

~~~powershell
.\.venv\Scripts\python.exe scripts\evaluate_model.py --checkpoint ml\checkpoints\phase2b-lite\best.pt --split validation --solver analytical --cad-per-category 2 --output-dir benchmarks\results\phase4b-hybrid\validation\phase2b
.\.venv\Scripts\python.exe scripts\evaluate_model.py --checkpoint ml\checkpoints\phase4b-hybrid\best.pt --split validation --solver analytical --cad-per-category 2 --output-dir benchmarks\results\phase4b-hybrid\validation\phase4b
.\.venv\Scripts\python.exe scripts\compare_phase4b.py benchmarks\results\phase4b-hybrid\validation\phase2b benchmarks\results\phase4b-hybrid\validation\phase4b --split validation --output benchmarks\results\phase4b-hybrid\validation\comparison.json
~~~

## Expanded frozen-test CAD regression

Run after validation-based checkpoint selection. The evaluator scores all test components for neural and calibrated inference metrics. It attempts calibrated and uncalibrated reconstructions on up to ten preselected components per supported category. Both checkpoint reports include export and reconstruction outcomes. The comparison reports common-slot parameter errors, volumetric IoU on jointly scored cases and IoU across all matched attempts, counting missing outputs as zero in the latter.

~~~powershell
.\.venv\Scripts\python.exe scripts\evaluate_model.py --checkpoint ml\checkpoints\phase2b-lite\best.pt --split test --solver analytical --cad-per-category 10 --output-dir benchmarks\results\phase4b-hybrid\test-expanded\phase2b
.\.venv\Scripts\python.exe scripts\evaluate_model.py --checkpoint ml\checkpoints\phase4b-hybrid\best.pt --split test --solver analytical --cad-per-category 10 --output-dir benchmarks\results\phase4b-hybrid\test-expanded\phase4b
.\.venv\Scripts\python.exe scripts\compare_phase4b.py benchmarks\results\phase4b-hybrid\test-expanded\phase2b benchmarks\results\phase4b-hybrid\test-expanded\phase4b --split test --output benchmarks\results\phase4b-hybrid\test-expanded\comparison.json
~~~

## Package results

~~~powershell
Compress-Archive -Path benchmarks\results\phase4b-hybrid,ml\checkpoints\phase4b-hybrid\training_history.json,ml\checkpoints\phase4b-hybrid\training_history.csv,configs\training\phase4b-hybrid.yaml -DestinationPath phase4b-benchmarks.zip
~~~
