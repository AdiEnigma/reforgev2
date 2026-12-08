# ReForge AI V2

Phase 1 provides CAD components, calibrated multi-view renders and verified supervision for mechanical reverse engineering. Open `benchmarks/results/inspection.html` to inspect examples. Read `docs/PHASE_1_REPORT.md` for the measured release counts and `docs/PHASE_2_HANDOFF.md` for loading instructions.

## Windows environment

Run from the project root in PowerShell. The setup script uses a dedicated Python 3.11 environment and the fully pinned `requirements.txt`. Dependencies and pretrained weights are accounted for separately from dataset storage.

```powershell
.\scripts\setup_phase1.ps1 -SetupOnly
.\.venv\Scripts\python.exe -m pytest -q tests
.\.venv\Scripts\python.exe scripts\prepare_dataset.py --validate-only
```

## Dataset preparation

```powershell
.\.venv\Scripts\python.exe scripts\prepare_dataset.py --tier pilot --resume --workers 3
.\.venv\Scripts\python.exe scripts\prepare_dataset.py --tier sprint --resume --workers 3 --abc
.\.venv\Scripts\python.exe scripts\prepare_dataset.py --tier extended --resume --workers 3 --abc
.\.venv\Scripts\python.exe scripts\prepare_dataset.py --report-only
```

The pilot gate protects larger runs. The three tiers are configured in `configs/tiers.json`. The default output is eight 256-pixel square views. The CLI accepts sample counts, view count, resolution, seed, workers, unknown count, renderer, time limit in seconds and a storage limit in bytes. Generation settings must match the existing release on resume. Time-limited runs can be continued with the same command. The CPU renderer is available on a fresh release via `--renderer cpu`.

For a fresh selective ABC acquisition, add `--abc --abc-members 1360`. This uses the official v00 size and checksum indexes, screens bounded small STEP members and releases the processed archive cache. Source licensing and rejection details remain in `ml/datasets/raw/abc/`. Network access is required for new downloads. The three ABC components in the prepared sprint release are usable offline.

Include `--damage-count 3` on a generation run for a separate chipped-tooth diagnostic subset. High-resolution renders can be regenerated for inspection without creating another dataset.

```powershell
.\.venv\Scripts\python.exe scripts\render_diagnostic.py spur_gear-00000 --view 6 --resolution 768 --output "$env:TEMP\reforge-gear.png"
```

## Evaluate custom component photographs

Place each physical component's views in its own folder under `test_images/<category>/`.

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_custom_images.py --input test_images
```

The [custom image guide](docs/custom_images/README.md) covers calibration, independent reference files, checkpoint comparison, metric denominators and the reproducible STEP smoke test.

