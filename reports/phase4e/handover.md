# Phase 4E handover

Use Windows PowerShell at `D:\reforge-ai-v2`. The existing Python 3.11 environment and model files are ready. These commands perform inference or validation only.

## Run the pipeline

The included images below are examples from the frozen evaluation. Custom inference does not read their labels or boxes. The first command runs a single image. The second reproduces the three-image smoke run. Pass a directory to recurse over JPEG, PNG and WebP files. Keep the output separate from inputs.

```powershell
Set-Location D:\reforge-ai-v2
.venv\Scripts\python.exe scripts/evaluate_custom_images.py --phase4e --input reports/phase4e/visuals/bearing-24/original.png --device cuda --size small --depth --compare-legacy --output-dir test_results/single
.venv\Scripts\python.exe scripts/evaluate_custom_images.py --phase4e --input reports/phase4e/visuals/spur_gear-0/original.png reports/phase4e/visuals/flange-7/original.png reports/phase4e/visuals/bearing-24/original.png --depth --compare-legacy --output-dir test_results/phase4e-smoke
.venv\Scripts\python.exe scripts/evaluate_custom_images.py --phase4e --input test_images --device cuda --model phase2b-lite --resolution 384 --occupancy 0.85 --grid 5 --output-dir test_results/folder
.venv\Scripts\python.exe scripts/evaluate_custom_images.py --phase4e --input reports/phase4e/visuals/flange-7/original.png --no-sam --device cpu --output-dir test_results/legacy
```

Default SAM is Small. `--tiny-fallback` allows a CUDA allocation failure during SAM to trigger Tiny. `--size tiny` selects it directly for constrained devices. Keep Small for comparison. Without Tiny the model runner retries allocation failures on CPU. For a CPU-only run set `--device cpu`. Depth is off unless requested. The depth input target defaults to 518 with aspect-aware multiples of 14. SAM uses its fixed 1024 encoder geometry. The configurable crop output size is independent of the two EfficientNet resolutions.

With no override, inference reads the selected SAM policy in benchmark.json. `--variant B` requests ordinary crops and `--variant C` neutral backgrounds. The 0.85 occupancy translates to about 8.8% padding on either side of the longest dimension. Each 2 × 3 pixel-center transform maps source to crop. Use cv2.invertAffineTransform for the inverse. Original masks and geometry remain in source pixels. Depth PNGs are relative displays. No A4 sheet or dimensions are required.

Each image receives a separate folder. Inspect predictions.json, localization.png, features.png, the masks, crops and optional depth images. Multiple similarly ranked regions trigger an ambiguous scene decision. The per-region list remains available. An image with no reliable region yields unknown. Raw neural head values are hypotheses. Use the geometry fields for observation status, provenance and missing evidence.

## Dataset and evaluation

```powershell
.venv\Scripts\python.exe scripts/prepare_dataset.py --phase4e --resume --device cuda --size small --storage-limit 8000000000
.venv\Scripts\python.exe -m ml.vision4e.review
.venv\Scripts\python.exe -m pytest -q tests/test_phase4e.py tests/test_phase4d.py tests/test_phase2_inference.py tests/test_phase2_checkpoint.py tests/test_phase3.py
.venv\Scripts\python.exe -u scripts/evaluate_custom_images.py --phase4e --benchmark --depth
```

The first command uses the existing writer lock. Keep the Phase 4D manifests, incoming ZIP hard links and dataset_audit.json. The loader verifies the release digests. Each source image has one atomic ZIP in `ml/datasets/phase4e` with metadata, full-size provisional masks and paired crops. Reuse checks the ZIP CRC and object IDs. A rerun reused all 1,542 bundles. The optional `--depth --depth-size 518` preparation mode creates a separate cache with relative 16-bit PNGs. The default run saved no depth arrays. Use `--limit 10` for a short new cache run. Always count any additional caches against the cap.

The review command checks the default Small cache and regenerates two contact sheets. The benchmark always includes depth and both classifiers. It writes the validation policy before scoring the frozen test data. A rerun replaces the generated benchmark and example outputs. Preserve the initial report before running another configuration. Avoid tuning on the reported test results.

## Environment and model files

The active installation needs no further setup. For recovery with uv available, use the existing environment and the pinned dependency file.

```powershell
uv pip install --python .venv\Scripts\python.exe -r requirements-phase4e.txt
uv pip check --python .venv\Scripts\python.exe
.venv\Scripts\python.exe -m ml.vision4e.weights
```

* [Facebook SAM2.1 Hiera Small](https://huggingface.co/facebook/sam2.1-hiera-small/tree/ee5bba1d82bb8749febdf90f45e84b687142ba03) lives under `ml/pretrained/phase4e/small`.
* [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/tree/5426e4f0f36572d16453bbda7a8389317b1bef99) lives under `ml/pretrained/phase4e/depth`.

Each directory holds model.safetensors, config.json and preprocessor_config.json. The loader verifies the published weight SHA-256 values. Tiny resolves its own official revision only if requested. Existing checkpoints remain at `ml/checkpoints/phase2b-lite/inference.pt` and `ml/checkpoints/phase4b-hybrid/inference.pt`.

## Phase 4F readiness

The inputs and reproducible baseline are available. Do not treat SAM labels or unreviewed class labels as ground truth. Review the flagged masks, gauge extra detections against exhaustively labeled scenes, improve flange versus bearing discrimination, and verify more gear subtypes and bearing widths. Obtain independent real masks and feature labels for geometric validation. Maintain train-only fitting and keep evaluation decisions frozen. No training or CAD generation was started.
