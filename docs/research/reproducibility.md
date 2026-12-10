# Reproducibility Guide

- **Environment:** Python `3.11.18` in `.venv` (`requirements-phase2.txt` constrained by `requirements.txt`), `torch==2.10.0+cu128`, `cadquery==2.8.0`, `vtk==9.6.2`.
- **Verify Integrity & Tests:** `.\.venv\Scripts\python.exe -m pytest -q tests/test_phase1_integrity.py tests/test_metrics_phase2.py tests/test_metrics_phase3.py tests/test_phase3.py tests/test_phase2_inference.py tests/test_phase4c.py tests/test_benchmarking_phase4.py tests/test_statistics_phase5.py tests/test_reporting_phase6.py tests/test_dashboard_phase6.py tests/test_ablations_execution.py tests/test_pipeline_improvements.py`
- **Rebuild Dashboard & Exports:** `.\.venv\Scripts\python.exe scripts/build_dashboard.py` -> outputs `benchmarks/reports/latest/dashboard.html`, `figures/`, and `downloads/` (PDF, CSV, JSON).
- **Blockers:** `ml/datasets/processed/` and `ml/checkpoints/phase2b-lite/` are gitignored and absent; external Group 2 baseline packages (`tsr`, `instantmesh`, `point_e`, `dust3r`) are not installed.
