# Validation & Test Integrity Report

- **Validation vs. Test Separation:** Training/validation learning curves (`ml/checkpoints/phase4b-hybrid/training_history.json`, 34 epochs, best checkpoint epoch 24) are strictly separated from the frozen `test` split (`n=112`) and `synthetic_test` (`n=35`).
- **Historical vs. Verified vs. Improved Results:**
  - **Historical Baseline (`phase2b-lite`):** Saved CSVs in `synthetic_test_results/comparison.csv`; checkpoint absent/gitignored on disk.
  - **Verified Baseline (`phase4b-hybrid` pre-improvement, `benchmarks/results/baselines/verified_baseline_phase4b.json`):** Clean multi-view `acc=1.000`, `dim_mae=2.597 mm`, `valid_cad=1.000`; Patterned background `acc=0.4857`, `valid_cad=0.5667`.
  - **Improved ReForge (`benchmarks/results/improved/improved_phase4b.json`):** Clean multi-view `acc=1.000`, `dim_mae=2.597 mm`, `valid_cad=1.000` (zero regression); Patterned background `acc=0.5429` (`+5.71 pp`, McNemar `p=0.727`), `valid_cad=0.8000` (`+23.33 pp`, McNemar `p=0.0156`).
- **Real-World Gap:** `test_images/` (`n=2`, `bearing_01` and `gear_01`) is diagnostic only; >=30 calibrated real-world specimens are required for generalization claims.
