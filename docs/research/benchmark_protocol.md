# Benchmark Protocol

- **Track A (Geometric Reconstruction):** 3D Volumetric IoU ($64^3$ voxel), Chamfer Distance (4,096 area-weighted pts), Hausdorff Distance, Normal Consistency, Surface F-score (`@0.02` normalized / `@1.0 mm` physical). Canonical +Z frame for ReForge; pre/post Kabsch rigid alignment (`align_point_clouds_rigid`) required for external mesh baselines.
- **Track B (Dimensional Accuracy):** MAE, RMSE, MAPE, sMAPE, p95, coverage, missing_rate, exact count accuracy (calibration anchors excluded from independent errors).
- **Track C (Engineering CAD):** Feature detection F1, B-Rep validity (`isValid`, positive volume, solid count, interior probes, STEP re-import `rel_tol=1e-5`), CAD completeness (`complete` vs `approximate` vs `exterior_only`), mathematical constraint satisfaction (`constraint_satisfaction_rate`).
- **Leakage Controls:** Component-level frozen splits (`train=835`, `validation=103`, `test=112`); `synthetic_test` (`n=35`) isolated from all training manifests (`ml/datasets/leakage.py`).
