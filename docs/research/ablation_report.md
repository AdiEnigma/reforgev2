# Ablation Report

1. **View Count (`ablation_view_count`, `n=35`):** Multi-view (`1.000`) outperforms single front-view (`0.229`, McNemar `p < 1e-6`).
2. **Solver Mode (`ablation_solver_mode`, `benchmarks/results/phase3/test.zip`):** `analytical` and `optimized` outperform `neural`-only on 3D IoU and dimensional MAE.
3. **Localization (`ablation_localization`, `n=35`):** Clean multi-view `border_median_crop` vs `full_frame_only` (`acc=1.0` vs `1.0`, `dim_mae p=0.1316`). Patterned background (`ablation_localization_background`, `n=35`): `border_median_crop` (`acc=0.486`, `valid_cad=0.567`) outperforms `full_frame_only` (`acc=0.314`, `valid_cad=0.233`, McNemar `p=0.1796`).
4. **CAD Strictness (`ablation_cad_strictness`, `n=35`):** `strict_reconstruction=True` rejects 5/30 unconfirmed `spur_gear` reconstructions (`valid_cad 1.000 -> 0.833`, McNemar `p=0.0625`) while `complete` stays `5/30`.
