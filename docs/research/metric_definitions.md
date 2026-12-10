# Metric Definitions

All 23 metrics are formally specified in [`configs/metrics/registry.json`](../../configs/metrics/registry.json) (`REGISTRY_VERSION = "2.1.0"`) and [`configs/metrics/targets.json`](../../configs/metrics/targets.json) (`ml/evaluation/registry.py`).
Each metric carries orthogonal `implementation_status` (`CODE_VERIFIED` / `NOT_APPLICABLE` / `BLOCKED`) and `evidence_type` (`INDEPENDENT_GROUND_TRUTH`, `INTERNAL_CONSISTENCY_ONLY`, `WALL_CLOCK_RUNTIME`) so B-Rep validity and silhouette self-consistency are never conflated with independent geometric accuracy.
