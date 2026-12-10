"""Generate a reproducible research evaluation report bundle from repository artifacts."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.benchmarking.ablations import get_ablation_suite
from ml.benchmarking.protocols import build_comparative_matrix
from ml.datasets.leakage import check_manifest_splits, check_synthetic_test_isolation
from ml.evaluation.failure_taxonomy import aggregate_failures, classify_specimen_failures
from ml.evaluation.unified import aggregate_specimens, evaluate_specimen
from ml.reporting.report_generator import collect_experiment_metadata, generate_research_report


def _load_synthetic_test_records(repo_root: Path) -> tuple[list[dict], list[dict]]:
    """Convert existing synthetic_test_results/phase4b-hybrid/multi/*/metrics.json into unified records if present."""
    multi_dir = repo_root / "synthetic_test_results" / "phase4b-hybrid" / "multi"
    if not multi_dir.is_dir():
        return [], []
    unified_records = []
    failure_records = []
    for mpath in sorted(multi_dir.glob("*/*/metrics.json")):
        data = json.loads(mpath.read_bytes())
        cid = data.get("component", mpath.parent.name)
        gt_cat = data.get("expected")
        pred_cat = data.get("predicted")
        top3 = dict(data.get("top_3") or [])
        probs = {c: top3.get(c, 0.0) for c in ("spur_gear", "flange", "stepped_shaft", "bracket", "bearing", "plate_with_holes", "unknown")}
        rem = max(0.0, 1.0 - sum(probs.values()))
        if rem > 0:
            probs["unknown"] = probs.get("unknown", 0.0) + rem
        pred = {
            "predicted_category": pred_cat,
            "category_probabilities": probs,
            "scale_status": data.get("scale"),
            "reconstruction_status": (data.get("reconstruction") or {}).get("status"),
        }
        gt = {"category": gt_cat} if gt_cat else {}
        cad_valid = (data.get("reconstruction") or {}).get("cad_solver_success")
        geo = data.get("geometry")
        rec = evaluate_specimen(cid, pred, gt, geometry_metrics=geo, cad_valid=cad_valid)
        # Attach precomputed segmentation/dimension summaries from metrics.json if available
        seg = data.get("segmentation") or {}
        if seg.get("object_iou") is not None:
            rec["metrics"]["object_iou"] = {"value": seg["object_iou"], "status": "VERIFIED", "ground_truth_type": "independent_gt", "unavailable_reason": None}
        if seg.get("semantic_miou") is not None:
            rec["metrics"]["semantic_miou_foreground"] = {"value": seg["semantic_miou"], "status": "VERIFIED", "ground_truth_type": "independent_gt", "unavailable_reason": None}
        dims = data.get("dimension_scores") or {}
        if dims.get("mae") is not None:
            rec["metrics"]["dimension_mae_mm"] = {"value": dims["mae"], "status": "VERIFIED", "ground_truth_type": "independent_gt", "unavailable_reason": None}
        unified_records.append(rec)
        failure_records.extend(
            classify_specimen_failures(cid, pred, gt, object_iou=seg.get("object_iou"), cad_valid=cad_valid)
        )
    return unified_records, failure_records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "benchmarks/reports/latest")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "ml/checkpoints/phase4b-hybrid/best.pt")
    parser.add_argument("--experiment-name", default="reforge_v2_phase4b_audit")
    parser.add_argument("--split", default="test")
    args = parser.parse_args()

    manifest_check = check_manifest_splits(ROOT / "ml/datasets")
    iso_check = check_synthetic_test_isolation(ROOT)
    dataset_integrity = {**manifest_check, "synthetic_test_isolation": iso_check}

    records, failures = _load_synthetic_test_records(ROOT)
    aggregated = aggregate_specimens(records)
    failure_summary = aggregate_failures(failures, len(records))
    comp_matrix = build_comparative_matrix(ROOT)
    ablations = get_ablation_suite()
    meta = collect_experiment_metadata(args.experiment_name, args.split, args.checkpoint)

    report_path = generate_research_report(
        args.output_dir,
        meta,
        dataset_integrity,
        aggregated,
        comp_matrix,
        ablations,
        failure_summary,
    )
    print(f"Generated research report at {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
