"""Compute previously missing registry metrics & Phase 3 solver ablation from saved disk artifacts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import zipfile

import numpy as np
from PIL import Image

from ml.datasets.loader import CLASSES
from ml.evaluation.classification import Classification
from ml.evaluation.engineering import check_geometric_constraints
from ml.evaluation.features import evaluate_feature_detection
from ml.evaluation.localization import bbox_from_mask, bbox_iou
from ml.evaluation.reconstruction import distances, tessellation
from ml.evaluation.segmentation import boundary_metrics

ROOT = Path(__file__).resolve().parents[2]


def _read_json(path: Path) -> Any:
    return json.loads(path.read_bytes()) if path.is_file() else None


def extract_phase3_test_ablation(repo_root: Path = ROOT) -> dict[str, Any]:
    """Extract full-test neural vs analytical vs optimized comparison from benchmarks/results/phase3/test.zip."""
    zpath = repo_root / "benchmarks/results/phase3/test.zip"
    if not zpath.is_file():
        return {"available": False, "reason": "benchmarks/results/phase3/test.zip not found"}
    try:
        with zipfile.ZipFile(zpath) as zf:
            comp = json.loads(zf.read("test/comparison.json"))
            mode_summaries = {}
            for mode in ("neural", "analytical", "optimized"):
                tm = json.loads(zf.read(f"test/{mode}/test_metrics.json"))
                rm = json.loads(zf.read(f"test/{mode}/reconstruction_metrics.json"))
                mode_summaries[mode] = {
                    "components": tm.get("components"),
                    "multi_view_accuracy": (tm.get("multi_view") or {}).get("accuracy"),
                    "multi_view_macro_f1": (tm.get("multi_view") or {}).get("macro_f1"),
                    "param_ratio_mae": ((tm.get("multi_view_parameters") or {}).get("ratios") or {}).get("mae"),
                    "param_physical_mae_mm": ((tm.get("multi_view_parameters") or {}).get("physical_mm") or {}).get("mae"),
                    "cad_calibrated": (rm.get("by_mode") or {}).get("calibrated_multi"),
                }
            return {
                "available": True,
                "source": "benchmarks/results/phase3/test.zip",
                "matched_cad": comp.get("matched_cad"),
                "matched_parameters": comp.get("matched_parameters"),
                "modes": mode_summaries,
            }
    except Exception as exc:
        return {"available": False, "reason": f"Failed reading test.zip: {exc}"}


def _enrich_slice(
    repo_root: Path,
    checkpoint: str,
    scenario: str,
    compute_3d: bool = False,
) -> dict[str, Any]:
    """Compute macro_f1, ECE, AUROC, bbox IoU, boundary IoU, features, constraints, silhouette, and 3D surface metrics."""
    res_dir = repo_root / "synthetic_test_results" / checkpoint / scenario
    syn_dir = repo_root / "synthetic_test"
    if not res_dir.is_dir():
        return {}

    clf = Classification()
    bbox_ious: list[float] = []
    boundary_ious: list[float] = []
    constraint_rates: list[float] = []
    sil_ious: list[float] = []
    feat_f1s: list[float] = []
    hausdorffs: list[float] = []
    norm_cons: list[float] = []
    surf_f1s: list[float] = []
    per_specimen: dict[str, dict[str, Any]] = {}

    cq = None
    if compute_3d:
        try:
            import cadquery as _cq
            cq = _cq
        except Exception:
            cq = None

    for mpath in sorted(res_dir.glob("*/*/metrics.json")):
        mdata = _read_json(mpath)
        if not mdata:
            continue
        cid = mdata.get("component", mpath.parent.name)
        cat = mdata.get("expected")
        spec_dir = syn_dir / cat / cid if cat else None
        pjson = _read_json(mpath.parent / "predictions.json") or {}
        pdata = pjson.get("fused") or pjson
        gt_data = _read_json(spec_dir / "ground_truth.json") if spec_dir else {}
        src_data = _read_json(spec_dir / "source.json") if spec_dir else {}

        # 1. Classification / ECE / AUROC
        if cat in CLASSES and pdata.get("category_probabilities"):
            clf.add(cat, None, pdata)

        # 2. Engineering constraint satisfaction
        recipe = pdata.get("recipe")
        c_rate = None
        if recipe:
            gc = check_geometric_constraints(recipe)
            c_rate = gc.get("constraint_satisfaction_rate")
            if c_rate is not None:
                constraint_rates.append(c_rate)

        # 3. Silhouette self-consistency
        sil_map = (mdata.get("silhouette_self_consistency") or {}).get("iou") or {}
        sil_vals = [float(v) for v in sil_map.values() if v is not None]
        sil_mean = float(np.mean(sil_vals)) if sil_vals else None
        if sil_mean is not None:
            sil_ious.append(sil_mean)

        # 4. Feature-level detection F1 (presence/counts vs GT presence)
        gt_presence = (src_data or {}).get("presence") or {}
        pred_presence = pdata.get("feature_presence") or {}
        f1_val = None
        if gt_presence and cat != "unknown":
            gt_feats = [{"type": k} for k, present in gt_presence.items() if present]
            pred_feats = [{"type": k} for k, score in pred_presence.items() if float(score) >= 0.5]
            if gt_feats or pred_feats:
                fres = evaluate_feature_detection(gt_feats, pred_feats)
                if fres["f1"] is not None:
                    f1_val = fres["f1"]
                    feat_f1s.append(f1_val)

        # 5. BBox IoU & Boundary IoU from saved masks
        spec_bbox_ious: list[float] = []
        spec_bnd_ious: list[float] = []
        if spec_dir and (spec_dir / "masks").is_dir():
            for img_name in mdata.get("images", []):
                gt_mask_p = spec_dir / "masks" / f"{img_name}.object.png"
                pr_mask_p = mpath.parent / f"{img_name}.object_mask.png"
                if gt_mask_p.is_file() and pr_mask_p.is_file():
                    with Image.open(gt_mask_p) as gi:
                        gm = np.asarray(gi) > 0
                    with Image.open(pr_mask_p) as pi:
                        pm = np.asarray(pi) > 0
                    if gm.shape == pm.shape:
                        gb, pb = bbox_from_mask(gm), bbox_from_mask(pm)
                        if gb is not None and pb is not None:
                            biou = bbox_iou(gb, pb)
                            spec_bbox_ious.append(biou)
                            bbox_ious.append(biou)
                        b_iou, _ = boundary_metrics(gm, pm)
                        if b_iou is not None:
                            spec_bnd_ious.append(b_iou)
                            boundary_ious.append(b_iou)

        # 6. 3D Surface metrics (Hausdorff, Normal Consistency, Surface F-score)
        h_dist = n_cons = sf1 = None
        if cq is not None and spec_dir and (mpath.parent / "model.step").is_file() and (spec_dir / "reference.step").is_file():
            try:
                pred_shape = cq.importers.importStep(str(mpath.parent / "model.step")).val()
                ref_shape = cq.importers.importStep(str(spec_dir / "reference.step")).val()
                d3 = distances(tessellation(pred_shape), tessellation(ref_shape), pred_shape.Volume(), ref_shape.Volume(), normalize=True, n=32)
                h_dist = d3.get("hausdorff_distance")
                n_cons = d3.get("normal_consistency")
                sf1 = ((d3.get("surface_fscore") or {}).get("0.02") or {}).get("f1")
                if h_dist is not None:
                    hausdorffs.append(h_dist)
                if n_cons is not None:
                    norm_cons.append(n_cons)
                if sf1 is not None:
                    surf_f1s.append(sf1)
            except Exception:
                pass

        per_specimen[cid] = {
            "category": cat,
            "bbox_iou": float(np.mean(spec_bbox_ious)) if spec_bbox_ious else None,
            "boundary_iou": float(np.mean(spec_bnd_ious)) if spec_bnd_ious else None,
            "constraint_satisfaction_rate": c_rate,
            "silhouette_self_consistency": sil_mean,
            "feature_detection_f1": f1_val,
            "hausdorff_distance": h_dist,
            "normal_consistency": n_cons,
            "surface_fscore": sf1,
        }

    clf_sum = clf.summary() if clf.rows else {}
    clf_rej = clf.rejection() if clf.rows else {}

    def _agg(vals: list[float]) -> dict[str, Any]:
        return {"mean": float(np.mean(vals)) if vals else None, "n": len(vals)}

    return {
        "classification": {
            "macro_f1": clf_sum.get("macro_f1"),
            "classifier_ece": clf_rej.get("classifier_ece"),
            "unknown_auroc": clf_rej.get("auroc"),
            "brier_score": clf_sum.get("brier_score"),
            "negative_log_likelihood": clf_sum.get("negative_log_likelihood"),
            "n": clf_sum.get("n", 0),
        },
        "mean_bbox_iou": _agg(bbox_ious),
        "mean_boundary_iou": _agg(boundary_ious),
        "constraint_satisfaction_rate": _agg(constraint_rates),
        "silhouette_self_consistency": _agg(sil_ious),
        "feature_detection_f1": _agg(feat_f1s),
        "hausdorff_distance": _agg(hausdorffs),
        "normal_consistency": _agg(norm_cons),
        "surface_fscore": _agg(surf_f1s),
        "per_specimen": per_specimen,
    }


def load_or_compute_enrichment(
    repo_root: Path = ROOT,
    cache_path: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Load cached enriched metrics or compute them from saved disk artifacts."""
    cpath = cache_path or (repo_root / "benchmarks/reports/latest/enriched_cache.json")
    if cpath.is_file() and not force:
        return json.loads(cpath.read_bytes())

    slices: dict[str, Any] = {}
    for ck in ("phase4b-hybrid", "phase2b-lite"):
        for sc in ("multi", "single"):
            slices[f"{ck}|{sc}"] = _enrich_slice(repo_root, ck, sc, compute_3d=(sc == "multi"))

    payload = {
        "slices": slices,
        "phase3_test_ablation": extract_phase3_test_ablation(repo_root),
    }
    cpath.parent.mkdir(parents=True, exist_ok=True)
    cpath.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
