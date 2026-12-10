"""Single-factor ablation study specifications and execution runners."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from typing import Any

from ml.datasets.loader import CLASSES
from ml.evaluation.custom_metrics import (
    comparisons,
    error_summary,
    geometry,
    read_json,
    segmentation,
)
from ml.evaluation.statistics import descriptive_stats, holm_bonferroni, mcnemar_test, paired_comparison
from ml.inference.cad_export import export_prediction
from ml.inference.predictor import Predictor

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class AblationSpec:
    ablation_id: str
    title: str
    research_question: str
    hypothesis: str
    independent_variable: str
    levels: tuple[str, ...]
    controlled_variables: tuple[str, ...]
    dataset: str
    metrics: tuple[str, ...]
    expected_interpretation: str


ABLATION_SUITE: tuple[AblationSpec, ...] = (
    AblationSpec(
        ablation_id="ablation_view_count",
        title="Number of Input Views",
        research_question="How much does multi-view fusion improve classification, segmentation, and 3D CAD reconstruction over single-view input?",
        hypothesis="Multi-view fusion resolves side-profile ambiguities (e.g., bearings/gears) and reduces dimensional variance.",
        independent_variable="view_count",
        levels=("1_front", "2_orthogonal", "4_views", "8_all"),
        controlled_variables=("checkpoint", "solver_mode", "resolution", "calibration_mode"),
        dataset="frozen_test_and_synthetic_test",
        metrics=("accuracy", "macro_f1", "dimension_mae_mm", "normalized_volumetric_iou", "valid_cad_rate"),
        expected_interpretation="Monotonic accuracy and completeness gains from 1 to 4+ views.",
    ),
    AblationSpec(
        ablation_id="ablation_solver_mode",
        title="Neural vs. Analytical vs. Optimized Solver",
        research_question="What is the isolated contribution of analytical contour/edge extraction and bounded least-squares optimization over raw neural regression?",
        hypothesis="Analytical+optimized refinement lowers dimensional MAE and improves feature completeness when silhouettes are clean.",
        independent_variable="solver_mode",
        levels=("neural", "analytical", "optimized"),
        controlled_variables=("checkpoint", "view_count", "resolution", "calibration_mode"),
        dataset="frozen_test",
        metrics=("dimension_mae_mm", "count_exact_accuracy", "physical_volumetric_iou", "valid_cad_rate", "total_seconds"),
        expected_interpretation="Quantifies accuracy vs. runtime trade-off of analytical & least-squares refinement.",
    ),
    AblationSpec(
        ablation_id="ablation_localization",
        title="Foreground Localization / Cropping Strategy",
        research_question="To what extent does the border-median cropper degrade recognition and object IoU under cluttered or small-object conditions?",
        hypothesis="Full-frame or learned/contour localization avoids background-induced crop drift.",
        independent_variable="localization_mode",
        levels=("full_frame_only", "border_median_crop", "gt_oracle_crop_upper_bound"),
        controlled_variables=("checkpoint", "solver_mode", "view_count"),
        dataset="synthetic_test_perturbations",
        metrics=("accuracy", "object_iou", "semantic_miou_foreground"),
        expected_interpretation="Oracle crop isolates localization error from downstream head capacity.",
    ),
    AblationSpec(
        ablation_id="ablation_calibration",
        title="Calibration Mode (Uncalibrated vs. A4 vs. Manual)",
        research_question="How reliably do A4 homography and manual reference chords recover physical scale compared to uncalibrated nominal CAD?",
        hypothesis="Manual/coplanar A4 recovers physical mm scale within 1-2 mm when reference is visible and uncropped.",
        independent_variable="calibration_mode",
        levels=("uncalibrated", "a4", "manual"),
        controlled_variables=("checkpoint", "solver_mode", "view_count"),
        dataset="frozen_test",
        metrics=("dimension_mae_mm", "physical_volumetric_iou", "physical_chamfer_mm"),
        expected_interpretation="Demonstrates necessity of physical calibration for metric CAD accuracy.",
    ),
    AblationSpec(
        ablation_id="ablation_cad_strictness",
        title="CAD Validation & Reconstruction Strictness",
        research_question="How do strict geometric completeness checks affect valid STEP rate vs. feature completeness?",
        hypothesis="Strict reconstruction rejects incomplete fallback cylinders, lowering valid_cad_rate while raising precision of complete CAD.",
        independent_variable="strict_reconstruction",
        levels=("approximate_allowed", "strict_reconstruction"),
        controlled_variables=("checkpoint", "solver_mode", "view_count"),
        dataset="frozen_test",
        metrics=("valid_cad_rate", "complete_rate", "exterior_only_rate"),
        expected_interpretation="Separates structural STEP exportability from engineering completeness.",
    ),
)


def get_ablation_suite() -> list[dict[str, Any]]:
    return [asdict(a) for a in ABLATION_SUITE]


IMAGE_FORMATS = {".jpg", ".jpeg", ".png", ".webp"}


def discover_specimen_jobs(dataset_dir: Path) -> list[tuple[str, Path, list[Path]]]:
    """Discover (expected_category, folder, sorted_images) deterministically."""
    jobs: list[tuple[str, Path, list[Path]]] = []
    for cat in CLASSES:
        cat_dir = dataset_dir / cat
        if not cat_dir.is_dir():
            continue
        for folder in sorted(cat_dir.iterdir()):
            if not folder.is_dir():
                continue
            imgs = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_FORMATS)
            if imgs:
                jobs.append((cat, folder, imgs))
    return jobs


def _load_predictor(checkpoint_path: Path, device: str, strict_reconstruction: bool) -> tuple[Predictor, str]:
    try:
        model = Predictor.from_checkpoint(checkpoint_path, device)
        actual_device = device
    except Exception:
        if device != "cpu":
            model = Predictor.from_checkpoint(checkpoint_path, "cpu")
            actual_device = "cpu"
        else:
            raise
    model.solver_mode = "analytical"
    model.strict_reconstruction = strict_reconstruction
    return model, actual_device


def evaluate_condition(
    jobs: list[tuple[str, Path, list[Path]]],
    model: Predictor,
    condition_name: str,
    *,
    full_frame_only: bool = False,
) -> dict[str, Any]:
    """Run one controlled experimental condition across all specimens without skipping failures."""
    records: list[dict[str, Any]] = []
    for expected_cat, folder, images in jobs:
        t0 = time.perf_counter()
        row: dict[str, Any] = {
            "condition": condition_name,
            "component": folder.name,
            "expected": expected_cat,
            "view_count": len(images),
            "predicted": None,
            "correct": False,
            "object_iou": None,
            "semantic_miou": None,
            "dimension_mae_mm": None,
            "normalized_volumetric_iou": None,
            "valid_cad": False,
            "reconstruction_status": "insufficient_evidence",
            "runtime_s": None,
            "error": None,
        }
        try:
            cal_path = folder / "calibration.json"
            cal = None
            if cal_path.is_file():
                cdata = read_json(cal_path)
                if isinstance(cdata, dict) and "views" in cdata:
                    cal = [cdata["views"].get(p.name, {}) for p in images]
            views = model.predict_views(images, cal, full_frame_only=full_frame_only)
            fused = model.fuse(views)
            pred_cat = fused["predicted_category"]
            row["predicted"] = pred_cat
            row["correct"] = pred_cat == expected_cat
            row["reconstruction_status"] = fused.get("reconstruction_status", "insufficient_evidence")

            seg = segmentation(images, views)
            row["object_iou"] = seg.get("object_iou")
            row["semantic_miou"] = seg.get("semantic_miou")

            gt_path = folder / "ground_truth.json"
            if gt_path.is_file():
                gt = read_json(gt_path)
                excluded = {s.get("feature") for s in fused.get("scale_observations", []) if s.get("scale_mm") is not None}
                dims = comparisons(gt.get("dimensions_mm", {}), fused.get("physical_parameters", {}), excluded)
                if expected_cat != pred_cat:
                    for d in dims:
                        if d["actual"] is not None and d["predicted"] is not None:
                            d["absolute_error"] = None
                dsumm = error_summary(dims)
                row["dimension_mae_mm"] = dsumm.get("mae")

            shape = None
            if fused.get("recipe"):
                with TemporaryDirectory() as tmp:
                    try:
                        shape = export_prediction(fused, Path(tmp) / "model.step")
                        row["valid_cad"] = True
                        row["reconstruction_status"] = fused.get("reconstruction_status", row["reconstruction_status"])
                    except Exception as exc:
                        row["valid_cad"] = False
                        row["error"] = f"CAD export: {type(exc).__name__}: {exc}"

            geo = geometry(folder, shape, fused.get("scale_status") == "calibrated")
            if geo.get("normalized"):
                row["normalized_volumetric_iou"] = geo["normalized"].get("volumetric_iou")
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        row["runtime_s"] = time.perf_counter() - t0
        records.append(row)

    supported = [r for r in records if r["expected"] != "unknown"]
    summary = {
        "condition": condition_name,
        "n_specimens": len(records),
        "n_supported": len(supported),
        "n_errors": sum(1 for r in records if r["error"] is not None),
        "accuracy": float(sum(1 for r in records if r["correct"]) / len(records)) if records else None,
        "valid_cad_rate": float(sum(1 for r in supported if r["valid_cad"]) / len(supported)) if supported else None,
        "complete_cad_count": sum(1 for r in supported if r["reconstruction_status"] == "complete"),
        "object_iou": descriptive_stats([r["object_iou"] for r in records if r["object_iou"] is not None]),
        "semantic_miou": descriptive_stats([r["semantic_miou"] for r in records if r["semantic_miou"] is not None]),
        "dimension_mae_mm": descriptive_stats([r["dimension_mae_mm"] for r in records if r["dimension_mae_mm"] is not None]),
        "normalized_volumetric_iou": descriptive_stats([r["normalized_volumetric_iou"] for r in records if r["normalized_volumetric_iou"] is not None]),
        "runtime_s": descriptive_stats([r["runtime_s"] for r in records if r["runtime_s"] is not None]),
    }
    return {"summary": summary, "records": records}


def compare_ablation_conditions(cond_a: dict[str, Any], cond_b: dict[str, Any]) -> dict[str, Any]:
    """Compute paired statistical differences between two conditions on identical specimens."""
    map_a = {r["component"]: r for r in cond_a["records"]}
    map_b = {r["component"]: r for r in cond_b["records"]}
    common = sorted(set(map_a) & set(map_b))

    continuous = {}
    metrics = ("object_iou", "semantic_miou", "dimension_mae_mm", "normalized_volumetric_iou", "runtime_s")
    raw_ps = []
    for m in metrics:
        va, vb = [], []
        for cid in common:
            xa, xb = map_a[cid].get(m), map_b[cid].get(m)
            if xa is not None and xb is not None:
                va.append(float(xa))
                vb.append(float(xb))
        res = paired_comparison(va, vb, m)
        continuous[m] = res
        raw_ps.append(res.get("wilcoxon_p"))
    for m, p_adj in zip(metrics, holm_bonferroni(raw_ps)):
        continuous[m]["holm_adjusted_p"] = p_adj

    acc_mc = mcnemar_test([bool(map_a[c]["correct"]) for c in common], [bool(map_b[c]["correct"]) for c in common])
    sup = [c for c in common if map_a[c]["expected"] != "unknown"]
    cad_mc = mcnemar_test([bool(map_a[c]["valid_cad"]) for c in sup], [bool(map_b[c]["valid_cad"]) for c in sup])
    return {
        "n_paired": len(common),
        "continuous": continuous,
        "accuracy_mcnemar": acc_mc,
        "valid_cad_mcnemar": cad_mc,
    }


def _run_two_condition_ablation(
    ablation_id: str,
    dataset_dir: Path,
    checkpoint_path: Path,
    output_dir: Path,
    *,
    cond_a_name: str,
    cond_b_name: str,
    cond_a_kwargs: dict[str, Any],
    cond_b_kwargs: dict[str, Any],
    device: str = "cuda",
) -> dict[str, Any]:
    jobs = discover_specimen_jobs(dataset_dir)
    if not jobs:
        raise ValueError(f"No specimen folders found under {dataset_dir}")

    model_a, actual_device = _load_predictor(checkpoint_path, device, cond_a_kwargs.get("strict_reconstruction", False))
    res_a = evaluate_condition(jobs, model_a, cond_a_name, full_frame_only=cond_a_kwargs.get("full_frame_only", False))

    model_b, _ = _load_predictor(checkpoint_path, actual_device, cond_b_kwargs.get("strict_reconstruction", False))
    res_b = evaluate_condition(jobs, model_b, cond_b_name, full_frame_only=cond_b_kwargs.get("full_frame_only", False))

    paired = compare_ablation_conditions(res_a, res_b)
    payload = {
        "ablation_id": ablation_id,
        "status": "COMPLETED",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_dir": str(dataset_dir),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": model_a.identifier,
        "device": actual_device,
        "solver_mode": model_a.solver_mode,
        "conditions": {
            cond_a_name: res_a["summary"],
            cond_b_name: res_b["summary"],
        },
        "paired_statistics": paired,
        "records": {
            cond_a_name: res_a["records"],
            cond_b_name: res_b["records"],
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "ablation_result.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_localization_ablation(
    dataset_dir: str | Path = ROOT / "synthetic_test",
    checkpoint_path: str | Path = ROOT / "ml/checkpoints/phase4b-hybrid/best.pt",
    output_dir: str | Path = ROOT / "benchmarks/results/ablations/localization",
    device: str = "cuda",
) -> dict[str, Any]:
    """Compare border_median_crop (full_frame_only=False) vs full_frame_only=True on identical specimens."""
    return _run_two_condition_ablation(
        "ablation_localization",
        Path(dataset_dir),
        Path(checkpoint_path),
        Path(output_dir),
        cond_a_name="border_median_crop",
        cond_b_name="full_frame_only",
        cond_a_kwargs={"full_frame_only": False, "strict_reconstruction": False},
        cond_b_kwargs={"full_frame_only": True, "strict_reconstruction": False},
        device=device,
    )


def run_cad_strictness_ablation(
    dataset_dir: str | Path = ROOT / "synthetic_test",
    checkpoint_path: str | Path = ROOT / "ml/checkpoints/phase4b-hybrid/best.pt",
    output_dir: str | Path = ROOT / "benchmarks/results/ablations/cad_strictness",
    device: str = "cuda",
) -> dict[str, Any]:
    """Compare approximate_allowed (strict_reconstruction=False) vs strict_reconstruction=True."""
    return _run_two_condition_ablation(
        "ablation_cad_strictness",
        Path(dataset_dir),
        Path(checkpoint_path),
        Path(output_dir),
        cond_a_name="approximate_allowed",
        cond_b_name="strict_reconstruction",
        cond_a_kwargs={"full_frame_only": False, "strict_reconstruction": False},
        cond_b_kwargs={"full_frame_only": False, "strict_reconstruction": True},
        device=device,
    )
