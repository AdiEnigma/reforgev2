"""Baseline catalog, compatibility documentation, and standardized adapters."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class BaselineSpec:
    baseline_id: str
    display_name: str
    group: str  # group1_reforge | group2_external_3d
    citation: str
    official_repo: str
    intended_task: str
    input_modality: str
    output_representation: str
    min_views: int
    max_views: int | None
    training_data: str
    license: str
    hardware_requirements: str
    applicability_to_mechanical_cad: str
    checkpoint_path: str | None = None
    python_package: str | None = None


BASELINE_CATALOG: tuple[BaselineSpec, ...] = (
    BaselineSpec(
        baseline_id="reforge_phase4b_optimized",
        display_name="ReForge-AI Phase 4B Hybrid (Optimized)",
        group="group1_reforge",
        citation="ReForge-AI V2 (this repository)",
        official_repo="https://github.com/AdiEnigma/reforgev2",
        intended_task="Mechanical component recognition, segmentation, dimensioning, and parametric CAD",
        input_modality="1-8 RGB views + optional A4/manual calibration",
        output_representation="Masks, ratios, counts, physical mm, parametric STEP/STL",
        min_views=1,
        max_views=8,
        training_data="Frozen synthetic + Phase 4A ABC subset",
        license="Repository license",
        hardware_requirements="CPU or CUDA GPU",
        applicability_to_mechanical_cad="Direct target system (full Categories A-J)",
        checkpoint_path="ml/checkpoints/phase4b-hybrid/best.pt",
    ),
    BaselineSpec(
        baseline_id="reforge_phase4b_analytical",
        display_name="ReForge-AI Phase 4B Hybrid (Analytical)",
        group="group1_reforge",
        citation="ReForge-AI V2 (this repository)",
        official_repo="https://github.com/AdiEnigma/reforgev2",
        intended_task="Mechanical component reconstruction with analytical feature refinement",
        input_modality="1-8 RGB views + optional A4/manual calibration",
        output_representation="Masks, ratios, counts, physical mm, parametric STEP/STL",
        min_views=1,
        max_views=8,
        training_data="Frozen synthetic + Phase 4A ABC subset",
        license="Repository license",
        hardware_requirements="CPU or CUDA GPU",
        applicability_to_mechanical_cad="Direct target system (full Categories A-J)",
        checkpoint_path="ml/checkpoints/phase4b-hybrid/best.pt",
    ),
    BaselineSpec(
        baseline_id="reforge_phase4b_neural",
        display_name="ReForge-AI Phase 4B Hybrid (Neural-Only)",
        group="group1_reforge",
        citation="ReForge-AI V2 (this repository)",
        official_repo="https://github.com/AdiEnigma/reforgev2",
        intended_task="Neural-only baseline without analytical contour refinement or least-squares solver",
        input_modality="1-8 RGB views + optional A4/manual calibration",
        output_representation="Masks, ratios, counts, physical mm, parametric STEP/STL",
        min_views=1,
        max_views=8,
        training_data="Frozen synthetic + Phase 4A ABC subset",
        license="Repository license",
        hardware_requirements="CPU or CUDA GPU",
        applicability_to_mechanical_cad="Direct internal paradigm baseline",
        checkpoint_path="ml/checkpoints/phase4b-hybrid/best.pt",
    ),
    BaselineSpec(
        baseline_id="reforge_phase2b_lite",
        display_name="ReForge-AI Phase 2B-Lite",
        group="group1_reforge",
        citation="ReForge-AI V2 (Phase 2B baseline)",
        official_repo="https://github.com/AdiEnigma/reforgev2",
        intended_task="Earlier synthetic-only checkpoint baseline",
        input_modality="1-8 RGB views + optional calibration",
        output_representation="Masks, ratios, counts, physical mm, parametric STEP/STL",
        min_views=1,
        max_views=8,
        training_data="Synthetic Phase 2B-Lite (3,000 components)",
        license="Repository license",
        hardware_requirements="CPU or CUDA GPU",
        applicability_to_mechanical_cad="Direct internal checkpoint baseline",
        checkpoint_path="ml/checkpoints/phase2b-lite/best.pt",
    ),
    BaselineSpec(
        baseline_id="triposr",
        display_name="TripoSR",
        group="group2_external_3d",
        citation="Tochilkin et al. (2024), TripoSR: Fast 3D Object Reconstruction from a Single Image",
        official_repo="https://github.com/VAST-AI-Research/TripoSR",
        intended_task="Feed-forward single-image to 3D textured mesh",
        input_modality="Single RGB image (uncalibrated)",
        output_representation="Normalized 3D triangle mesh (arbitrary scale/pose)",
        min_views=1,
        max_views=1,
        training_data="Objaverse",
        license="MIT",
        hardware_requirements="CUDA GPU >= 6 GB VRAM",
        applicability_to_mechanical_cad="Group 2 only: no category, segmentation, physical scale, or parametric CAD; requires rigid alignment for 3D surface metrics.",
        python_package="tsr",
    ),
    BaselineSpec(
        baseline_id="instantmesh",
        display_name="InstantMesh",
        group="group2_external_3d",
        citation="Xu et al. (2024), InstantMesh: Efficient 3D Mesh Generation from a Single Image with Sparse-view Large Reconstruction Models",
        official_repo="https://github.com/TencentARC/InstantMesh",
        intended_task="Single-image multi-view diffusion + LRM 3D mesh reconstruction",
        input_modality="Single RGB image (uncalibrated)",
        output_representation="Normalized 3D triangle mesh",
        min_views=1,
        max_views=1,
        training_data="Objaverse",
        license="Apache-2.0",
        hardware_requirements="CUDA GPU >= 16 GB VRAM",
        applicability_to_mechanical_cad="Group 2 only: stochastic diffusion; no physical scale, segmentation, or editable CAD.",
        python_package="instantmesh",
    ),
    BaselineSpec(
        baseline_id="point_e",
        display_name="Point-E",
        group="group2_external_3d",
        citation="Nichol et al. (2022), Point-E: A System for Generating 3D Point Clouds from Complex Prompts",
        official_repo="https://github.com/openai/point-e",
        intended_task="Single-image to 3D point cloud diffusion",
        input_modality="Single RGB image",
        output_representation="Sparse 3D point cloud (4096 pts)",
        min_views=1,
        max_views=1,
        training_data="Proprietary 3D dataset",
        license="MIT",
        hardware_requirements="CUDA GPU >= 8 GB VRAM",
        applicability_to_mechanical_cad="Group 2 only: sparse point cloud (no watertight B-Rep/mesh); compare via aligned Chamfer/F-score only.",
        python_package="point_e",
    ),
    BaselineSpec(
        baseline_id="dust3r",
        display_name="DUSt3R",
        group="group2_external_3d",
        citation="Wang et al. (2024), DUSt3R: Geometric 3D Vision Made Easy (CVPR 2024)",
        official_repo="https://github.com/naver/dust3r",
        intended_task="Uncalibrated multi-view stereo / dense 3D pointmap & camera pose estimation",
        input_modality="2+ uncalibrated RGB views",
        output_representation="Dense 3D pointmap (arbitrary global scale)",
        min_views=2,
        max_views=None,
        training_data="Mixed indoor/outdoor/synthetic 3D datasets",
        license="CC-BY-NC-4.0",
        hardware_requirements="CUDA GPU >= 8 GB VRAM",
        applicability_to_mechanical_cad="Group 2 multi-view only: no semantic features, physical scale, or parametric CAD.",
        python_package="dust3r",
    ),
    BaselineSpec(
        baseline_id="img2cad",
        display_name="Img2CAD",
        group="group3_external_image_to_cad",
        citation="You et al. (SIGGRAPH Asia 2024), Img2CAD: Reverse Engineering 3D CAD Models from Images through VLM-Assisted Conditional Factorization",
        official_repo="https://github.com/qq456cvb/Img2CAD",
        intended_task="Single-image VLM + transformer reverse engineering to parametric CAD",
        input_modality="Single RGB image (uncalibrated)",
        output_representation="Normalized parametric CAD command sequence (no physical mm scale)",
        min_views=1,
        max_views=1,
        training_data="Synthetic CAD + ABC-style datasets",
        license="MIT",
        hardware_requirements="CUDA GPU >= 16-24 GB VRAM (Llama VLM + TrAssembler)",
        applicability_to_mechanical_cad="Group 3 Image-to-CAD (Track A + Track C): outputs normalized CAD; no physical calibration, semantic masks, or multi-view fusion.",
        python_package="img2cad",
    ),
    BaselineSpec(
        baseline_id="cadcrafter",
        display_name="CADCrafter",
        group="group3_external_image_to_cad",
        citation="Chen et al. (CVPR 2025), CADCrafter: Generating Computer-Aided Design Models from Unconstrained Images",
        official_repo="https://arxiv.org/abs/2504.04753",
        intended_task="Latent diffusion + geometry encoder from unconstrained images to parametric CAD",
        input_modality="Single/unconstrained RGB image (uncalibrated)",
        output_representation="Normalized parametric CAD sequence",
        min_views=1,
        max_views=1,
        training_data="Synthetic & real-world CAD image pairs",
        license="CC BY 4.0 (paper); repo-dependent",
        hardware_requirements="CUDA GPU >= 16 GB VRAM",
        applicability_to_mechanical_cad="Group 3 Image-to-CAD (Track A + Track C): outputs normalized CAD; no physical mm calibration or engineering clearance validation.",
        python_package="cadcrafter",
    ),
    BaselineSpec(
        baseline_id="gencad",
        display_name="GenCAD",
        group="group3_external_image_to_cad",
        citation="Alam & Ahmed (TMLR 2024), GenCAD: Image-conditioned Computer-Aided Design Generation with Transformer-based Contrastive Representation and Diffusion Priors",
        official_repo="https://github.com/ferdous-alam/GenCAD",
        intended_task="Single-image/sketch to parametric CAD command sequence",
        input_modality="Single RGB image or CAD sketch (uncalibrated)",
        output_representation="Normalized CAD program (DeepCAD-style sketch+extrude)",
        min_views=1,
        max_views=1,
        training_data="DeepCAD",
        license="MIT",
        hardware_requirements="CUDA GPU >= 8 GB VRAM",
        applicability_to_mechanical_cad="Group 3 Image-to-CAD (Track A + Track C): sketch+extrude only; lacks gears/bearings/revolve/physical mm calibration.",
        python_package="gencad",
    ),
    BaselineSpec(
        baseline_id="image_3d_cad",
        display_name="Image-3D-CAD",
        group="group3_external_image_to_cad",
        citation="Image-3D-CAD (benchmark candidate)",
        official_repo="No verified official public package/checkpoint",
        intended_task="Image-to-3D-CAD reconstruction",
        input_modality="Single RGB image",
        output_representation="CAD / 3D model",
        min_views=1,
        max_views=1,
        training_data="Unknown / unverified",
        license="Unknown",
        hardware_requirements="Unknown",
        applicability_to_mechanical_cad="Group 3 Image-to-CAD: blocked due to missing verified public package/checkpoint.",
        python_package="image_3d_cad",
    ),
)


def check_baseline_availability(spec: BaselineSpec, repo_root: Path = ROOT) -> dict[str, Any]:
    """Verify whether a baseline's checkpoint and package dependencies are available locally."""
    reasons: list[str] = []
    if spec.checkpoint_path is not None:
        ck = repo_root / spec.checkpoint_path
        if not ck.is_file():
            reasons.append(f"Missing checkpoint: {spec.checkpoint_path}")
    if spec.python_package is not None:
        if importlib.util.find_spec(spec.python_package) is None:
            reasons.append(f"Python package '{spec.python_package}' is not installed")
    available = len(reasons) == 0
    return {
        "baseline_id": spec.baseline_id,
        "display_name": spec.display_name,
        "group": spec.group,
        "status": "AVAILABLE" if available else "BLOCKED",
        "reasons": reasons,
    }


def export_baseline_catalog(path: str | Path, repo_root: Path = ROOT) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    items = []
    for spec in BASELINE_CATALOG:
        entry = asdict(spec)
        entry["availability"] = check_baseline_availability(spec, repo_root)
        items.append(entry)
    dest.write_text(json.dumps({"baselines": items}, indent=2), encoding="utf-8")
    return dest


def align_point_clouds_rigid(
    source: np.ndarray,
    target: np.ndarray,
    allow_scale: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Kabsch rigid alignment (and optional uniform scale) for Group 2 pre/post-alignment reporting."""
    src = np.asarray(source, dtype=float)
    tgt = np.asarray(target, dtype=float)
    if src.shape != tgt.shape or src.ndim != 2 or src.shape[1] != 3:
        raise ValueError("source and target must have identical (N, 3) shape for Kabsch alignment")
    src_mean = src.mean(axis=0)
    tgt_mean = tgt.mean(axis=0)
    s_c = src - src_mean
    t_c = tgt - tgt_mean
    cov = s_c.T @ t_c
    u, _, vt = np.linalg.svd(cov)
    d = np.linalg.det(vt.T @ u.T)
    corr = np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0])
    rot = vt.T @ corr @ u.T
    scale = 1.0
    if allow_scale:
        denom = float((s_c ** 2).sum())
        if denom > 1e-12:
            scale = float(np.trace((s_c @ rot.T).T @ t_c) / denom)
    aligned = scale * (s_c @ rot.T) + tgt_mean
    return aligned, {"rotation": rot.tolist(), "translation": (tgt_mean - scale * (src_mean @ rot.T)).tolist(), "scale": scale}
