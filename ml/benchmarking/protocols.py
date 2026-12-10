"""Fair comparative benchmarking protocols for Group 1 (ReForge) and Group 2 (external 3D)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from ml.benchmarking.baselines import BASELINE_CATALOG, ROOT, check_baseline_availability

RESULT_ORIGINS = (
    "experimentally_reproduced",
    "reproduced_with_modifications",
    "literature_reference",
    "not_available",
)


@dataclass(frozen=True)
class ComparisonProtocol:
    protocol_id: str
    group: str
    description: str
    view_mode: str  # single_front | multi_all
    calibration_mode: str  # uncalibrated | calibrated
    allowed_metric_categories: tuple[str, ...]
    alignment_rule: str


PROTOCOLS: tuple[ComparisonProtocol, ...] = (
    ComparisonProtocol(
        protocol_id="group1_multiview_calibrated",
        group="group1_reforge",
        description="Controlled paradigm comparison (neural vs analytical vs optimized) on multi-view inputs.",
        view_mode="multi_all",
        calibration_mode="calibrated",
        allowed_metric_categories=("A_classification", "B_segmentation", "C_dimensions", "D_reconstruction_3d", "E_features", "F_cad_validity", "G_engineering", "J_runtime"),
        alignment_rule="Canonical +Z CAD frame; no post-hoc ICP alignment.",
    ),
    ComparisonProtocol(
        protocol_id="group1_singleview_uncalibrated",
        group="group1_reforge",
        description="Single front-view uncalibrated comparison isolating single-view recognition and normalized shape.",
        view_mode="single_front",
        calibration_mode="uncalibrated",
        allowed_metric_categories=("A_classification", "B_segmentation", "D_reconstruction_3d_normalized", "F_cad_validity", "J_runtime"),
        alignment_rule="Canonical +Z CAD frame; normalized bounding dimension.",
    ),
    ComparisonProtocol(
        protocol_id="group2_external_normalized_3d",
        group="group2_external_3d",
        description="External image-to-3D baselines evaluated strictly on normalized 3D surface metrics (Track A).",
        view_mode="single_front",
        calibration_mode="uncalibrated",
        allowed_metric_categories=("D_reconstruction_3d_normalized", "J_runtime"),
        alignment_rule="Report both pre-alignment and Kabsch rigid-aligned (unit-scale) metrics.",
    ),
    ComparisonProtocol(
        protocol_id="group3_external_image_to_cad",
        group="group3_external_image_to_cad",
        description="External image-to-CAD baselines evaluated on Track A (normalized 3D) and Track C (B-Rep validity/completeness); Track B physical mm is N/A (uncalibrated).",
        view_mode="single_front",
        calibration_mode="uncalibrated",
        allowed_metric_categories=("D_reconstruction_3d_normalized", "F_cad_validity", "J_runtime"),
        alignment_rule="Report pre-alignment and Kabsch rigid-aligned normalized CAD metrics; B-Rep validity via STEP re-import.",
    ),
)


def build_comparative_matrix(repo_root=ROOT) -> dict[str, Any]:
    """Assemble baseline availability and protocol applicability without fabricating unavailable results."""
    avail = {spec.baseline_id: check_baseline_availability(spec, repo_root) for spec in BASELINE_CATALOG}
    rows = []
    for proto in PROTOCOLS:
        for spec in BASELINE_CATALOG:
            if spec.group != proto.group:
                continue
            st = avail[spec.baseline_id]
            rows.append({
                "protocol_id": proto.protocol_id,
                "baseline_id": spec.baseline_id,
                "display_name": spec.display_name,
                "availability": st["status"],
                "result_origin": "not_available" if st["status"] == "BLOCKED" else "ready_to_execute",
                "reasons": st["reasons"],
                "metric_categories": list(proto.allowed_metric_categories),
                "alignment_rule": proto.alignment_rule,
            })
    return {
        "protocols": [asdict(p) for p in PROTOCOLS],
        "matrix": rows,
    }
