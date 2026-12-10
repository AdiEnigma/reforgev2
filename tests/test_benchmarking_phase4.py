"""Phase 4 comparative benchmarking, availability, and alignment tests."""
import json
import math
from pathlib import Path

import numpy as np

from ml.benchmarking.baselines import (
    BASELINE_CATALOG,
    ROOT,
    align_point_clouds_rigid,
    check_baseline_availability,
    export_baseline_catalog,
)
from ml.benchmarking.protocols import build_comparative_matrix


def test_baseline_availability_and_catalog_export(tmp_path):
    avail = {s.baseline_id: check_baseline_availability(s, ROOT) for s in BASELINE_CATALOG}
    assert avail["reforge_phase4b_optimized"]["status"] == "AVAILABLE"
    assert avail["reforge_phase2b_lite"]["status"] == "BLOCKED"
    assert avail["triposr"]["status"] == "BLOCKED"
    assert avail["dust3r"]["status"] == "BLOCKED"

    out = export_baseline_catalog(tmp_path / "catalog.json", ROOT)
    data = json.loads(out.read_text(encoding="utf-8"))
    assert len(data["baselines"]) == len(BASELINE_CATALOG)


def test_comparative_matrix_separates_groups_and_honestly_marks_blocked():
    matrix = build_comparative_matrix(ROOT)
    rows = matrix["matrix"]
    g2 = [r for r in rows if r["protocol_id"] == "group2_external_normalized_3d"]
    assert len(g2) == 4
    assert all(r["availability"] == "BLOCKED" and r["result_origin"] == "not_available" for r in g2)


def test_kabsch_rigid_alignment_recovers_rotation_and_translation():
    rng = np.random.default_rng(123)
    target = rng.normal(size=(50, 3))
    theta = math.radians(37.0)
    rot = np.array([
        [math.cos(theta), -math.sin(theta), 0.0],
        [math.sin(theta), math.cos(theta), 0.0],
        [0.0, 0.0, 1.0],
    ])
    trans = np.array([3.5, -2.0, 1.25])
    # target = source @ rot.T + trans => source = (target - trans) @ rot
    source = (target - trans) @ rot
    aligned, info = align_point_clouds_rigid(source, target, allow_scale=False)
    assert np.allclose(aligned, target, atol=1e-10)
    assert np.isclose(info["scale"], 1.0)
