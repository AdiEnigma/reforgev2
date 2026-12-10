"""Unit tests for localization and CAD strictness ablation runners."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ml.benchmarking import ablations


class _FakePredictor:
    def __init__(self, strict=False):
        self.identifier = "fake-sha256"
        self.solver_mode = "analytical"
        self.strict_reconstruction = strict
        self.calls = []

    def predict_views(self, images, calibration=None, full_frame_only=False):
        self.calls.append(full_frame_only)
        mask = np.ones((16, 16), dtype=bool)
        sem = np.zeros((16, 16), dtype=np.uint8)
        return [{"object_mask": mask, "semantic_mask": sem, "full_frame_only": full_frame_only} for _ in images]

    def fuse(self, views):
        ff = views[0]["full_frame_only"]
        return {
            "predicted_category": "flange" if not ff else "unknown",
            "scale_status": "relative",
            "scale_observations": [],
            "physical_parameters": {},
            "recipe": None,
            "reconstruction_status": "insufficient_evidence" if self.strict_reconstruction else "approximate",
        }


def _make_specimen_dir(root: Path):
    for cat, cid in (("flange", "flange-00001"), ("unknown", "unknown-00001")):
        folder = root / cat / cid
        (folder / "masks").mkdir(parents=True)
        Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(folder / "v0.webp")
        Image.fromarray(np.full((16, 16), 255, dtype=np.uint8)).save(folder / "masks/v0.webp.object.png")
        Image.fromarray(np.zeros((16, 16), dtype=np.uint8)).save(folder / "masks/v0.webp.semantic.png")
        (folder / "ground_truth.json").write_text(json.dumps({"category": cat, "dimensions_mm": {}}), encoding="utf-8")


def test_localization_and_strictness_ablation_runners(tmp_path, monkeypatch):
    data_dir = tmp_path / "syn"
    _make_specimen_dir(data_dir)
    created = []

    def _fake_load(checkpoint_path, device, strict_reconstruction):
        inst = _FakePredictor(strict=strict_reconstruction)
        created.append((strict_reconstruction, inst))
        return inst, "cpu"

    monkeypatch.setattr(ablations, "_load_predictor", _fake_load)

    loc_out = tmp_path / "loc"
    loc_res = ablations.run_localization_ablation(data_dir, tmp_path / "best.pt", loc_out, device="cpu")
    assert loc_res["status"] == "COMPLETED"
    assert loc_res["conditions"]["border_median_crop"]["accuracy"] == 0.5
    assert loc_res["conditions"]["full_frame_only"]["accuracy"] == 0.5
    assert (loc_out / "ablation_result.json").is_file()
    assert created[0][1].calls == [False, False]
    assert created[1][1].calls == [True, True]

    strict_out = tmp_path / "strict"
    strict_res = ablations.run_cad_strictness_ablation(data_dir, tmp_path / "best.pt", strict_out, device="cpu")
    assert strict_res["status"] == "COMPLETED"
    assert strict_res["paired_statistics"]["n_paired"] == 2
    assert (strict_out / "ablation_result.json").is_file()
