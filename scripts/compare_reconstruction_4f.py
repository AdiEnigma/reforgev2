"""Matched frozen-checkpoint reconstruction using existing analytical CAD solvers."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from ml.datasets.loader import ComponentDataset, CLASSES
from ml.evaluation.reconstruction import Reconstruction
from ml.inference.predictor import Predictor
from ml.vision4e.four_class import load


class LegacyCategoryLayout(torch.nn.Module):
    """Map four class logits into legacy slots while retaining all expert outputs."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, *args):
        outputs = self.model(*args)
        logits = outputs["category"]
        expanded = logits.new_full((len(logits), len(CLASSES)), -1e9)
        expanded[:, [0, 1, 4, 6]] = logits
        outputs["category"] = expanded
        return outputs


def write_report(output, results):
    lines = ["# Matched 4B and 4F reconstruction", "",
        "Held-out synthetic components, ten per category. Both checkpoints use all stored views, the analytical CAD solver and no SAM. Four-class logits map into the legacy category slots without changing expert outputs or training weights. Temperature is 1 for both models.", "",
        "Shape IoU is volumetric overlap after each shape is normalized by its own maximum bounding span. Origins and orientations remain fixed. Failures contribute zero to the reported mean and threshold success rate.", "",
        "| Mode | Model | Category | Valid STEP | Complete | Mean normalized IoU, all attempts | Cases with IoU >= 0.80 |",
        "|---|---|---|---|---|---|---|"]
    for name, result in results.items():
        metrics = result["metrics"]
        for mode, categories in metrics["by_category"].items():
            for category in ("spur_gear", "bearing", "flange"):
                values = categories[category]
                count = values["attempted"]
                passed = sum(row.get("normalized", {}).get("volumetric_iou", 0) >= .8
                    for row in metrics["records"] if row["mode"] == mode and row["true_category"] == category)
                mean = values["normalized"]["iou_across_all_attempts"]
                lines.append(f"| {mode} | {name} | {category} | {values['valid_cad']}/{count} | {values['complete']}/{count} | {mean:.1%} | {passed}/{count} |")
    lines += ["", "These measurements establish synthetic reconstruction performance. The retained real photographs lack reference CAD, so real-photo 3D accuracy remains unmeasured. The Phase 4G RGB feature-recovery path does not feed this CAD solver and is not evaluated as an end-to-end reconstruction system."]
    (output / "comparison.md").write_text("\n".join(lines) + "\n")


def main():
    torch.set_num_threads(2)
    output = Path("benchmarks/results/4f-vs-4b-reconstruction")
    output.mkdir(parents=True, exist_ok=False)
    previous = json.loads(Path("benchmarks/results/phase4b-hybrid/test-expanded/phase4b/reconstruction_metrics.json").read_text())
    categories = {"spur_gear", "bearing", "flange"}
    selected = {row["component_id"] for row in previous["records"] if row["true_category"] in categories}
    dataset = ComponentDataset("test")
    results = {}
    for name in ("phase4b-hybrid", "phase4f"):
        if name == "phase4f":
            predictor = load(Path("ml/checkpoints/phase4f/best.pt"), "cuda")
            predictor.model = LegacyCategoryLayout(predictor.model).eval()
            predictor.threshold = 1.
        else:
            predictor = Predictor.from_checkpoint(Path("ml/checkpoints/phase4b-hybrid/best.pt"), "cuda")
        predictor.solver_mode = "analytical"
        predictor.use_sam = False
        meter = Reconstruction(dataset.root)
        for index, entry in enumerate(dataset.index):
            if entry["component_id"] not in selected:
                continue
            component = dataset.record(index)["component"]
            inputs = [sample["inputs"] for sample in dataset[index]]
            images = [sample["rgb"] for sample in inputs]
            calibration = [sample["calibration"] for sample in inputs]
            for mode, evidence in (("calibrated_multi", calibration), ("uncalibrated_multi", None)):
                prediction = predictor.fuse(predictor.predict_views(images, evidence))
                meter.attempt(component, prediction, mode)
            print(name, component["component_id"], meter.rows[-1]["status"], flush=True)
            results[name] = dict(checkpoint_sha256=predictor.identifier, metrics=meter.summary())
            (output / "comparison.json").write_text(json.dumps(results, indent=2, allow_nan=False))
        del predictor
        torch.cuda.empty_cache()
    (output / "protocol.json").write_text(json.dumps(dict(
        component_ids=sorted(selected), views="all stored views", solver="analytical", sam=False,
        scale_modes=["calibrated_multi", "uncalibrated_multi"],
        four_class_mapping=[0, 1, 4, 6], temperature=1.,
        scope="Synthetic held-out reconstruction. Phase 4G RGB feature recovery is not connected to this CAD solver.",
    ), indent=2))
    write_report(output, results)


if __name__ == "__main__":
    main()
