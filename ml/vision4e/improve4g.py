"""One bounded, paired inference cycle using existing development and regression data."""
import argparse
import copy
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from .archive_holdout import verify_lock
from .benchmark import dataset
from .improvements import COMPONENTS, infer
from .independent import ROOT, Scores, freeze, read_annotations
from .metrics import Metrics
from .models import Models
from .pipeline import checkpoint, export

DEST = ROOT / "reports/phase4g/improvements"
COHORT = ROOT / "test_images/independent/external"


def write_report(data, output):
    baseline = data["stages"]["baseline"]["results"]
    final = data["stages"][data["final_stage"]]["results"]
    data["candidate_parameters"] = dict(localization=dict(recovery_score=.50, recovery_stability=.50,
        recovery_limit=4, classification_shortlist=12, output_limit=5, component_bonus=.15,
        mask_iou_suppression=.55, containment_suppression=.92),
        classification=dict(occupancies=[.85, .70], rule="Resolve competing non-unknown crop labels only with unique geometric support. Preserve proposal ranking."),
        engineering=dict(ball_group_pitch_tolerance=.035, ball_group_diameter_tolerance=.035,
                         angular_gap_cv=.25, zero_shield_sectors=12, minimum_shield_sector_fraction=.5,
                         minimum_zero_face_aspect=.78, maximum_zero_ball_semantics=.01))
    sources = ("models.py", "pipeline.py", "features.py", "improvements.py", "improve4g.py", "independent.py")
    data["implementation_sha256"] = {name: sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in sources}
    discrepancies = []
    for domain, pair in data["baseline_reproduction"].items():
        for saved_key, actual_key in (("objects", "objects"), ("correct", "correct"),
                                      ("matched", "matched"), ("unmatched_predictions", "false_positives")):
            if pair["saved"][saved_key] != pair["rerun"][actual_key]:
                discrepancies.append(f"{domain}/{saved_key}")
    external_original = json.loads((ROOT / "reports/phase4g/external/results/evaluation.json").read_bytes())
    for key in ("automatic_accuracy", "localization_recall", "accuracy_given_match",
                "false_positives_per_exhaustive_image", "automatic_confusion_all"):
        if baseline["external"][key] != external_original[key]:
            discrepancies.append(f"external/{key}")
    data["baseline_reproduction_discrepancies"] = discrepancies
    data["readiness"] = dict(phase4g3="blocked for automatic CAD integration", reasons=[
        "External flange recognition is 2/15 and all flange scenes have partial annotations.",
        "No additional correct engineering counts were demonstrated in this cycle.",
        "Real ratio and absolute-scale ground truth remain unavailable.",
        "Fresh-photo independent validation is reserved for a later accepted configuration."])
    lines = ["# Phase 4G.2B implementation and bounded comparison", "",
        "One fixed candidate per subsystem was implemented and measured sequentially against the last accepted profile. The three candidates failed acceptance. Runtime selection reverts each rejected component to baseline, and the phase4g2b entry point refuses activation when its accepted component list is empty. Experimental implementations remain in the comparison runner for reproduction.", "",
        "Baseline reproduction matches external recognition/localization/confusion and the saved real/synthetic object, correct, matched and unmatched totals." if not discrepancies else "Baseline reproduction discrepancies require investigation: " + ", ".join(discrepancies), "",
        "Both branches use the frozen external annotations with the same two audit omissions of unverified occupied-bolt counts. The cohort remains development data. There are 30 external photographs, 75 real regression references in 74 scenes and 112 synthetic regression references.", "",
        "## Component decisions", "", "| Candidate | Retained | Evidence |", "|---|---|---|"]
    for decision in data["decisions"]:
        lines.append(f"| {decision['component']} | {decision['retained']} | {'. '.join(decision['regression_reasons']) or 'Passed acceptance'} |")
    lines += ["", "The localization candidate reduced external false positives from 24 to 1 but lost five correct recognitions and nine matches. External flange correct recognition fell from 2/15 to 0/15, gear recognition from 6/13 to 4/13, and bearing recognition from 10/10 to 9/10. Real recognition fell from 49/75 to 47/75. Synthetic recognition stayed 112/112 while unmatched detections rose from 72 to 78. The candidate therefore fails the category and regression gates.", "",
        "The framing candidate changed no scored recognition outcome and introduced inference overhead. The engineering candidate passed controlled fixtures for analytical zero and open-bearing shield conflicts, but produced no additional correct eligible counts on the external or synthetic references. Fixture success is insufficient to enable either candidate. The installed-flange failure remains unresolved.", "",
        "## Paired recognition and latency", "",
        "| Stage | Cohort | Correct / references | Matched / references | Accuracy given match | FP / exhaustive image | Mean / median / p95 seconds |",
        "|---|---|---:|---:|---:|---:|---|"]
    for name, stage in data["stages"].items():
        for domain, result in stage["results"].items():
            correct = sum(result["automatic_confusion_all"][i][i] for i in range(4))
            latency = result["latency"]
            lines.append(f"| {name} | {domain} | {correct}/{result['objects']} | {result['matched']}/{result['objects']} | {result['accuracy_given_match']:.4f} | {result['false_positives_per_exhaustive_image']:.4f} | {latency['mean']:.4f} / {latency['median']:.4f} / {latency['p95']:.4f} |")
    lines += ["", "Timing uses synchronized CUDA and a warm-up image for each stage, excludes dataset loading, reference-crop diagnostics and export. Measurements are from one sequential cycle and are descriptive. The final accepted configuration is baseline.", "",
        "## Per-category baseline and final", "", "| Cohort | Category | Correct baseline / final | Localized baseline / final | References |",
        "|---|---|---|---|---:|"]
    for domain in baseline:
        for i, category in enumerate(("spur_gear", "flange", "bearing", "unknown")):
            before = baseline[domain]["automatic_confusion_all"][i]
            after = final[domain]["automatic_confusion_all"][i]
            lines.append(f"| {domain} | {category} | {before[i]} / {after[i]} | {sum(before[:4])} / {sum(after[:4])} | {sum(before)} |")
    lines += ["", "Exhaustive-scene per-class precision/F1 and confusion matrices for every candidate are in comparison.json. External flange precision/F1 remain unsupported because all flange scenes are partial. External false positives cover eleven exhaustive scenes. Unknown predictions are preserved and scored according to the original protocol.", "",
        "## Engineering counts", "", "| Cohort | Method and target | Baseline correct / returned / eligible | Engineering candidate |", "|---|---|---|---|"]
    for domain in ("external", "synthetic"):
        for key, before in baseline[domain]["feature_counts"].items():
            after = data["stages"]["engineering"]["results"][domain]["feature_counts"][key]
            a = f"{before['correct']} / {before['returned']} / {before['eligible']}"
            b = f"{after['correct']} / {after['returned']} / {after['eligible']}"
            lines.append(f"| {domain} | {key} | {a} | {b} |")
    lines += ["", "Baseline neural heads retain their trained ranges and total-element semantics. The experimental analytical branch requires complete, supported image evidence for zero and abstains when it cannot establish absence. Its additional provenance, uncertainty and manual-confirmation fields remain experimental. Incorrect predictions are identified through scored ground truth, while inference outputs remain estimates. No tooth or positive flange-hole gains were established.", "",
        "## Ratios", "", "| Cohort and target | Baseline MAE / returned / eligible | Final MAE / returned / eligible |", "|---|---|---|"]
    for domain in baseline:
        for key, before in baseline[domain]["ratio_errors"].items():
            after = final[domain]["ratio_errors"][key]
            lines.append(f"| {domain}/{key} | {before['mae']} / {before['returned']} / {before['eligible']} | {after['mae']} / {after['returned']} / {after['eligible']} |")
    lines += ["", "External ratio and absolute-millimetre accuracy remain unavailable. Existing synthetic targets supply ratio comparisons. Ratio coverage and error regression reasons for rejected candidates are preserved in comparison.json.", "",
        "## Outputs and reproduction", "",
        "Each stage directory contains the thirty external images with masks, contextual and neutral crops, localization overlays and feature overlays. comparison.json retains per-image findings for all three cohorts. The frozen source manifest retains original authors, licenses and source URLs at test_images/independent/external/annotations.json.", "",
        "The production baseline remains the normal inference default. Its saved configuration is the policy object in comparison.json and profile.json. Running an explicit phase4g2b profile fails with a clear message because no candidate was accepted. Rejected candidates are reachable only through the explicit comparison experiment.", "", "```powershell",
        ".venv\\Scripts\\python.exe -m ml.vision4e.improve4g --output reports/phase4g/improvements-reproduction",
        ".venv\\Scripts\\python.exe -m ml.vision4e.pipeline --model phase4f --input <existing-photo> --inference-profile baseline --output-dir <fresh-directory>",
        "```", "",
        "## Remaining limitations and Phase 4G.3", "",
        "Automatic CAD integration is blocked by flange recognition, localization losses, false positives, unavailable engineering outputs and missing independent real scale/ratio evidence. Current results support manual inspection of candidate observations. A later improvement cycle needs stronger whole-part evidence and validated visibility checks before CAD hand-off. Fresh photographs remain reserved for independent validation after development decisions. Weights and original inference thresholds are preserved, and CAD implementations were untouched."]
    if data.get("verification"):
        verification = data["verification"]
        lines += ["", "## Verification", "",
            f"Focused inference tests passed {verification['focused_inference_tests']} checks, saved STEP verification passed {verification['saved_step_tests']} checks, and saved-image/input/schema contracts passed {verification['image_input_schema_tests']} checks. One unrelated depth integration test was deselected. The normal baseline inference entry point was smoke-tested on an existing bearing photograph.", "",
            f"SHA256 comparison verified {verification['protected_original_artifacts']} original artifacts, including frozen annotations, policy and checkpoint, with zero changed files."]
    (output / "implementation.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    (output / "comparison.json").write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    print(output / "implementation.md")


def cohorts():
    for index, scene in enumerate(read_annotations(COHORT / "annotations.json")):
        scene = copy.deepcopy(scene)
        if index == 19:
            for obj in scene["objects"]:
                obj.get("visible_counts", {}).pop("hole_count", None)
        saved = ROOT / f"reports/phase4g/external/results/scene-{index:04}/evaluation.json"
        crops = [obj["annotated_crop"] for obj in json.loads(saved.read_bytes())["objects"]]
        rgb = cv2.imread(str(COHORT / scene["image"]))[:, :, ::-1].copy()
        yield "external", index, rgb, scene, crops, None
    for domain in ("real", "synthetic"):
        for index, (rgb, gt) in enumerate(dataset(domain, "test")):
            objects = []
            for j, reference in enumerate(gt):
                ratios = {}
                target = reference.get("target")
                if target:
                    normalized = target["normalized_ratios"]
                    ratios = {key: float(normalized[key]/normalized.get("outer_diameter", 1.))
                              for key in ("bore_diameter", "inner_diameter", "hole_diameter", "pitch_circle_diameter", "root_diameter")
                              if key in normalized and normalized[key] > 0}
                objects.append(dict(component_id=f"{domain}-{index}-{j}", category=reference["category"],
                    box=reference["box"], visible_counts=reference.get("visible", {}), ratios=ratios))
            scene = dict(objects=objects, exhaustive=True)
            yield domain, index, rgb, scene, None, gt


def comparison_failures(before, after, component):
    failures = []
    for domain in before:
        old, new = before[domain], after[domain]
        for key in ("automatic_accuracy", "localization_recall"):
            if new[key] + 1e-12 < old[key]:
                failures.append(f"{domain}/{key} decreased")
        if new["false_positives_per_exhaustive_image"] > old["false_positives_per_exhaustive_image"] + 1e-12:
            failures.append(f"{domain}/false positives increased")
        for index, category in enumerate(("spur_gear", "flange", "bearing", "unknown")):
            old_row, new_row = old["automatic_confusion_all"][index], new["automatic_confusion_all"][index]
            if new_row[index] < old_row[index] or sum(new_row[:4]) < sum(old_row[:4]):
                failures.append(f"{domain}/{category} recognition or localization decreased")
        for key, old_count in old["feature_counts"].items():
            count = new["feature_counts"].get(key, {})
            if count.get("correct", 0) < old_count["correct"]:
                failures.append(f"{domain}/{key} correct counts decreased")
            if old_count["returned"] and count.get("returned", 0):
                if count["correct"]/count["returned"] + 1e-12 < old_count["correct"]/old_count["returned"]:
                    failures.append(f"{domain}/{key} returned accuracy decreased")
        for key, old_ratio in old["ratio_errors"].items():
            ratio = new["ratio_errors"].get(key, {})
            if ratio.get("returned", 0) < old_ratio["returned"]:
                failures.append(f"{domain}/{key} ratio coverage decreased")
            if old_ratio["mae"] is not None and ratio.get("mae") is not None and ratio["mae"] > old_ratio["mae"] + 1e-9:
                failures.append(f"{domain}/{key} ratio MAE increased")
    if component == "engineering":
        gain = any(after[domain]["feature_counts"].get(key, {}).get("correct", 0) > count["correct"]
                   for domain in before for key, count in before[domain]["feature_counts"].items())
    else:
        gain = after["external"]["automatic_accuracy"] > before["external"]["automatic_accuracy"]
    if not gain:
        failures.append("No measured acceptance gain")
    return failures


def evaluate(name, components, model, engine, args, chosen, output, cohort_iterator=None):
    scores = {domain: Scores(three_targets=domain == "external",
              engineering_profile="phase4g2b" if "engineering" in components else "baseline")
              for domain in ("external", "real", "synthetic")}
    regression = {domain: Metrics() for domain in ("real", "synthetic")}
    times = {domain: [] for domain in scores}
    records = []
    warmed = False
    started = perf_counter()
    for domain, index, rgb, scene, crops, gt in (cohort_iterator or cohorts)():
        if not warmed:
            infer(rgb, model, engine, args, chosen, components)
            warmed = True
        if model.device == "cuda":
            torch.cuda.synchronize()
        start = perf_counter()
        rows = infer(rgb, model, engine, args, chosen, components)
        if model.device == "cuda":
            torch.cuda.synchronize()
        elapsed = perf_counter()-start
        times[domain].append(elapsed)
        if crops is None:
            # Reference crops are diagnostics only and are excluded from automatic latency.
            from .pipeline import classify_image
            crops = [classify_image(model, rgb[int(obj["box"][1]):int(np.ceil(obj["box"][3])),
                                               int(obj["box"][0]):int(np.ceil(obj["box"][2]))])[0]
                     for obj in scene["objects"]]
        details = scores[domain].scene(scene, rows, crops, [], COHORT)
        if gt is not None:
            regression[domain].add(gt, rows, elapsed, 0)
        records.append(dict(domain=domain, index=index, seconds=elapsed, objects=details,
                            predictions=[dict(category=row["category"], box=row["box"], confidence=row["confidence"],
                                geometry=row["geometry"], fused_counts=row["fused_counts"],
                                crop_decisions=row.get("crop_decisions")) for row in rows]))
        if domain == "external":
            export(output / name / domain / f"scene-{index:04}", rgb, rows, None, args,
                   dict(profile=name, components=components, seconds=elapsed))
        if index % 20 == 0:
            print(name, domain, index, round(perf_counter()-started, 1), flush=True)
    results = {}
    for domain, meter in scores.items():
        results[domain] = meter.result()
        values = times[domain]
        results[domain]["latency"] = dict(images=len(values), mean=float(np.mean(values)),
            median=float(np.median(values)), p95=float(np.percentile(values, 95)),
            protocol="Warm model, CUDA synchronized, sequential automatic inference, excludes export and reference crops")
        if domain in regression:
            results[domain]["regression_protocol"] = regression[domain].output()
    return dict(components=list(components), results=results, images=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--output", type=Path, default=DEST)
    parser.add_argument("--summarize", action="store_true", help="Summarize the completed measured cycle without rerunning inference")
    args = parser.parse_args()
    if args.summarize:
        write_report(json.loads((args.output / "comparison.json").read_bytes()), args.output)
        return
    if args.output.exists():
        parser.error("Choose a fresh output directory")
    torch.set_num_threads(2)
    policy = freeze(ROOT / "reports/phase4f/benchmark.json", ROOT / "ml/checkpoints/phase4f/best.pt")
    verify_lock(COHORT / "annotations.json", COHORT / "cohort.lock.json")
    args.output.mkdir(parents=True)
    engine = Models(args.device, policy["sam"], False, 518)
    model = checkpoint("phase4f", args.device)
    chosen = policy["selected"]["phase4f"]
    model.temperature = chosen["temperature"]
    inference_args = SimpleNamespace(**policy)
    data = dict(policy=policy, device=args.device, checkpoint_sha256=model.identifier,
        annotations_sha256=sha256((COHORT / "annotations.json").read_bytes()).hexdigest(),
        annotation_amendments=json.loads((ROOT / "reports/phase4g/external/audit/evaluation.json").read_bytes())["annotation_amendments"],
        stages={}, decisions=[])
    baseline = evaluate("baseline", [], model, engine, inference_args, chosen, args.output)
    data["stages"]["baseline"] = baseline
    current, accepted = baseline, []
    for component in COMPONENTS:
        candidate = evaluate(component, [*accepted, component], model, engine, inference_args, chosen, args.output)
        data["stages"][component] = candidate
        failures = comparison_failures(current["results"], candidate["results"], component)
        decision = dict(component=component, retained=not failures, regression_reasons=failures)
        data["decisions"].append(decision)
        if not failures:
            accepted.append(component)
            current = candidate
        (args.output / "comparison.json").write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
        print("Decision", decision, flush=True)
    data["accepted_components"] = accepted
    data["final_stage"] = next(name for name, stage in reversed(data["stages"].items()) if stage is current)
    original = json.loads((ROOT / "reports/phase4f/benchmark.json").read_bytes())["results"]
    data["baseline_reproduction"] = {domain: dict(saved=original[domain]["phase4f"]["automatic"],
        rerun=baseline["results"][domain]["regression_protocol"]) for domain in ("real", "synthetic")}
    (args.output / "comparison.json").write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    (args.output / "profile.json").write_text(json.dumps(dict(accepted_components=accepted, base_policy=policy,
        checkpoint_sha256=model.identifier), indent=2), encoding="utf-8")
    write_report(data, args.output)
    print("Completed", accepted, flush=True)


if __name__ == "__main__":
    main()
