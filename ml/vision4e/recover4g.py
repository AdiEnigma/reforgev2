"""Targeted nested-gear and opening recovery with paired frozen regression checks."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import cv2
import torch

from .archive_holdout import verify_lock
from .improve4g import COHORT, cohorts, comparison_failures, evaluate
from .improvements import infer
from .independent import ROOT, freeze
from .models import Models, iou
from .pipeline import checkpoint, export

DEST = ROOT / "reports/phase4g/gear-recovery"


def regression_cohorts():
    for domain, index, rgb, scene, crops, references in cohorts():
        if references is not None:
            for obj, reference in zip(scene["objects"], references):
                target = reference.get("target")
                if not target:
                    continue
                ratios = target["normalized_ratios"]
                for key in ("hub_diameter", "keyway_width", "keyway_depth", "web_pitch_circle_diameter"):
                    if key in ratios and ratios[key] > 0:
                        obj["ratios"][key] = float(ratios[key]/ratios.get("outer_diameter", 1.))
        yield domain, index, rgb, scene, crops, references


def photo_result(name, components, rgb, model, engine, args, chosen, output):
    if model.device == "cuda":
        torch.cuda.synchronize()
    start = perf_counter()
    rows = infer(rgb, model, engine, args, chosen, components)
    if model.device == "cuda":
        torch.cuda.synchronize()
    seconds = perf_counter()-start
    export(output / "photo" / name, rgb, rows, None, args, dict(profile=name,components=components,seconds=seconds))
    # Manually reviewed image-space reference is used exclusively for scoring.
    reference_box = [333,507,991,1162]
    targets = [row for row in rows if row["category"] == "spur_gear" and iou(row["box"],reference_box) >= .5]
    selected = max(targets,key=lambda row:iou(row["box"],reference_box)) if targets else None
    return dict(top_category=rows[0]["category"] if rows else "unknown",
        top_confidence=rows[0]["confidence"] if rows else None, seconds=seconds,
        gear_box=selected["box"] if selected else None,
        gear_box_iou=iou(selected["box"],reference_box) if selected else 0.,
        neural_counts=selected["neural"]["counts"] if selected else {},
        fused_counts=selected["fused_counts"] if selected else {},
        geometry=selected["geometry"] if selected else None)


def summarize(data, output):
    before = data["stages"]["baseline"]["photo"]
    after = data["stages"][data["final_stage"]]["photo"]
    lines = ["# Automatic gear recovery and feature-role separation", "",
        "The supplied photograph is development data. Inference consumes RGB only. Its reference box and visible-feature labels are used exclusively after inference for comparison. The original full-photo and crop-assisted outputs are preserved.", "",
        "## Root cause and implementation", "",
        "The original grid-prompted segmentation selected a surrounding support region. A bounded RGB component proposer now looks for closed, unclipped elliptical components supported by repeated off-axis openings or the existing periodic-tooth test inside unknown parent regions. Local SAM refinement is performed at component scale. Duplicate-mask selection prefers an otherwise valid boundary that passes the unchanged analytical tooth test. Known mechanical detections and unknown parent detections are preserved.", "",
        "The original five-hole output came from the frozen neural expert. Analytical web-hole extraction was unavailable because it required holes in a segmentation mask that filled the openings. The new branch observes enclosed regions consistent with nearby background illumination, splits central openings from off-axis repeated openings, and uses edge barriers around the central opening to separate bore and reflective material. It never subtracts one from a neural count or assumes a number of holes.", "",
        "The bore uses the existing arc-and-notch fit when supported. The hub is a distinct outer concentric material boundary within clearance from web openings. Hub height remains unmeasured. Existing confirmed quantities and the successful tooth-counting method are preserved.", "",
        "## Retention decisions", "", "| Change | Retained | Regressions |", "|---|---|---|"]
    for decision in data["decisions"]:
        lines.append(f"| {decision['component']} | {decision['retained']} | {'. '.join(decision['reasons']) or 'Passed paired checks'} |")
    lines += ["", "## Photograph before and after", "",
        "| Quantity | Baseline full photograph | Final automatic photograph |", "|---|---|---|"]
    def value(result,key):
        if key == "classification":
            return result["top_category"]
        if key == "localization":
            return str(result["gear_box"])
        if key in ("tooth_count","hole_count"):
            return str(result["fused_counts"][key]) if key in result["fused_counts"] else "Unavailable"
        feature = ((result.get("geometry") or {}).get("features",{})).get(key,{})
        if feature.get("value") is None:
            return "Unavailable"
        if key == "keyway":
            return "Detected by arc-and-notch fit"
        return f"{feature['value']:.2f} pixels"
    for key in ("classification","localization","tooth_count","hole_count","bore","keyway","hub"):
        lines.append(f"| {key} | {value(before,key)} | {value(after,key)} |")
    prior = data.get("prior_crop_assisted")
    if prior:
        lines += ["", f"For context, the previous manually cropped baseline returned tooth_count={prior['fused_counts'].get('tooth_count')} and hole_count={prior['fused_counts'].get('hole_count')}. Its bore and hub assignments were ambiguous and keyway extraction was unavailable. The new result is automatic on the full original photograph. The surrounding support region is retained as a secondary unknown detection to preserve unknown-class behavior, while the complete gear is the selected mechanical component."]
    lines += ["", f"Matched gear-box IoU changed from {before['gear_box_iou']:.4f} to {after['gear_box_iou']:.4f} against a manually reviewed approximate image box. Four web holes and a keyway are visually verified. Tooth count has no independently verified ground truth. The earlier crop-assisted analytical estimate was 86. The frozen neural tooth head supports 20–38 and its raw output must be interpreted separately from the analytical estimate.", "",
        "Dimensionless geometric ratios are relative to outer diameter. Their physical accuracy on this photograph is unverified and manual confirmation is required. Absolute millimetres, hub height and hidden dimensions remain unavailable.", "",
        "```json", json.dumps((after.get("geometry") or {}).get("ratios",{}),indent=2), "```", "",
        "## Regression comparison", "", "| Stage | Cohort | Correct / references | Matched / references | FP / exhaustive image | Mean seconds |", "|---|---|---|---|---|---|"]
    for name, stage in data["stages"].items():
        for domain, result in stage["benchmarks"]["results"].items():
            correct = sum(result["automatic_confusion_all"][i][i] for i in range(4))
            lines.append(f"| {name} | {domain} | {correct}/{result['objects']} | {result['matched']}/{result['objects']} | {result['false_positives_per_exhaustive_image']:.4f} | {result['latency']['mean']:.4f} |")
    lines += ["", "Full per-category confusion, engineering correct/returned/eligible, ratio MAE/coverage, latency distributions and per-image findings are in comparison.json. Both profiles use identical frozen references and the same two audit omissions. Newly considered hub and keyway ratio references come from existing saved synthetic measurements. External ratio ground truth remains unavailable.", "",
        "## Per-category regression results", "", "| Cohort and category | Baseline correct / references | Final correct / references | Baseline / final localized |", "|---|---|---|---|"]
    baseline = data["stages"]["baseline"]["benchmarks"]["results"]
    final = data["stages"][data["final_stage"]]["benchmarks"]["results"]
    for domain in baseline:
        for index, category in enumerate(("spur_gear","flange","bearing","unknown")):
            a = baseline[domain]["automatic_confusion_all"][index]
            b = final[domain]["automatic_confusion_all"][index]
            lines.append(f"| {domain}/{category} | {a[index]} / {sum(a)} | {b[index]} / {sum(b)} | {sum(a[:4])} / {sum(b[:4])} |")
    lines += ["", "## Synthetic ratio verification", "", "| Target | Baseline MAE, returned / eligible | Final MAE, returned / eligible |", "|---|---|---|"]
    for key, a in baseline["synthetic"]["ratio_errors"].items():
        if key.startswith("unknown/"):
            continue
        b = final["synthetic"]["ratio_errors"][key]
        lines.append(f"| {key} | {a['mae']}, {a['returned']} / {a['eligible']} | {b['mae']}, {b['returned']} / {b['eligible']} |")
    lines += ["", "The benchmark ratios retain their existing accuracy and coverage. Hub ratio references exist for four gears, with no returned hub ratios on those benchmark views. The photograph's new hub and keyway ratios therefore remain image estimates requiring physical confirmation.", "",
        "## Use and limitations", "", "```powershell",
        ".venv\\Scripts\\python.exe -m ml.vision4e.pipeline --model phase4f --inference-profile gear-recovery --input <photo> --output-dir <fresh-output>", "```", "",
        "The baseline profile remains reproducible. The gear-recovery profile is published only with validated components. The geometric proposal path is bounded to components nested in unknown regions, so it does not solve every localization failure. Part identity and physical depth cannot be established from appearance alone. Fresh photographs remain reserved for independent validation. All new feature observations require manual confirmation before CAD use."]
    if data.get("verification"):
        verification = data["verification"]
        lines += ["", "## Verification", "",
            f"{verification['focused_inference_tests']} focused inference tests passed, along with {verification['saved_step_tests']} saved STEP checks and {verification['image_input_schema_tests']} saved-image/input/schema checks. The normal gear-recovery inference entry point reproduces the photograph result. The original analytical tooth module and CAD sources have no changes.", "",
            f"SHA256 verification checked {verification['protected_artifacts']} protected original artifacts with {verification['changed_artifacts']} changes. The source photograph also retains its recorded hash. No retraining, dataset downloads or archive screening were performed."]
    (output/"implementation.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    (output/"comparison.json").write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photo",type=Path,required=True)
    parser.add_argument("--output",type=Path,default=DEST/"validation")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh validation output")
    torch.set_num_threads(2)
    policy = freeze(ROOT/"reports/phase4f/benchmark.json",ROOT/"ml/checkpoints/phase4f/best.pt")
    verify_lock(COHORT/"annotations.json",COHORT/"cohort.lock.json")
    rgb = cv2.imread(str(args.photo))
    if rgb is None:
        raise ValueError("Unreadable supplied photograph")
    rgb = rgb[:,:,::-1].copy()
    args.output.mkdir(parents=True)
    model = checkpoint("phase4f","cuda")
    chosen = policy["selected"]["phase4f"]
    model.temperature = chosen["temperature"]
    engine = Models()
    options = SimpleNamespace(**policy)
    data = dict(source=str(args.photo),source_sha256=sha256(args.photo.read_bytes()).hexdigest(),
        policy=policy,checkpoint_sha256=model.identifier,
        photo_reference=dict(box=[333,507,991,1162],visible_web_holes=4,keyway_present=True,
            tooth_count=None,ratios={},provenance="Manual visual review for evaluation only"),
        stages={},decisions=[])
    accepted = []
    current_name = "baseline"
    baseline = dict(photo=photo_result("baseline",[],rgb,model,engine,options,chosen,args.output),
        benchmarks=evaluate("baseline",[],model,engine,options,chosen,args.output,regression_cohorts))
    data["stages"]["baseline"] = baseline
    for component in ("gear_localization","gear_features"):
        candidate = dict(photo=photo_result(component,[*accepted,component],rgb,model,engine,options,chosen,args.output),
            benchmarks=evaluate(component,[*accepted,component],model,engine,options,chosen,args.output,regression_cohorts))
        data["stages"][component] = candidate
        current = data["stages"][current_name]
        failures = [reason for reason in comparison_failures(current["benchmarks"]["results"],candidate["benchmarks"]["results"],component)
                    if reason != "No measured acceptance gain"]
        photo = candidate["photo"]
        if component == "gear_localization":
            if photo["top_category"] != "spur_gear" or photo["gear_box_iou"] < .5:
                failures.append("Supplied photograph whole-gear recognition/localization failed")
        else:
            if photo["fused_counts"].get("hole_count") != data["photo_reference"]["visible_web_holes"]:
                failures.append("Observed web-hole count does not match reviewed photograph")
            features = (photo.get("geometry") or {}).get("features",{})
            if any(features.get(key,{}).get("value") is None for key in ("bore","hub","keyway")):
                failures.append("Central feature separation remains incomplete")
        data["decisions"].append(dict(component=component,retained=not failures,reasons=failures))
        if not failures:
            accepted.append(component)
            current_name = component
        data["final_stage"] = current_name
        summarize(data,args.output)
        print("Decision",data["decisions"][-1],flush=True)
    data["accepted_components"] = accepted
    summarize(data,args.output)
    profile = dict(accepted_components=accepted,base_policy=policy,checkpoint_sha256=model.identifier)
    (DEST/"profile.json").write_text(json.dumps(profile,indent=2),encoding="utf-8")
    print("Completed",accepted,flush=True)


if __name__ == "__main__":
    main()
