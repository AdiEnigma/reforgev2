"""Evaluate photographs of individual components with an existing checkpoint."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.datasets.loader import CLASSES
from ml.evaluation.classification import fraction
from ml.evaluation.custom_metrics import (comparisons, error_summary, geometry, preview_and_consistency,
                                          read_json, segmentation)
from ml.inference.cad_export import export_prediction
from ml.inference.predictor import Predictor

FORMATS = {".jpg", ".jpeg", ".png", ".webp"}


def photos(folder):
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in FORMATS)


def discover(path):
    if path.is_file():
        if path.suffix.lower() not in FORMATS:
            raise ValueError("Unsupported input image type")
        return [(path.parent, [path])]
    if not path.is_dir():
        raise ValueError(f"Missing input: {path}")
    if path.name in CLASSES:
        categories = [path]
    elif photos(path):
        return [(path, photos(path))]
    else:
        categories = [path/c for c in CLASSES if (path/c).is_dir()]
    components = []
    for category in categories:
        if photos(category):
            raise ValueError(f"Place loose images in separate component folders under {category}")
        for folder in sorted(category.iterdir()):
            if folder.is_dir() and (images := photos(folder)):
                components.append((folder, images))
    return components


def calibration(folder, images, override):
    path = override or folder/"calibration.json"
    if not path.exists() and not override:
        return None
    data = read_json(path)
    if isinstance(data, dict) and "views" in data:
        return [data["views"].get(p.name, {}) for p in images]
    if isinstance(data, dict) and len(images) == 1:
        return [data]
    if isinstance(data, list) and len(data) == len(images):
        return data
    raise ValueError("Calibration requires a views mapping keyed by filename or one entry per input")


def json_value(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=json_value, allow_nan=False), encoding="utf8")


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def ranking(result):
    probs = result["category_probabilities"]
    return dict(confidence=probs[result["predicted_category"]],
                top_3=sorted(probs.items(), key=lambda pair: -pair[1])[:3])


def save_view(folder, path, view, result):
    for key in ("semantic_mask", "object_mask"):
        Image.fromarray(view[key].astype("uint8") * (255 if key == "object_mask" else 1)).save(folder/f"{path.name}.{key}.png")
    with Image.open(path) as im:
        rgb = np.array(im.convert("RGB"))
    mask = view["object_mask"]
    rgb[mask] = rgb[mask]*.65 + np.array([35,200,125])*.35
    annotated = Image.fromarray(rgb)
    ImageDraw.Draw(annotated).text((6,6), f"{result['predicted_category']} {result['confidence']:.3f}",
                                   fill="white", stroke_width=1, stroke_fill="black")
    annotated.save(folder/f"{path.name}.annotated.png")


def reconstruct(result, folder):
    import cadquery as cq
    shape = None
    data = dict(geometry_solver_success=bool(result.get("recipe")), cad_solver_success=False,
                step_exported=False, step_reimport_valid=None, stl_exported=False,
                topology_valid=None, valid_solid_count=None, volume=None, positive_volume=None,
                volume_units="mm^3" if result["scale_status"]=="calibrated" else "nominal CAD units^3")
    if data["geometry_solver_success"]:
        try:
            shape = export_prediction(result, folder/"model.step")
            data.update(cad_solver_success=True, step_exported=True, step_reimport_valid=True,
                        topology_valid=shape.isValid(), valid_solid_count=len(shape.Solids()),
                        volume=shape.Volume(), positive_volume=shape.Volume()>0)
            cq.exporters.export(shape, str(folder/"model.stl"))
            data["stl_exported"] = True
        except Exception as exc:
            (folder/"model.stl").unlink(missing_ok=True)
            data["error"] = str(exc)
    data.update(status=result["reconstruction_status"], assumptions=result.get("recipe_assumptions", []),
                unresolved=result.get("unresolved_features", []), diagnostics=result["reconstruction_diagnostics"])
    return shape, data


def evaluate(model, checkpoint, folder, images, target, override, folder_label):
    start = time.perf_counter()
    evidence = calibration(folder, images, override)
    views = model.predict_views(images, evidence)
    fused = model.fuse(views)
    fused.update(ranking(fused))
    individual = {}
    for image, view in zip(images, views):
        single = model.fuse([view]) if len(views)>1 else dict(fused)
        single.update(ranking(single))
        individual[image.name] = single
    inference = time.perf_counter()-start
    for image, view in zip(images, views):
        save_view(target, image, view, individual[image.name])
    tick = time.perf_counter()
    shape, cad = reconstruct(fused, target)
    export_time = time.perf_counter()-tick
    write_json(target/"predictions.json", dict(per_image=individual, fused=fused))
    write_json(target/"reconstruction.json", cad)
    # All independent labels, masks, camera poses and CAD are opened after prediction and export.
    reference_issue = None
    try:
        truth = read_json(folder/"ground_truth.json") if (folder/"ground_truth.json").exists() else {}
        if not isinstance(truth,dict) or any(not isinstance(truth.get(k,{}),dict)
                for k in ("dimensions_mm","additional_measurements_mm","feature_counts")):
            raise ValueError("Expected an object with named dimension and count mappings")
    except (ValueError,OSError) as exc:
        truth = {}
        reference_issue = f"Invalid ground_truth.json: {exc}"
    label = folder_label or truth.get("category")
    if label is not None and label not in CLASSES:
        reference_issue = f"Invalid evaluation label {label!r}"
        label = None
    pred = fused["predicted_category"]
    excluded = {s.get("feature") for s in fused["scale_observations"] if s.get("scale_mm") is not None}
    actual_dims = {**truth.get("additional_measurements_mm",{}), **truth.get("dimensions_mm",{})}
    actual_counts = dict(truth.get("feature_counts",{}))
    # Existing photo cases use these alternative measurement names.
    aliases = ({"bore_diameter":"inner_diameter","thickness":"width",
                "inner_ring_outer_diameter":"inner_ring_od","outer_ring_inner_diameter":"outer_ring_id"}
               if label=="bearing" else {})
    if label=="spur_gear":
        aliases = {"lightening_hole_diameter":"hole_diameter"}
        for old,new in (("teeth","tooth_count"),("lightening_holes","hole_count")):
            if old in actual_counts and new not in actual_counts:
                actual_counts[new] = actual_counts.pop(old)
    for old,new in aliases.items():
        if old in actual_dims and new not in actual_dims:
            actual_dims[new] = actual_dims.pop(old)
    dimensions = comparisons(actual_dims, fused["physical_parameters"], excluded)
    counts = comparisons(actual_counts, fused["discrete_parameters"], counts=True)
    if label and label != pred:
        for row in dimensions + counts:
            if row["actual"] is not None and row["predicted"] is not None:
                row.update(absolute_error=None, percentage_error=None,
                           reason="Different categories have different feature definitions")
    write_csv(target/"dimensions.csv", dimensions, ["parameter","actual","predicted","absolute_error","percentage_error","reason"])
    metrics = dict(component=folder.name, images=[p.name for p in images], view_count=len(images),
                   checkpoint=str(checkpoint), sha256=model.identifier, expected=label, predicted=pred,
                   confidence=fused["confidence"], top_3=fused["top_3"], correct=pred==label if label else None,
                   view_agreement=fraction(sum(p["predicted_category"]==pred for p in individual.values()),len(images)),
                   calibration=fused["calibration_mode"], scale=fused["scale_status"], dimensions_mm=dimensions,
                   reference_notes=truth.get("notes"), reference_issue=reference_issue, solver=model.solver_mode,
                   feature_counts=counts, dimension_scores=error_summary(dimensions), count_scores=error_summary(counts,True),
                   segmentation=segmentation(images,views), reconstruction=cad,
                   geometry=geometry(folder,shape,fused["scale_status"]=="calibrated"),
                   silhouette_self_consistency=preview_and_consistency(shape, images, views, target, fused["scale_status"]=="calibrated"),
                   inference_seconds=inference, reconstruction_export_seconds=export_time)
    if truth.get("category") and folder_label and truth["category"] != folder_label:
        metrics["label_warning"] = "Folder and ground-truth labels disagree. Folder label used."
    metrics["total_seconds"] = time.perf_counter()-start
    write_json(target/"metrics.json", metrics)
    return metrics


def summary(group, rows):
    completed = [r for r in rows if "error" not in r]
    labeled = [r for r in rows if r.get("expected") is not None]
    scored = [r for r in completed if r["correct"] is not None]
    correct = sum(r["correct"] for r in scored)
    out = dict(group=group, components=len(rows), completed=len(completed), labeled=len(labeled),
               classified_labeled=len(scored), correct=correct, accuracy=fraction(correct,len(scored)),
               verified_cad=sum(r["reconstruction"]["cad_solver_success"] for r in completed))
    for field, prefix in (("dimensions_mm","dimension"), ("feature_counts","count")):
        values = [v for r in completed for v in r[field]]
        out.update({prefix+"_"+k:v for k,v in error_summary(values,prefix=="count").items()})
    for key in ("object_iou","dice_f1","precision","recall","semantic_miou"):
        values = [r["segmentation"][key] for r in completed if r["segmentation"][key] is not None]
        out[key+"_component_mean"] = fraction(sum(values),len(values))
        out[key+"_n"] = len(values)
    for mode in ("normalized","physical_mm"):
        for key in ("volumetric_iou","chamfer","volume_absolute_relative_error"):
            values = [r["geometry"][mode][key] for r in completed if r["geometry"][mode] and r["geometry"][mode][key] is not None]
            out[mode+"_"+key] = fraction(sum(values),len(values))
            out[mode+"_"+key+"_n"] = len(values)
    return out


def display(value):
    if value is None:
        return "N/A"
    if isinstance(value,float):
        return f"{value:.5g}"
    return str(value)


def report(row, destination):
    print(f"\n{destination}  ({row['view_count']} views: {', '.join(row['images'])})")
    print(f"Checkpoint {row['checkpoint']}  SHA-256 {row['sha256']}")
    print(f"Expected {display(row['expected'])} | predicted {row['predicted']} | score {row['confidence']:.4f} | correct {display(row['correct'])}")
    print("Top 3", ", ".join(f"{name} {score:.3f}" for name,score in row["top_3"]))
    print(f"Calibration {', '.join(row['calibration'])} | scale {row['scale']}")
    for field in ("dimensions_mm","feature_counts"):
        print(field + "   actual / predicted / absolute error / percentage error")
        for item in row[field]:
            print("  ", item["parameter"], " / ".join(display(item[k]) for k in ("actual","predicted","absolute_error","percentage_error")),
                  item["reason"] or "")
        if not row[field]:
            print("   N/A (no reference or prediction)")
    def fields(title, values, names):
        print(title, " | ".join(f"{k} {display(values.get(k))}" for k in names.split()))
    fields("Dimensions",row["dimension_scores"],"matched references mae rmse mape mape_n")
    fields("Counts",row["count_scores"],"matched references exact_accuracy mae")
    seg = row["segmentation"]
    print("Reference masks", seg["reference_views"], "of", seg["views"], "views")
    fields("Segmentation",seg,"object_iou dice_f1 precision recall semantic_miou")
    if any(seg[k] is None for k in ("object_iou","dice_f1","precision","recall","semantic_miou")):
        print("  N/A:",seg["undefined_reason"])
    cad = row["reconstruction"]
    fields("Reconstruction",cad,"status geometry_solver_success cad_solver_success")
    fields("CAD",cad,"valid_solid_count topology_valid volume volume_units step_exported step_reimport_valid stl_exported")
    for message in cad["assumptions"] + cad["unresolved"] + cad["diagnostics"] + seg["issues"]:
        print("  ",message)
    for key in ("normalized","physical_mm"):
        values = row["geometry"][key]
        if values:
            fields(key,values,"volumetric_iou chamfer volume_absolute_relative_error bounding_dimension_mae")
        else:
            print(key, "N/A", row["geometry"].get("reason","Unavailable"))
    print("Silhouette self-consistency",row["silhouette_self_consistency"])
    for message in (cad.get("error"),row.get("reference_issue"),row.get("label_warning")):
        if message:
            print(message)
    print("Seconds", " | ".join(f"{k} {row[k]:.3f}" for k in ("inference_seconds","reconstruction_export_seconds","total_seconds")))
    print("Files", ", ".join(sorted(p.name for p in destination.iterdir() if p.is_file())))


def publish(stage, dest):
    # Only retire files from an earlier CLI report, with bounded artifact names.
    dest.mkdir(parents=True, exist_ok=True)
    if (dest/"metrics.json").is_file():
        old = read_json(dest/"metrics.json")
        names = {"model.step","model.stl","preview.png","predictions.json","dimensions.csv","reconstruction.json"}
        for image in old.get("images", []):
            if Path(image).name == image:
                names.update(f"{image}.{suffix}.png" for suffix in ("object_mask","semantic_mask","annotated","silhouette"))
        for name in names:
            if not (stage/name).exists():
                (dest/name).unlink(missing_ok=True)
    for path in stage.iterdir():
        path.replace(dest/path.name)


def run(checkpoint, output, jobs, args):
    model = Predictor.from_checkpoint(checkpoint,args.device)
    model.solver_mode = args.solver
    rows = []
    output.mkdir(parents=True, exist_ok=True)
    for folder, images in jobs:
        label = folder.parent.name if folder.parent.name in CLASSES else None
        component = images[0].stem if args.input.is_file() and not label else folder.name
        dest = output/(label or "unlabeled")/component
        try:
            with TemporaryDirectory(dir=output) as tmp:
                stage = Path(tmp)
                row = evaluate(model, checkpoint, folder, images, stage, args.calibration, label)
                publish(stage, dest)
            report(row,dest)
        except Exception as exc:
            row = dict(component=component, images=[p.name for p in images], expected=label,
                       checkpoint=str(checkpoint),sha256=model.identifier,error=f"{type(exc).__name__}: {exc}")
            with TemporaryDirectory(dir=output) as tmp:
                stage = Path(tmp)
                write_json(stage/"metrics.json",row)
                publish(stage,dest)
            print(f"{folder}: {row['error']}",file=sys.stderr)
        rows.append(row)
    groups = sorted({r.get("expected") or "unlabeled" for r in rows})
    table = [summary(g,[r for r in rows if (r.get("expected") or "unlabeled")==g]) for g in groups]
    table.append(summary("overall",rows))
    write_json(output/"summary.json",dict(checkpoint=str(checkpoint),sha256=model.identifier, groups=table,components=rows))
    write_csv(output/"summary.csv",table,table[0].keys())
    print("\nCategory          Done/total   Correct/labeled predictions   Accuracy   Valid CAD")
    for r in table:
        print(f"{r['group']:17} {r['completed']}/{r['components']:<11} {r['correct']}/{r['classified_labeled']:<25} {display(r['accuracy']):10} {r['verified_cad']}")
    return all("error" not in r for r in rows)


def main():
    if "--phase4e" in sys.argv:
        from ml.vision4e.pipeline import main as vision
        return vision()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path,default=ROOT/"ml/checkpoints/phase4b-hybrid/best.pt")
    parser.add_argument("--compare-checkpoint",type=Path)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"test_results")
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--solver",choices=("neural","analytical","optimized"),default="analytical")
    parser.add_argument("--calibration",type=Path)
    args = parser.parse_args()
    args.input = args.input.resolve()
    try:
        jobs = discover(args.input)
    except ValueError as exc:
        parser.error(str(exc))
    if not jobs:
        parser.error("No component photographs found")
    for folder, _ in jobs:
        if (not args.input.is_file() and args.output_dir.resolve().is_relative_to(args.input)
                or folder.is_relative_to(args.output_dir.resolve())):
            parser.error("Use separate input and output directories")
    ok = run(args.checkpoint,args.output_dir,jobs,args)
    if args.compare_checkpoint:
        ok = run(args.compare_checkpoint,args.output_dir/"comparison",jobs,args) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
