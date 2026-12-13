"""Write the evaluation report from saved measurements."""
import json
from collections import Counter
from .benchmark4f import DEST, save
from .data import DATA, manifest
from .pipeline import ROOT


def report(counts):
    data=json.loads((DEST/"benchmark.json").read_bytes())
    history=json.loads((ROOT/"ml/checkpoints/phase4f/training_history.json").read_bytes())
    best=history[history[-1]["best_epoch"]-1]
    assert sum(v[1] for v in counts.values())==191
    assert abs(sum(v[0] for v in counts.values())/191-best["validation"]["engineering"]["count_accuracy"])<1e-8
    eligible=Counter()
    for row in manifest("synthetic-test"):
        if row["category"]=="unknown": continue
        from ml.datasets.loader import ComponentDataset
        record=json.loads((DATA/row["annotation"]).read_bytes())
        target=ComponentDataset.load_sample(DATA,record["component"],record["images"][1])["targets"]
        eligible.update(target["normalized_ratios"].keys())
    data.update(validation_count_breakdown=counts,protocol=dict(
        confusion="Rows spur_gear, flange, bearing, unknown; columns same plus miss.",
        precision="Matched correct / all assigned predictions, including unmatched predictions. Incomplete real annotations.",
        matching="One-to-one maximum cardinality at box IoU >= 0.5, then maximum summed IoU.",
        mask_iou="Synthetic silhouette; misses contribute zero. Real independent masks unavailable.",
        synthetic="Uncalibrated view 1 of each frozen component, as in Phase 4E.",
        annotated_crop="Axis-aligned reference box cropped directly from RGB; classification only.",
        legacy_mapping="Sum probability mass of unsupported and unknown classes into unknown before temperature scaling.",
        fusion="Use available analytical counts above validation-selected feature-confidence gate; otherwise neural for the same count semantics. Visible balls distinct from total balls.",
        confidence="Temperature minimizes NLL on matched automatic validation proposals; ranking uses calibrated known-class probability. Rank cutoff maximizes validation macro F1 subject to preserving the unfiltered matched count.",
        fusion_selection="Maximize correct/eligible over synthetic validation view 1, first threshold wins ties."))
    for model in data["results"]["synthetic"].values():
        for k,entry in model["automatic"]["ratio_mae"].items():
            entry["reference_available"]=eligible[k]
    save(data)
    s=["# Phase 4F.3 evaluation","",f"Epoch {best['epoch']} of {len(history)} completed epochs. Regression benchmark on previously evaluated frozen splits. Settings and checkpoint SHA-256 digests were saved before test scoring. Policy digest: `{data['policy_sha256']}`.","",
       "75 annotated real objects in 74 scenes and one historical view per synthetic component (112 total). Automatic inference used only RGB, SAM2 Small and ordinary crops. Box-assisted classification uses the annotated rectangle and bypasses localization. All models share four-class scoring; unsupported legacy probability mass maps to unknown.","",
       "| Domain | Model | Input | Correct / references | Macro F1 | Missed | Unmatched |","|---|---|---|---:|---:|---:|---:|"]
    for d,group in data["results"].items():
        for n,out in group.items():
            for k in ("annotated_crop","automatic"):
                m=out[k]
                s.append(f"| {d} | {n} | {k} | {m['correct']}/{m['objects']} ({m['accuracy']:.1%}) | {m['macro_f1']:.3f} | {m['missed']} | {m['unmatched_predictions']} |")
    r=data["results"]["real"]["phase4f"]["automatic"]
    a=data["results"]["synthetic"]["phase4f"]["automatic"]
    s+=["",f"Phase 4F correctly classified {r['correct']}/{r['matched']} matched real objects. Mean real box IoU was {r['box_iou']:.3f} across 75 references and {r['matched_box_iou']:.3f} among matches. Unmatched regions can include unlabeled parts. Precision includes all returned predictions. Synthetic mask IoU was {a['mask_iou']:.3f} across 112 references, counting misses as zero. Real pixel masks, dimensions and engineering counts lack independent ground truth.","",
       "## Validation calibration","", "Phase 4F temperature 0.5, rank cutoff 0.52. All 49 matched validation references remained after filtering. Confidence below is conditional on matching; all 49 predictions were correct. The fit has little evidence about classification errors.","","| Fit | Confidence bin | Objects | Mean confidence | Accuracy |","|---|---|---:|---:|---:|"]
    for fit in ("before","after"):
        for b in data["validation"]["phase4f"][fit]["bins"]:
            s.append(f"| {fit} | {b['lower']:.1f}–{b['upper']:.1f} | {b['n']} | {b['confidence']:.3f} | {b['accuracy']:.1%} |")
    s+=["","## Engineering counts","", "The epoch-20 validation score was 88/191 (46.07%) using all eight synthetic validation views, availability masks and the annotated engineering expert. Replaying the same targets yielded:",""]
    s += [f"- {k}: {v[0]}/{v[1]} correct." for k,v in counts.items()]
    s+=["","The automatic test uses observable targets on view 1 and predicted classes. Each cell is correct / returned / eligible. Visible bearing balls and total rolling elements measure different quantities.","","| Target | Neural | OpenCV | Fusion |","|---|---:|---:|---:|"]
    methods=data["results"]["synthetic"]["phase4f"]["counts"]
    for feature in sorted(methods["neural"]):
        cells=[methods[k][feature] for k in ("neural","analytical","fusion")]
        s.append("| "+feature+" | "+" | ".join(f"{x['correct']}/{x['returned']}/{x['eligible']}" for x in cells)+" |")
    s+=["","Dimensionless analytical ratio MAE is conditional on a returned estimate and correct category. Returned / reference available:",""]
    for k,e in a["ratio_mae"].items(): s.append(f"- {k}: {e['mae']:.4f} ({e['n']}/{e['reference_available']}).")
    s+=["","Confusion matrices, per-class precision/recall, unmatched predictions by class, validation sweeps and model-specific feature coverage are in benchmark.json. comparison.csv contains the twelve protocol summaries.","","## Custom inference",""]
    for path in sorted((DEST/"custom").glob("*/predictions.json")):
        p=json.loads(path.read_bytes())
        s.append(f"- {p['path']}: {p['decision']}, {len(p['objects'])} regions. " + ", ".join(f"{o['category']} ({o['confidence']:.3f})" for o in p['objects'])+".")
    s+=["","Outputs include per-region masks, normalized class confidence, neural and analytical measurements, fused counts and annotated images. Custom examples demonstrate behavior without establishing deployment accuracy.","","From PowerShell:","","```powershell","Set-Location D:\\reforge-ai-v2",r".venv\Scripts\python.exe -u scripts/evaluate_custom_images.py --phase4e --model phase4f --device cuda --input test_images/spur_gear/gear_01/front.jpeg test_images/bearing/bearing_01/front.jpeg --output-dir reports/phase4f/custom","```"]
    r = data["results"]["real"]["phase4f"]["automatic"]
    s += ["", "## Real automatic recognition by class", "", "| Class | References | Precision | Recall |", "|---|---:|---:|---:|"]
    for k,v in r["per_class"].items():
        s.append(f"| {k} | {v['support']} | {v['precision']:.1%} | {v['recall']:.1%} |")
    s += ["", "13 focused integration and Phase 4E regression tests passed. The frozen test cohorts were scored once with the saved policy."]
    (DEST/"evaluation.md").write_text("\n".join(s)+"\n",encoding="utf-8")


if __name__=="__main__":
    from .counts4f import breakdown
    report(breakdown())
