"""Supplement the paired benchmark with leakage checks and a human-readable report."""
import csv
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import numpy as np

from synthetic_benchmark import ROOT, OUT, DATA, CLASSES, Predictor, write_json


def integrity():
    checks=[]
    src=next(iter(sorted((DATA/"bearing").iterdir())))
    for ck in ("phase4b-hybrid","phase2b-lite"):
        model=Predictor.from_checkpoint(ROOT/"ml/checkpoints"/ck/"best.pt","cuda")
        with TemporaryDirectory() as tmp:
            a=Path(tmp)/"bearing"/src.name
            shutil.copytree(src,a)
            def predict(folder):
                images=sorted(folder.glob("*.webp"))
                cal=json.loads((folder/"calibration.json").read_bytes())["views"]
                views=model.predict_views(images,[cal[p.name] for p in images])
                from scripts.evaluate_custom_images import json_value
                return json.dumps(model.fuse(views),default=json_value,sort_keys=True),[v[k].tobytes() for v in views for k in ("object_mask","semantic_mask")]
            baseline=predict(a)
            for name in ("ground_truth.json","reference.step","cameras.json","source.json"): (a/name).unlink()
            shutil.rmtree(a/"masks")
            removed=predict(a)==baseline
            b=Path(tmp)/"bracket"/src.name
            b.parent.mkdir()
            a.rename(b)
            renamed=predict(b)==baseline
            checks.append(dict(checkpoint=ck,id=src.name,references_removed=removed,category_changed=renamed))
            assert removed and renamed
    write_json(OUT/"independence.json",checks)


def report():
    def read(name):
        with (OUT/(name+".csv")).open() as f: return list(csv.DictReader(f))
    rows=read("specimen_metrics")
    lines=["","## Source specimens",""]
    for cat in CLASSES:
        lines.append("- "+cat+" — "+", ".join(f"[{d.name}](../synthetic_test/{cat}/{d.name}/source.json)" for d in sorted((DATA/cat).iterdir())))
    lines+=["","## Clean multi-view results","","|Checkpoint|Category|Correct / attempted|Verified CAD / attempted|Object IoU|Semantic mIoU|Normalized CAD IoU (n)|","|---|---|---|---|---|---|---|"]
    for r in read("category_metrics"):
        if r["scenario"]=="multi":
            lines.append("|{checkpoint}|{group}|{correct}/{components}|{verified_cad}/{components}|{object_iou_component_mean}|{semantic_miou_component_mean}|{normalized_volumetric_iou} ({normalized_volumetric_iou_n})|".format(**r))
    lines+=["","## Bearing interference","","|Checkpoint|Front view condition|Correct / attempted|Unknown decisions|Mean object IoU|","|---|---|---|---|---|"]
    for ck in ("phase4b-hybrid","phase2b-lite"):
        for s in ("single","size80","size50","size25","size10","offcenter","background","brightness_contrast","shadow_blur","rotation"):
            sel=[r for r in rows if r["checkpoint"]==ck and r["expected"]=="bearing" and r["scenario"]==s]
            scores=[float(r["object_iou"]) for r in sel if r["object_iou"]]
            lines.append(f"|{ck}|{s}|{sum(r['predicted']=='bearing' for r in sel)}/{len(sel)}|{sum(r['predicted']=='unknown' for r in sel)}|{np.mean(scores):.3f}|")
    lines+=["","## Best and worst scored clean multi-view reconstructions",""]
    for ck in ("phase4b-hybrid","phase2b-lite"):
        scored=sorted((r for r in rows if r["checkpoint"]==ck and r["scenario"]=="multi" and r["cad_iou"]),key=lambda r:float(r["cad_iou"]))
        for label,r in zip(("Lowest","Highest"),(scored[0],scored[-1])):
            path="/".join([ck,"multi",r["expected"],r["component"]])
            lines.append(f"- {ck}, {label}: [{r['component']} preview]({path}/preview.png), normalized IoU {float(r['cad_iou']):.3f}.")
    lines+=["","## Clean multi-view failures",""]
    from collections import Counter
    for ck in ("phase4b-hybrid","phase2b-lite"):
        clean=[r for r in rows if r["checkpoint"]==ck and r["scenario"]=="multi"]
        errors=Counter((r["expected"],r["predicted"]) for r in clean if r["expected"]!=r["predicted"])
        status=Counter(r["status"] for r in clean)
        lines.append(f"- {ck}: reconstruction outcomes {dict(status)}. Classification errors {dict(errors)}.")
    manifests=[json.loads(p.read_bytes()) for p in sorted(DATA.glob("*/*/source.json"))]
    configs={}
    for ck in ("phase4b-hybrid","phase2b-lite"):
        sample=json.loads(next((OUT/ck/"multi").glob("*/*/metrics.json")).read_bytes())
        configs[ck]=dict(path=sample["checkpoint"],sha256=sample["sha256"],solver=sample["solver"],device=sample["device"])
    write_json(OUT/"selection.json",dict(seed=4719,split="test",training_id_overlap=[],specimens=manifests,checkpoints=configs))
    lines+=["","## Interpretation","","All CAD means condition on an exported measurable shape. The CAD coverage columns include abstentions and failures. Unknowns are rejection targets and lack a supported reconstruction family. A calibrated multi-view entry reuses exactly the native multi-view result when scale was recovered. The calibrated directory is a subset, not an independent experiment.","","Size controls vary projected width while preserving aspect ratio and fitting the frame. Other perturbations vary one condition around size50, except shadow and blur, which are combined. Object-mask cutouts and synthetic backgrounds are controlled interventions. They cannot establish the cause of a failure on an individual photograph.","","The two original real-photo cases yielded zero correct decisions for both checkpoints: gear classified as bracket, bearing rejected. Use the bearing table to distinguish the same rejection from other misclassifications. Phase 4D should test paired real photographs at controlled framing, backgrounds and exposure, and collect independent object and semantic masks before estimating real-world accuracy.","","See independence.json for paired reference-removal and folder-rename checks. Calibration uncertainty is recorded only when supplied or quantified by the solver."]
    with (OUT/"report.md").open("a",encoding="utf8") as f: f.write("\n".join(lines))


if __name__=="__main__":
    integrity()
    if (OUT/"summary.json").exists(): report()

