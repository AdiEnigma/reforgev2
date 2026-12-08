"""Reproduce the frozen-test synthetic benchmark from the repository root."""
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml.datasets.loader import CLASSES, SEMANTICS, ComponentDataset
from ml.models.parameter_registry import CATEGORY_COUNTS, CATEGORY_RATIOS
from scripts.evaluate_custom_images import evaluate, write_json, summary
from ml.inference.predictor import Predictor

DATA = ROOT/"synthetic_test"
OUT = ROOT/"synthetic_test_results"
SEED = 4719


def link(src,dst):
    if not Path(dst).exists():
        shutil.copyfile(src,dst)


def prepare():
    ds = ComponentDataset("test")
    train = {r["component_id"] for r in ComponentDataset("train",phase2b=True,phase4a=True).index}
    rng = random.Random(SEED)
    jobs = []
    for cat in CLASSES:
        candidates = [i for i,r in enumerate(ds.index) if r["category"]==cat and r["component_id"] not in train]
        rng.shuffle(candidates)
        seen = set()
        records = []
        for i in candidates:
            rec = ds.record(i)
            c = rec["component"]
            if c["source"]=="synthetic":
                records.append((i,rec,c))
        chosen = []
        for i,rec,c in records:
            if c["subtype"] not in seen and len(chosen)<5:
                chosen.append(i)
                seen.add(c["subtype"])
        chosen += [i for i,_,_ in records if i not in chosen][:5-len(chosen)]
        for i,rec,c in records:
            if i not in chosen: continue
            cid = c["component_id"]
            folder = DATA/cat/cid
            (folder/"masks").mkdir(parents=True,exist_ok=True)
            p = c["verified_parameters"]
            dims = {}
            for key in CATEGORY_RATIOS[cat]:
                base = key.split("[")[0]
                if base not in p or not c["label_valid"].get(base,c["label_valid"].get(key,False)): continue
                val = p[base]
                if "[" in key:
                    idx = int(key.split("[")[1].split("]")[0])
                    if idx>=len(val): continue
                    val = val[idx]
                    if "." in key: val = val["xy".index(key[-1])]
                dims[key] = val
            gt = dict(category=cat,dimensions_mm=dims,feature_counts={k:p[k] for k in CATEGORY_COUNTS[cat] if k in p and c["label_valid"].get(k)})
            write_json(folder/"ground_truth.json",gt)
            cal, cameras = {},{}
            for j,v in enumerate(rec["images"]):
                name = Path(v["rgb"]).name
                link(ds.root/v["rgb"],folder/name)
                sample = ds.view(i,j)
                cal[name] = sample["inputs"]["calibration"]
                cameras[name] = dict(v["camera"],world_to_camera=(np.array(v["camera"]["world_to_camera"])@np.array(v["object_pose"])).tolist())
                for kind in ("object","semantic"):
                    Image.fromarray(sample["targets"][kind+"_mask"].astype("uint8")).save(folder/"masks"/f"{name}.{kind}.png")
            write_json(folder/"calibration.json",{"views":cal})
            write_json(folder/"cameras.json",cameras)
            write_json(folder/"source.json",dict(ds.index[i],seed=SEED,training_overlap=False,views=[v["rgb"] for v in rec["images"]],subtype=c["subtype"],presence=c["feature_presence"]))
            (folder/"reference.step").write_bytes(gzip.decompress((ds.root/c["step"]).read_bytes()))
            jobs.append(folder)
    return jobs


def perturb(folder,scenario):
    src = sorted(folder.glob("*.webp"))[0]
    dest = OUT/"controlled_inputs"/scenario/folder.parent.name/folder.name
    (dest/"masks").mkdir(parents=True,exist_ok=True)
    rgb = np.array(Image.open(src).convert("RGB"))
    masks = [np.array(Image.open(folder/"masks"/f"{src.name}.{k}.png")) for k in ("object","semantic")]
    y,x = np.where(masks[0]>0)
    h,w = rgb.shape[:2]
    size = int(scenario[4:])/100 if scenario.startswith("size") else .5
    scale = min(size*w/(np.ptp(x)+1),.94*h/(np.ptp(y)+1))
    center = ((int(x.max())+int(x.min()))/2,(int(y.max())+int(y.min()))/2)
    m = cv2.getRotationMatrix2D(center,18 if scenario=="rotation" else 0,scale)
    m[:,2] += np.array([w*(.68 if scenario=="offcenter" else .5),h*.5])-center
    masks = [cv2.warpAffine(a,m,(w,h),flags=cv2.INTER_NEAREST) for a in masks]
    canvas = cv2.warpAffine(rgb,m,(w,h))
    bg = np.full_like(rgb,195)
    if scenario=="background":
        yy,xx = np.indices((h,w))
        bg[:] = (130+60*np.sin(xx/9)*np.cos(yy/13))[:,:,None]
    canvas = np.where(masks[0][:,:,None]>0,canvas,bg)
    if scenario=="brightness_contrast": canvas = np.clip(canvas*.7+55,0,255).astype("uint8")
    if scenario=="shadow_blur":
        canvas = cv2.GaussianBlur((canvas*np.linspace(.55,1,w)[None,:,None]).astype("uint8"),(5,5),1)
    name = "front.png"
    Image.fromarray(canvas).save(dest/name)
    for k,a in zip(("object","semantic"),masks): Image.fromarray(a).save(dest/"masks"/f"{name}.{k}.png")
    for f in ("ground_truth.json","reference.step"): link(folder/f,dest/f)
    return dest,[dest/name]


def run():
    jobs = prepare()
    OUT.mkdir(exist_ok=True)
    empty = OUT/"uncalibrated.json"
    write_json(empty,{"views":{}})
    for ck in ("phase4b-hybrid","phase2b-lite"):
        path = ROOT/"ml/checkpoints"/ck/"best.pt"
        model = Predictor.from_checkpoint(path,"cuda")
        for folder in jobs:
            source = json.loads((folder/"source.json").read_bytes())
            for scenario in ["single","multi","relative","size80","size50","size25","size10","offcenter","background","brightness_contrast","shadow_blur","rotation"]:
                target = OUT/ck/scenario/folder.parent.name/folder.name
                target.mkdir(parents=True,exist_ok=True)
                if (target/"benchmark.json").exists():
                    old=json.loads((target/"benchmark.json").read_bytes())
                    if scenario=="multi" and old.get("scale")=="calibrated":
                        shutil.copytree(target,OUT/ck/"calibrated"/folder.parent.name/folder.name,copy_function=link,dirs_exist_ok=True)
                    continue
                src = folder
                images = sorted(folder.glob("*.webp"))
                if scenario=="single": images = images[:1]
                elif scenario not in ("multi","relative"): src,images = perturb(folder,scenario)
                try:
                    r = evaluate(model,path,src,images,target,None if scenario=="multi" else empty,folder.parent.name)
                    pred = json.loads((target/"predictions.json").read_bytes())["fused"]
                    r.update(device="cuda",subtype_correct=pred["predicted_category"]==folder.parent.name and pred["predicted_subtype"]==source["subtype"],
                             feature_presence={k:(pred["feature_presence"][k]>=.5)==v if k in pred["feature_presence"] else None for k,v in source["presence"].items()},
                             calibration_observations=pred["scale_observations"])
                    palette = [tuple(map(int,cv2.cvtColor(np.uint8([[[i*7%180,190,225]]]),cv2.COLOR_HSV2RGB)[0,0])) for i in range(len(SEMANTICS))]
                    palette[0]=(0,0,0)
                    intersections=np.zeros(len(palette)); unions=intersections.copy()
                    for im in images:
                        link(im,target/im.name)
                        a=np.array(Image.open(target/f"{im.name}.semantic_mask.png"))
                        b=np.array(Image.open(src/"masks"/f"{im.name}.semantic.png"))
                        for i in range(len(palette)):
                            intersections[i]+=((a==i)&(b==i)).sum()
                            unions[i]+=(((a==i)|(b==i))&(b!=255)).sum()
                        Image.fromarray(np.uint8(palette)[a]).save(target/f"{im.name}.semantic_color.png")
                    r["feature_iou"]={k:float(intersections[i]/unions[i]) if unions[i] else None for i,k in enumerate(SEMANTICS)}
                    write_json(target/"legend.json",dict(zip(SEMANTICS,palette)))
                    write_json(target/"metrics.json",r)
                except Exception as exc:
                    r=dict(expected=folder.parent.name,component=folder.name,error=str(exc))
                write_json(target/"benchmark.json",r)
                if scenario=="multi" and r.get("scale")=="calibrated":
                    dest=OUT/ck/"calibrated"/folder.parent.name/folder.name
                    shutil.copytree(target,dest,copy_function=link,dirs_exist_ok=True)
                print(ck,scenario,folder.name,r.get("predicted"),r.get("error",""),flush=True)
    aggregate()


def aggregate():
    import matplotlib.pyplot as plt
    rows=[]; groups=[]; categories=[]
    fig,axes=plt.subplots(1,2,figsize=(15,6))
    for ax,checkpoint in zip(axes,("phase4b-hybrid","phase2b-lite")):
        for scenario in sorted((OUT/checkpoint).iterdir()):
            rr=[json.loads(p.read_bytes()) for p in sorted(scenario.glob("*/*/benchmark.json"))]
            for cat in [*CLASSES,"overall"]:
                group=rr if cat=="overall" else [r for r in rr if r["expected"]==cat]
                row=dict(checkpoint=checkpoint,scenario=scenario.name,**summary(cat,group))
                (groups if cat=="overall" else categories).append(row)
            matrix=np.zeros((7,7),int)
            for r in rr:
                rec=r.get("reconstruction",{}); g=r.get("geometry",{}).get("normalized") or {}
                row=dict(checkpoint=checkpoint,scenario=scenario.name,component=r["component"],expected=r["expected"],predicted=r.get("predicted"),confidence=r.get("confidence"),object_iou=r.get("segmentation",{}).get("object_iou"),semantic_miou=r.get("segmentation",{}).get("semantic_miou"),dimension_mae=r.get("dimension_scores",{}).get("mae"),feature_accuracy=r.get("count_scores",{}).get("exact_accuracy"),cad_iou=g.get("volumetric_iou"),status=rec.get("status","failed"),step_valid=rec.get("step_reimport_valid"),runtime=r.get("total_seconds"),error=r.get("error"))
                rows.append(row)
                if row["predicted"]: matrix[CLASSES.index(row["expected"]),CLASSES.index(row["predicted"])]+=1
            if scenario.name=="multi":
                ax.imshow(matrix); ax.set_title(checkpoint); ax.set_xticks(range(7),CLASSES,rotation=55,ha="right"); ax.set_yticks(range(7),CLASSES)
                for (i,j),v in np.ndenumerate(matrix): ax.text(j,i,str(v),ha="center",va="center",color="white" if v<3 else "black")
    fig.tight_layout();fig.savefig(OUT/"confusion_matrix.png")
    for name,table in [("comparison",groups),("category_metrics",categories),("specimen_metrics",rows),("robustness_metrics",[r for r in rows if r["scenario"] not in ("multi","single","relative","calibrated")])]:
        with (OUT/(name+".csv")).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=table[0]);w.writeheader();w.writerows(table)
    write_json(OUT/"summary.json",groups)
    report=["# Synthetic held-out benchmark","","Seed 4719. Native multi-view calibrated successes are also indexed in calibrated/. Size and interference tests use one uncalibrated composited front view. Compare interference to size50. See category_metrics.csv and specimen_metrics.csv for coverage and individual errors.","","|Checkpoint|Scenario|Correct / classified|Verified CAD / attempted|Mean object IoU|","|---|---|---|---|---|"]
    for g in groups:
        report.append(f"|{g['checkpoint']}|{g['scenario']}|{g['correct']}/{g['classified_labeled']}|{g['verified_cad']}/{g['components']}|{g['object_iou_component_mean']}|")
    (OUT/"report.md").write_text("\n".join(report))
    for table in (rows,categories,groups):
        fields=[k for k in table[0] if k in ("checkpoint","scenario","component","expected","predicted","confidence","object_iou","semantic_miou","dimension_mae","feature_accuracy","cad_iou","status","step_valid","runtime","group","correct","components","verified_cad")]
        print(" | ".join(fields))
        for row in table: print(" | ".join(str(row[k]) if row[k] is not None else "N/A" for k in fields))


if __name__=="__main__": run()


