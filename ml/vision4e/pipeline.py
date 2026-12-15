"""Automatic localization has no annotation or ground-truth input."""
from time import perf_counter
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from ml.inference.predictor import Predictor,classify
from ml.datasets.loader import CLASSES
from ml.models.parameter_registry import CATEGORY_COUNTS,CATEGORY_RATIOS,DISCRETE_NAMES,RATIO_NAMES
from .features import analyze,relative
from .models import bbox,crop,Models
from .weights import ROOT

CHECKPOINTS=("phase2b-lite","phase4b-hybrid")
RESULTS=ROOT/"reports/phase4e"


def checkpoint(name,device):
    if name=="phase4f":
        from .four_class import load
        return load(ROOT/"ml/checkpoints/phase4f/best.pt",device)
    path=ROOT/"ml/checkpoints"/name/"inference.pt"
    try:
        return Predictor.from_checkpoint(path,device)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
    return Predictor.from_checkpoint(path,"cpu")


def classify_image(model,rgb):
    try:
        v=model.predict_views([rgb],full_frame_only=True)[0] if getattr(model,"four_class",False) else model.predict_views([rgb])[0]
    except torch.cuda.OutOfMemoryError:
        model.model.cpu()
        model.device="cpu"
        torch.cuda.empty_cache()
        v=model.predict_views([rgb],full_frame_only=True)[0] if getattr(model,"four_class",False) else model.predict_views([rgb])[0]
    probs=v["category"]
    if getattr(model,"four_class",False) or hasattr(model,"temperature"):
        from .four_class import probabilities, TRAIN_CLASSES
        probs=probabilities(probs,getattr(model,"temperature",1.))
        vocabulary=TRAIN_CLASSES
        cat=vocabulary[int(probs.argmax())]
    else:
        vocabulary=CLASSES
        cat=classify(probs,model.threshold)
    idx=CLASSES.index(cat)
    neural=dict(counts={k:int(v["counts"][idx,DISCRETE_NAMES.index(k)].argmax()) for k in CATEGORY_COUNTS[cat]},
                ratios={k:float(v["ratios"][idx,RATIO_NAMES.index(k)]) for k in CATEGORY_RATIOS[cat]})
    return dict(category=cat,winner=vocabulary[int(probs.argmax())],neural=neural,
                probabilities=dict(zip(vocabulary,map(float,probs)))),v


def legacy(model,rgb):
    pred,v=classify_image(model,rgb)
    return dict(pred,mask=v["object_mask"],box=bbox(v["object_mask"]),rank=1.,
                semantic=v["semantic_mask"],flags=[],source="legacy neural")


def localized(model,rgb,regions,args,variant):
    results=[]
    for region in regions:
        a,b,t=crop(rgb,region["mask"],args.resolution,args.occupancy)
        pred,v=classify_image(model,a if variant=="B" else b)
        semantic=cv2.warpAffine(v["semantic_mask"],t,rgb.shape[1::-1],
                                 flags=cv2.WARP_INVERSE_MAP|cv2.INTER_NEAREST)
        evidence=max(pred["probabilities"][k] for k in ("spur_gear","flange","bearing"))
        rank=.88*region["rank"]+.12*evidence
        results.append({**region,**pred,"rank":rank,"transform":t.tolist(),"semantic":semantic,"source":"SAM2.1"})
    return sorted(results,key=lambda r:-r["rank"])


def measure(rgb,predictions,depth=None):
    return [dict(r,geometry=analyze(rgb,r["mask"],r["category"],depth,r["semantic"],r["source"])) for r in predictions]


def public(r):
    return {k:v for k,v in r.items() if k not in ("mask","semantic")}


def save_rgb(path,rgb):
    if not cv2.imwrite(str(path),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)):
        raise OSError(path)


def overlay(rgb,rows):
    img=rgb.copy()
    for j,r in enumerate(rows):
        x,y,u,v=r["box"]
        contours=cv2.findContours(np.uint8(r["mask"]),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(img,contours,-1,(0,235,195),2)
        cv2.rectangle(img,(x,y),(u,v),(255,180,20),2)
        cv2.putText(img,f'{j} {r["category"]} {r["rank"]:.2f}',(x,max(y-4,18)),0,.5,(225,55,30),2)
    return img


def export(folder,rgb,rows,depth,args,info):
    folder.mkdir(exist_ok=True,parents=True)
    save_rgb(folder/"original.png",rgb)
    annotated=overlay(rgb,rows)
    save_rgb(folder/"localization.png",annotated)
    if depth is not None:
        z,_=relative(depth,np.ones(depth.shape,bool))
        if z is not None:
            cv2.imwrite(str(folder/"scene-relative-depth.png"),cv2.applyColorMap(np.uint8(z*255),cv2.COLORMAP_MAGMA))
    for j,r in enumerate(rows):
        mask=r["mask"]
        cv2.imwrite(str(folder/f"{j}-mask.png"),np.uint8(mask)*255)
        if not mask.any(): continue
        a,b,t=crop(rgb,mask,args.resolution,r.get("crop_occupancy",args.occupancy))
        r["transform"]=t.tolist()
        save_rgb(folder/f"{j}-crop.jpg",a)
        save_rgb(folder/f"{j}-neutral.jpg",b)
        if depth is not None:
            z,_=relative(depth,mask)
            if z is not None:
                col=cv2.applyColorMap(np.uint8(z*255),cv2.COLORMAP_MAGMA)
                col[~mask]=0
                cv2.imwrite(str(folder/f"{j}-depth.png"),col)
        for f in r["geometry"]["features"].values():
            if f["xy"] is None: continue
            for pt in np.int32(np.atleast_2d(f["xy"])):
                cv2.circle(annotated,tuple(pt),3,(255,55,100),-1)
        outline=r["geometry"]["details"].get("outer_contour")
        if outline:
            cv2.polylines(annotated,[np.int32(outline)],True,(100,130,255),2)
        for line,(name,count) in enumerate(r["geometry"]["counts"].items()):
            x,y,_,_=r["box"]
            cv2.putText(annotated,f"{name} {count}",(x,y+22+line*20),0,.55,(255,75,75),2)
    save_rgb(folder/"features.png",annotated)
    decision="unknown" if not rows else rows[0]["category"]
    if len(rows)>1 and rows[0]["rank"]-rows[1]["rank"]<.06: decision="ambiguous"
    report=dict(info,decision=decision,objects=[public(r) for r in rows])
    (folder/"predictions.json").write_text(json.dumps(report,indent=2,allow_nan=False))


def custom(args):
    engine=Models(args.device,args.size,args.tiny_fallback,args.depth_size)
    model=checkpoint(args.model,args.device)
    policy=RESULTS/"benchmark.json"
    chosen=json.loads(policy.read_bytes())["selected"][args.model] if policy.exists() and args.model!="phase4f" else dict(variant="B",cutoff=.58)
    if args.model=="phase4f":
        policy=RESULTS.parent/"phase4f"/"benchmark.json"
        chosen=json.loads(policy.read_bytes())["policy"]["selected"][args.model]
        model.temperature=chosen["temperature"]
    paths=[]
    for p in args.input:
        paths.extend(sorted(q for q in p.rglob("*") if q.suffix.lower() in (".png",".jpg",".jpeg",".webp")) if p.is_dir() else [p])
    if not paths: raise ValueError("No input images")
    for j,path in enumerate(paths):
        rgb=cv2.imread(str(path))
        if rgb is None: raise ValueError(f"Unreadable image {path}")
        rgb=rgb[:,:,::-1].copy()
        if args.device=="cuda": torch.cuda.reset_peak_memory_stats()
        start=perf_counter()
        comparison=None
        if getattr(args,"inference_profile","baseline") in ("phase4g2b","gear-recovery"):
            if args.model!="phase4f" or args.no_sam or args.depth:
                raise ValueError("Phase 4G.2B requires Phase 4F RGB SAM inference")
            from .improvements import GEAR_PROFILE, infer, load_profile
            profile_path=GEAR_PROFILE if args.inference_profile=="gear-recovery" else None
            rows=infer(rgb,model,engine,args,chosen,load_profile(model.identifier,profile_path))
        elif args.no_sam:
            rows=[legacy(model,rgb)]
        else:
            regions=engine.run(engine.segment,rgb,None,args.grid)
            rows=[r for r in localized(model,rgb,regions,args,args.variant or chosen["variant"]) if r["rank"]>=chosen["cutoff"]]
            if args.compare_legacy: comparison=public(legacy(model,rgb))
        depth=engine.run(engine.depth,rgb) if args.depth else None
        if getattr(args,"inference_profile","baseline")=="baseline":
            rows=measure(rgb,rows,depth)
        if args.model=="phase4f":
            from .four_class import fused
            for row in rows:
                row["confidence"]=max(row["probabilities"].values())
                if "fused_counts" not in row:
                    row["fused_counts"]=fused(row,chosen["fusion_threshold"])
        info=dict(path=str(path),model=args.model,policy=chosen,inference_profile=getattr(args,"inference_profile","baseline"),legacy=comparison,seconds=perf_counter()-start,
                  classifier_device=model.device,sam_size=None if args.no_sam else engine.size,
                  input_variant="A" if args.no_sam else args.variant or chosen["variant"],
                  peak_gpu_bytes=torch.cuda.max_memory_allocated(),recoveries=engine.recoveries,device=engine.device)
        export(args.output_dir/f"{j:04}-{path.stem}",rgb,rows,depth,args,info)
        print(path,[r["category"] for r in rows],info["seconds"])


def main():
    import argparse
    from .data import options
    parser=options(argparse.ArgumentParser())
    parser.add_argument("--input",type=Path,nargs="+")
    parser.add_argument("--benchmark",action="store_true")
    parser.add_argument("--grid",type=int,default=5)
    parser.add_argument("--model",choices=(*CHECKPOINTS,"phase4f"),default=CHECKPOINTS[1])
    parser.add_argument("--no-sam",action="store_true")
    parser.add_argument("--variant",choices=["B","C"])
    parser.add_argument("--compare-legacy",action="store_true")
    parser.add_argument("--inference-profile",choices=["baseline","phase4g2b","gear-recovery"],default="baseline")
    parser.add_argument("--output-dir",type=Path,default=ROOT/"test_results/phase4e")
    args=parser.parse_args()
    if args.benchmark:
        from .benchmark import run
        return run(args)
    if not args.input: parser.error("Supply --input or --benchmark")
    return custom(args)


if __name__ == "__main__":
    main()
