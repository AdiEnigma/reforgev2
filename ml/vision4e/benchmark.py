"""Validation selects variant and rank cutoff. Primary localization only sees RGB."""
from collections import defaultdict,Counter
from hashlib import sha256
import json
from time import perf_counter
import torch
import numpy as np
import cv2
from ml.datasets.phase4d import sample
from ml.scope import TRAIN_CLASSES
from .data import DATA,manifest,scenes,box
from .models import Models,bbox,iou
from .pipeline import (RESULTS,CHECKPOINTS,checkpoint,legacy,localized,measure,export,
                       classify_image,overlay,save_rgb)
from .metrics import Metrics,references,divide


def dataset(domain,split):
    if domain=="real":
        for rgb,rows in scenes([split]):
            if not all(r["verified"] for r in rows): raise ValueError("Unverified evaluation entry")
            yield rgb,[dict(category=r["category"],box=box(r)) for r in rows]
    else:
        for r in manifest("synthetic-"+split):
            data=sample(DATA,r,1)
            t=data["targets"]
            if "object_mask" not in t:
                # Unsupported synthetic classes still have an independent silhouette.
                from ml.datasets.loader import ComponentDataset
                record=json.loads((DATA/r["annotation"]).read_bytes())
                t=ComponentDataset.load_sample(DATA,record["component"],record["images"][1])["targets"]
            yield data["inputs"]["rgb"],[dict(category=r["category"],box=bbox(t["object_mask"]),target=t,
                visible=references(t,r["category"]))]


def timed(fn,*args):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start=perf_counter()
    output=fn(*args)
    if torch.cuda.is_available(): torch.cuda.synchronize()
    return output,perf_counter()-start,torch.cuda.max_memory_allocated()


def validate(models,engine,args):
    stats={name:defaultdict(Metrics) for name in models}
    for rgb,gt in dataset("real","validation"):
        regions,st,sp=timed(engine.run,engine.segment,rgb,None,args.grid)
        for name,model in models.items():
            a,t,p=timed(legacy,model,rgb)
            stats[name]["A"].add(gt,[a],t,p)
            for variant in ("B","C"):
                rows,t,p=timed(localized,model,rgb,regions,args,variant)
                for threshold in (.52,.68,.78):
                    stats[name][f"{variant}-{threshold}"].add(gt,[r for r in rows if r["rank"]>=threshold],t+st,max(sp,p))
    results={n:{k:s.output() for k,s in group.items()} for n,group in stats.items()}
    policies={}
    for name,group in results.items():
        def objective(key):
            g=group[key]
            return (np.mean([c["f1"] for c in g["per_class"].values()]),g["balanced_accuracy"],-g["false_positives"])
        best=max((k for k in group if k!="A"),key=objective)
        variant,cut=best.split("-")
        policies[name]=dict(variant=variant,cutoff=float(cut),best_including_legacy=max(group,key=objective))
    return policies,results


def test(models,engine,args,policy,domain):
    scores={n:{k:Metrics() for k in "ABCDE"} for n in models}
    oracle={n:Metrics() for n in models}
    raw={n:Counter() for n in models}
    examples=Counter()
    start=perf_counter()
    for index,(rgb,gt) in enumerate(dataset(domain,"test")):
        regions,st,sp=timed(engine.run,engine.segment,rgb,None,args.grid)
        z,zt,zp=timed(engine.run,engine.depth,rgb)
        for name,model in models.items():
            stat=scores[name]
            a,t,p=timed(legacy,model,rgb)
            stat["A"].add(gt,[a],t,p)
            for g in gt:
                raw[name]["correct"]+=int(g["category"]==a["category"])
                raw[name]["objects"]+=1
            for variant in ("B","C"):
                rows,t,p=timed(localized,model,rgb,regions,args,variant)
                rows=[r for r in rows if r["rank"]>=policy[name]["cutoff"]]
                stat[variant].add(gt,rows,t+st,max(p,sp))
                if variant==policy[name]["variant"]:
                    chosen,base,peak=rows,t+st,max(p,sp)
            d,dt,dp=timed(measure,rgb,chosen)
            stat["D"].add(gt,d,base+dt,max(peak,dp))
            e,et,ep=timed(measure,rgb,chosen,z)
            mapping=stat["E"].add(gt,e,base+et+zt,max(peak,ep,zp))
            if domain=="real" and name==CHECKPOINTS[-1]:
                for i,g in enumerate(gt):
                    label=g["category"]
                    hit=e[mapping[i]]["category"] if i in mapping else "miss"
                    failure=label=="flange" and hit!=label
                    if examples[label]==0 or (failure and examples["failure"]<4):
                        dest=RESULTS/"visuals"/f"{label}-{index}"
                        export(dest,rgb,e,z,args,dict(expected=label,matched=hit,policy=policy[name],seconds=base+et+zt,peak_bytes=max(peak,ep,zp)))
                        img=overlay(rgb,e)
                        x,y,u,v=map(round,g["box"])
                        cv2.rectangle(img,(x,y),(u,v),(40,140,255),3)
                        cv2.putText(img,f"Reference {label} / matched {hit}",(8,30),0,.65,(25,80,245),2)
                        save_rgb(dest/"reference-comparison.jpg",img)
                        examples[label]+=1
                        examples["failure"]+=int(failure)
            if domain=="real":
                # Independent oracle experiment after automatic outputs are scored.
                for g in gt:
                    x,y,u,v=g["box"]
                    patch=rgb[int(y):int(np.ceil(v)),int(x):int(np.ceil(u))]
                    (pred,_),ot,op=timed(classify_image,model,patch)
                    oracle[name].add([g],[dict(pred,box=g["box"])],ot,op)
        if index%20==0: print(domain,index,round(perf_counter()-start,2),flush=True)
    results={}
    for name,group in scores.items():
        results[name]={k:s.output() for k,s in group.items()}
        results[name]["A"]["classification_without_iou_gate"]=divide(raw[name]["correct"],raw[name]["objects"])
        if domain=="real":
            o=oracle[name].output()
            for key in ("box_iou","matched_box_iou","mask_iou"): o[key]=None
            results[name]["oracle_box"]=o
    return results


def run(args):
    if args.no_sam or args.limit: raise ValueError("Benchmark requires full frozen cohorts and both models")
    RESULTS.mkdir(parents=True,exist_ok=True)
    engine=Models(args.device,args.size,args.tiny_fallback,args.depth_size)
    models={name:checkpoint(name,args.device) for name in CHECKPOINTS}
    selected,validation=validate(models,engine,args)
    config=dict(grid=args.grid,size=args.size,depth_size=args.depth_size,resolution=args.resolution,
                occupancy=args.occupancy,checkpoints={n:m.identifier for n,m in models.items()},selected=selected)
    data=dict(protocol=dict(labels=TRAIN_CLASSES,confusion="Rows true labels, columns predicted labels plus miss. Extra detections reduce precision.",
              matching="One-to-one maximum cardinality then IoU at 0.5. Unmatched references score zero IoU.",
              selection="Real validation macro F1 then balanced accuracy then fewer extras. Best SAM branch supplies D/E.",
              coverage="Matched non-unknown fraction. Abstention combines rejection and missed localization.",
              synthetic="View 1. Complete gear silhouette and all flange holes visible in reference mask. Ball count uses at least five visible pixels per ball.",
              timing="Sequential stage seconds summed per image, excluding IO. GPU peak allocated bytes includes resident models.",
              variants=dict(A="legacy neural mask and original image",B="automatic SAM crop",C="automatic SAM neutral crop",
                            D="selected SAM + OpenCV",E="D with optional relative depth",oracle_box="COCO crop only, per object")),
              config=config,selected=selected,validation=validation,
              frozen_config_sha256=sha256(json.dumps(config,sort_keys=True).encode()).hexdigest())
    path=RESULTS/"benchmark.json"
    def save():
        tmp=path.with_suffix(".partial")
        tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
        tmp.replace(path)
    save()
    print("Validation frozen",selected,flush=True)
    for domain in ("real","synthetic"):
        data[domain]=test(models,engine,args,selected,domain)
        data["recoveries"]=engine.recoveries
        save()
        print(domain,{n:{k:v["accuracy"] for k,v in group.items()} for n,group in data[domain].items()},flush=True)
