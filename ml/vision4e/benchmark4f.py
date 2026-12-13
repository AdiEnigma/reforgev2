"""Validation-only policy selection followed by frozen Phase 4F regression scoring."""
import csv
from collections import defaultdict, Counter
from hashlib import sha256
import json
from types import SimpleNamespace
import numpy as np
import torch
from ml.scope import TRAIN_CLASSES
from .benchmark import dataset
from .four_class import probabilities, fused
from .metrics import Metrics, match
from .models import Models
from .pipeline import CHECKPOINTS, RESULTS, checkpoint, classify_image, localized, measure

DEST = RESULTS.parent/"phase4f"
ARGS = SimpleNamespace(resolution=384,occupancy=.85,grid=5)
CUTS = (0.,.52,.68,.78)
GATES = (0.,.7,.8,2.)


def stats(m):
    s = m.output()
    s["unmatched_predictions"] = s.pop("false_positives")
    s["unmatched_by_class"] = s.pop("fp_by_class")
    s["macro_f1"] = float(np.mean([v["f1"] for v in s["per_class"].values()]))
    return s


def reliability(probs, y):
    conf = probs.max(1)
    right = probs.argmax(1)==y
    bins = []
    for lo,hi in ((0,.5),(.5,.7),(.7,.9),(.9,1.01)):
        keep = (conf>=lo)&(conf<hi)
        if keep.any():
            bins.append(dict(lower=lo,upper=min(hi,1),n=int(keep.sum()),accuracy=float(right[keep].mean()),confidence=float(conf[keep].mean())))
    return dict(n=len(y),nll=float(-np.log(probs[np.arange(len(y)),y].clip(1e-12)).mean()),bins=bins)


def choose(models,engine):
    frames = defaultdict(list)
    for rgb,gt in dataset("real","validation"):
        regions = engine.run(engine.segment,rgb,None,ARGS.grid)
        for name,model in models.items():
            rows = localized(model,rgb,regions,ARGS,"B")
            frames[name].append((gt,[dict(category=r["category"],winner=r["winner"],box=r["box"],rank=r["rank"],probabilities=r["probabilities"]) for r in rows]))
    selected = {}
    details = {}
    for name,items in frames.items():
        pairs = [(list(rows[j]["probabilities"].values()),TRAIN_CLASSES.index(gt[i]["category"])) for gt,rows in items for i,j in match(gt,rows)[0].items()]
        y = np.array([b for a,b in pairs])
        fits = {t:reliability(np.array([probabilities(a,t) for a,b in pairs]),y) for t in (.5,.75,1.,1.5,2.,3.)}
        t = min(fits,key=lambda k:fits[k]["nll"])
        options = {cut:Metrics() for cut in CUTS}
        for gt,rows in items:
            for r in rows:
                raw = list(r["probabilities"].values())
                r["rank"] += .12*(max(probabilities(raw,t)[:3])-max(raw[:3]))
            for cut,m in options.items(): m.add(gt,[r for r in rows if r["rank"]>=cut],0,0)
        scores = {cut:stats(m) for cut,m in options.items()}
        # Preserve every validation reference localized by the unfiltered candidate list.
        cut = max((c for c in CUTS if scores[c]["matched"]==scores[0.]["matched"]),key=lambda c:scores[c]["macro_f1"])
        selected[name] = dict(variant="B",cutoff=cut,temperature=t)
        models[name].temperature=t
        details[name] = dict(before=fits[1.],after=fits[t],candidate_sweep={c:{k:s[k] for k in ("matched","macro_f1","unmatched_predictions")} for c,s in scores.items()})
    return selected,details


def score_counts(table,gt,rows,gate):
    mapping = match(gt,rows)[0]
    for i,g in enumerate(gt):
        r = rows[mapping[i]] if i in mapping else None
        for key,n in g["visible"].items():
            c = table.setdefault(g["category"]+"/"+key,dict(correct=0,returned=0,eligible=0))
            c["eligible"]+=1
            if r is None or r["category"]!=g["category"]: continue
            if gate=="analytical": v=r["geometry"]["features"].get(key,{}).get("value")
            elif gate=="neural": v=r["neural"]["counts"].get(key)
            else: v=fused(r,gate).get(key)
            if v is not None:
                c["returned"]+=1
                c["correct"]+=int(v==n)


def auto(model,rgb,regions,policy):
    rows=localized(model,rgb,regions,ARGS,"B")
    return measure(rgb,[r for r in rows if r["rank"]>=policy["cutoff"]])


def save(data):
    tmp=DEST/"benchmark.partial"
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
    tmp.replace(DEST/"benchmark.json")


def main():
    DEST.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    engine=Models("cuda","small",False,518)
    models={n:checkpoint(n,"cuda") for n in (*CHECKPOINTS,"phase4f")}
    for model in models.values(): model.temperature=1.
    selected,validation=choose(models,engine)
    tables={n:{t:{} for t in GATES} for n in models}
    for rgb,gt in dataset("synthetic","validation"):
        regions=engine.run(engine.segment,rgb,None,ARGS.grid)
        for n,m in models.items():
            rows=auto(m,rgb,regions,selected[n])
            for t,tab in tables[n].items(): score_counts(tab,gt,rows,t)
    for n,options in tables.items():
        selected[n]["fusion_threshold"]=max(options,key=lambda t:sum(v["correct"] for v in options[t].values()))
        validation[n]["fusion_sweep"]=options
    policy=dict(selected=selected,grid=5,occupancy=.85,resolution=384,sam="small",depth=False,
                checkpoints={n:m.identifier for n,m in models.items()},iou=.5,synthetic_view=1)
    data=dict(policy=policy,policy_sha256=sha256(json.dumps(policy,sort_keys=True).encode()).hexdigest(),validation=validation,results={})
    save(data)
    print("Frozen",selected,flush=True)
    for domain in ("real","synthetic"):
        meters={n:{k:Metrics() for k in ("automatic","annotated_crop")} for n in models}
        counts={n:{k:{} for k in ("neural","analytical","fusion")} for n in models}
        for rgb,gt in dataset(domain,"test"):
            regions=engine.run(engine.segment,rgb,None,ARGS.grid)
            for n,m in models.items():
                rows=auto(m,rgb,regions,selected[n])
                meters[n]["automatic"].add(gt,rows,0,0)
                if domain=="synthetic":
                    for method,table in counts[n].items():
                        score_counts(table,gt,rows,selected[n]["fusion_threshold"] if method=="fusion" else method)
                for g in gt:
                    x,y,u,v=g["box"]
                    pred,_=classify_image(m,rgb[int(y):int(np.ceil(v)),int(x):int(np.ceil(u))])
                    meters[n]["annotated_crop"].add([dict(category=g["category"],box=g["box"])],[dict(pred,box=g["box"])],0,0)
        result={}
        for n,mm in meters.items():
            result[n]={k:stats(m) for k,m in mm.items()}
            for k in ("box_iou","matched_box_iou"): result[n]["annotated_crop"][k]=None
            for s in result[n].values():
                for k in ("seconds_per_image","peak_allocated_bytes"): s.pop(k,None)
            result[n]["counts"]=counts[n]
        data["results"][domain]=result
        save(data)
        print(domain,"complete",flush=True)
    with (DEST/"comparison.csv").open("w",newline="") as f:
        keys="objects correct accuracy macro_f1 matched missed unmatched_predictions box_iou mask_iou".split()
        writer=csv.writer(f); writer.writerow(["domain","model","protocol",*keys])
        for d,group in data["results"].items():
            for n,results in group.items():
                for p in ("annotated_crop","automatic"):
                    writer.writerow([d,n,p,*[results[p][k] for k in keys]])


if __name__=="__main__": main()
