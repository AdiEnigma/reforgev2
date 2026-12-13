"""Read frozen sources. Publish one atomic provisional bundle per source image."""
from collections import defaultdict, Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import io
import json
import zipfile
import cv2
import numpy as np
import torch
from .weights import ROOT, SPECS
from .models import Models,crop,bbox,quality,iou
from .features import analyze
from ml.preprocessing.acquisition.phase4d import Budget

DATA=ROOT/"ml/datasets"
CACHE=DATA/"phase4e"


def manifest(name):
    p=DATA/"phase4d"/(name+".jsonl")
    data=p.read_bytes()
    expected=json.loads((ROOT/"reports/phase4d/dataset_audit.json").read_bytes())["release_sha256"][p.name]
    if sha256(data).hexdigest()!=expected: raise ValueError(f"Frozen split mismatch {name}")
    return [json.loads(line) for line in data.splitlines()]


def scenes(splits):
    groups=defaultdict(list)
    for split in splits:
        for r in manifest("real-"+split):
            groups[r["archive"],r["member"]].append(r)
    priority=["spur_gear","flange","bearing","unknown"]
    archives={}
    try:
        for (archive,member),rows in sorted(groups.items(),key=lambda it:min(priority.index(r["category"]) for r in it[1])):
            if archive not in archives: archives[archive]=zipfile.ZipFile(DATA/archive)
            data=archives[archive].read(member)
            yield cv2.imdecode(np.frombuffer(data,np.uint8),1)[:,:,::-1].copy(),rows
    finally:
        for z in archives.values(): z.close()


def box(r):
    x,y,w,h=r["bbox"]
    return [x,y,x+w,y+h]


def media(rgb):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    texture=float(np.std(gray.astype(float)-cv2.GaussianBlur(gray,(5,5),1)))
    flat=float((np.abs(cv2.Laplacian(gray,cv2.CV_32F))<2).mean())
    kind="ambiguous"
    if flat>.78 and texture>6: kind="illustration_candidate"
    elif flat>.66: kind="render_candidate"
    elif flat<.4 and texture>2: kind="photo_candidate"
    return dict(hint=kind,flat=flat,texture=texture,verified=False)


def bundle_path(rows,args):
    depth_key=args.depth_size if args.depth else False
    key=sha256(str((rows[0]["pixel_hash"],[r["id"] for r in rows],args.size,args.resolution,args.occupancy,depth_key)).encode()).hexdigest()
    return CACHE/(key+".zip")


def prepare(args):
    from ml.preprocessing.pipeline import atomic
    budget=Budget(DATA,args.storage_limit)
    CACHE.mkdir(exist_ok=True)
    engine=Models(args.device,args.size,args.tiny_fallback,args.depth_size)
    stats=Counter()
    start=perf_counter()
    if args.device=="cuda": torch.cuda.reset_peak_memory_stats()
    for rgb,rows in scenes(["train","validation","test"]):
        path=bundle_path(rows,args)
        if args.resume and path.exists():
            with zipfile.ZipFile(path) as z:
                saved=json.loads(z.read("metadata.json"))
                if [r["id"] for r in saved["objects"]]!=[r["id"] for r in rows] or z.testzip():
                    raise ValueError(f"Invalid cache {path}")
                stats["reused"]+=1
                stats["masks"]+=len(rows)
            continue
        raw=engine.run(engine.segment,rgb,[box(r) for r in rows])
        if len(raw)!=len(rows): raise RuntimeError("Box count mismatch")
        depth=engine.run(engine.depth,rgb) if args.depth else None
        buf=io.BytesIO()
        objects=[]
        with zipfile.ZipFile(buf,"w") as out:
            if depth is not None:
                lo,hi=np.percentile(depth,[1,99])
                out.writestr("relative.png",cv2.imencode(".png",np.uint16(np.clip((depth-lo)/max(hi-lo,1e-6),0,1)*65535))[1].tobytes())
            for j,(r,(mask,score,stable)) in enumerate(zip(rows,raw)):
                flags=quality(mask,score)
                if stable<.72: flags.append("unstable")
                if iou(bbox(mask),box(r))<.5: flags.append("prompt_disagreement")
                out.writestr(f"{j}.png",cv2.imencode(".png",np.uint8(mask)*255)[1].tobytes())
                item=dict(id=r["id"],category=r["category"],source_verified=r["verified"],mask_status="provisional",
                          prompt=box(r),predicted_box=bbox(mask),score=score,stability=stable,flags=flags)
                if mask.any():
                    a,b,t=crop(rgb,mask,args.resolution,args.occupancy)
                    item.update(transform=t.tolist())
                    for suffix,img in [("crop",a),("neutral",b)]:
                        out.writestr(f"{j}-{suffix}.jpg",cv2.imencode(".jpg",img[:,:,::-1],[1,93])[1].tobytes())
                    if not flags:
                        item["proposal"]=analyze(rgb,mask,r["category"],depth)
                    stats["crop_pairs"]+=1
                else: flags.append("empty")
                objects.append(item)
                stats["masks"]+=1
                stats["flagged"]+=int(bool(flags))
            meta=dict(objects=objects,member=rows[0]["member"],archive=rows[0]["archive"],split=rows[0]["split"],
                      media=media(rgb),model=SPECS[engine.size],mode="COCO box",device=engine.device)
            if args.depth:
                meta["depth"]=dict(model=SPECS["depth"],size=args.depth_size,units="relative",percentiles=[float(lo),float(hi)])
            out.writestr("metadata.json",json.dumps(meta,allow_nan=False),compress_type=zipfile.ZIP_DEFLATED)
        budget.reserve(len(buf.getbuffer()))
        atomic(path,buf.getvalue())
        stats["images"]+=1
        if stats["images"]%100==0: print(stats,round(perf_counter()-start,1),flush=True)
        if args.limit and stats["images"]>=args.limit: break
    print(dict(stats),dict(seconds=perf_counter()-start,upper_bytes=budget.peak,
          peak_bytes=torch.cuda.max_memory_allocated(),recoveries=engine.recoveries),flush=True)


def options(parser):
    parser.add_argument("--phase4e",action="store_true")
    parser.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    parser.add_argument("--size",choices=["small","tiny"],default="small")
    parser.add_argument("--tiny-fallback",action="store_true")
    parser.add_argument("--depth",action="store_true")
    parser.add_argument("--depth-size",type=int,default=518)
    parser.add_argument("--resolution",type=int,default=384)
    parser.add_argument("--occupancy",type=float,default=.85)
    parser.add_argument("--limit",type=int)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--storage-limit",type=int,default=8000000000)
    return parser
