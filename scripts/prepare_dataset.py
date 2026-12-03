"""Run from Windows with .venv\Scripts\python.exe scripts/prepare_dataset.py."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"python-engine")]
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
from cad.generators.components import CATEGORIES
from ml.preprocessing.pipeline import DATA,RESULTS,atomic,component_job,jsonbytes,publish,records,usage

TIERS={k:(v["supported_per_category"],v["unknown"]) for k,v in json.loads((ROOT/"configs/tiers.json").read_bytes()).items()}

def parser():
    p=argparse.ArgumentParser()
    p.add_argument("--tier",choices=TIERS,default="pilot")
    for key,default in [("samples-per-category",None),("unknown-count",None),("views-per-model",8),("resolution",256),("seed",42),("workers",2),("storage-limit",4_000_000_000)]:
        p.add_argument("--"+key,type=int,default=default)
    p.add_argument("--time-limit",type=float,default=3600,help="wall seconds")
    p.add_argument("--renderer",choices=["vtk","cpu"],default="vtk")
    p.add_argument("--damage-count",type=int,default=0,help="Separate diagnostic chipped-gear families, 0..12")
    p.add_argument("--abc-members",type=int,default=0,help="Screen up to this many small official archive members with --abc")
    for key in ("resume","validate-only","report-only","finalize","abc"):
        p.add_argument("--"+key,action="store_true")
    return p

def main():
    args=parser().parse_args()
    start=time.monotonic()
    if not 1<=args.workers<=4 or not 32<=args.resolution<=1024 or not 1<=args.views_per_model<=32:
        raise SystemExit("Supported workers 1..4, resolution 32..1024, views 1..32")
    from ml.preprocessing.validation.audit import finalize
    count,unknown=TIERS[args.tier]
    count=args.samples_per_category if args.samples_per_category is not None else count
    unknown=args.unknown_count if args.unknown_count is not None else unknown
    if min(count,unknown)<0 or not 0<args.storage_limit<=4_000_000_000 or args.time_limit<=0:
        raise SystemExit("Invalid tier or budget")
    (DATA/".work").mkdir(exist_ok=True,parents=True)
    # Windows releases the byte-range lock if the writer exits or is interrupted.
    import msvcrt
    with (DATA/".work"/"writer.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            from ml.preprocessing.pipeline import recover
            recover(DATA)
            if args.finalize:
                if args.damage_count:
                    from ml.preprocessing.geometry.damage import variants
                    variants(args.damage_count,args.storage_limit)
                return finalize(full=True,reconcile=True)
            if args.validate_only or args.report_only:
                return finalize(full=args.validate_only)
            return generate(args,start,count,unknown,finalize)
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)

def generate(args,start,count,unknown,finalize):
    settings=dict(seed=args.seed,views=args.views_per_model,resolution=args.resolution,renderer=args.renderer)
    existing={}
    refresh={}
    known={}
    from ml.preprocessing.validation.audit import audit_record,family_key,near_family,schema_validators
    validators=schema_validators()
    manifest={}
    for rec in records():
        if not args.resume: raise SystemExit("Existing dataset. Pass --resume.")
        if rec["settings"]!=settings: raise SystemExit("Generation settings differ from checkpoint.")
        cid=rec["component"]["component_id"]
        c=rec["component"]
        manifest[cid]=dict(component_id=cid,category=c["category"],split=c["split"],annotation=f"processed/annotations/{cid}.json")
        damaged_files=[rel for rel,digest in rec["artifact_sha256"].items() if not (DATA/rel).is_file() or
                       hashlib.sha256((DATA/rel).read_bytes()).hexdigest()!=digest]
        if c["step"] in damaged_files:
            if c["source"]=="abc": raise ValueError("Restore the screened ABC STEP from its recorded archive member")
            refresh[cid]=dict(c,regenerate_step=True)
            continue
        if rec.get("pipeline_revision",1)<2 or damaged_files:
            refresh[cid]=rec["component"]
            continue
        existing[cid]=rec["component"]
        item=rec["component"]
        known.setdefault(family_key(item),[]).append(item)
    used=usage(DATA)
    assignments={}
    if not 0<=args.abc_members<=2000 or args.abc_members and not args.abc: raise SystemExit("Use --abc --abc-members 1..2000")
    if args.abc:
        from ml.preprocessing.acquisition.abc import acquire
        acquire(DATA,min(args.storage_limit-used-100_000,4_000_000))
        from collections import Counter
        offsets=Counter()
        seen_docs=set()
        screening=DATA/"raw/abc/screening.jsonl"
        reviewed=len(screening.read_bytes().splitlines()) if screening.exists() else 0
        if args.abc_members>reviewed and time.monotonic()-start+35<args.time_limit:
            from ml.preprocessing.acquisition.chunk import fetch_smallest
            from ml.preprocessing.acquisition.screen import screen,release_archive
            folder=DATA/"raw/abc"
            download=fetch_smallest(folder,args.storage_limit-used-8_000_000,min(90,args.time_limit-time.monotonic()+start-30))
            if download["status"] in ("cached","downloaded"):
                screen(folder/download["name"],args.abc_members-reviewed,args.storage_limit,min(240,max(1,args.time_limit-time.monotonic()+start-20)))
                release_archive(folder)
        for line in screening.read_bytes().splitlines() if screening.exists() else []:
            candidate=json.loads(line)
            cat=candidate["category"]
            doc=candidate["source_model_id"].split("_")[1]
            if cat and doc not in seen_docs:
                assignments[cat,11+offsets[cat]]=candidate
                offsets[cat]+=1
                seen_docs.add(doc)
    max_round=8.
    reserve=16_000_000*args.workers
    reason="target reached"
    new=0
    if args.tier!="pilot" and count>10:
        gate=RESULTS/"pilot_validation.json"
        if not gate.exists() or not json.loads(gate.read_bytes()).get("passed"):
            raise SystemExit("Generate and validate Tier A first.")
    with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
        for i in range(max(count,unknown)):
            cats=(list(CATEGORIES) if i<count else [])+(["unknown"] if i<unknown else [])
            todo=[c for c in cats if f"{c}-{i:05d}" not in existing]
            if not todo: continue
            free=shutil.disk_usage(DATA).free
            audit_reserve=12+.09*(len(manifest)+len(todo))*args.views_per_model
            if time.monotonic()-start+max_round+audit_reserve>=args.time_limit:
                reason="time limit"; break
            if min(args.storage_limit-used,free)<reserve+2_000_000:
                reason="storage limit"; break
            tick=time.monotonic()
            batch=[]
            jobs=[(c,i,args.seed,args.views_per_model,args.resolution,args.renderer,refresh.get(f"{c}-{i:05d}"),assignments.get((c,i))) for c in todo]
            for cat,result in zip(todo,pool.map(component_job,jobs)):
                for attempt in range(100):
                    cid,payload=result
                    path=f"processed/annotations/{cid}.json"
                    record=json.loads(payload[path])
                    item=record["component"]
                    if not any(near_family(item,other) for other in known.get(family_key(item),[])): break
                    from ml.preprocessing.pipeline import component_job as regenerate
                    result=regenerate((cat,i,args.seed+1000003*(attempt+1),args.views_per_model,args.resolution,args.renderer))
                else: raise ValueError("Could not sample a distinct family")
                record["settings"]=settings
                payload[path]=jsonbytes(record)
                audit_record(record,validators,payload)
                known.setdefault(family_key(item),[]).append(item)
                manifest[cid]=dict(component_id=cid,category=cat,split=item["split"],annotation=path)
                batch.append((cid,payload))
            release={}
            for split in ("all","train","validation","test"):
                selected=[m for m in manifest.values() if split=="all" or m["split"]==split]
                folder="manifests" if split=="all" else "splits"
                release[f"{folder}/{split}.jsonl"]=b"".join(jsonbytes(m)+b"\n" for m in selected)
            batch.append(("manifests",release))
            if not publish(batch,args.storage_limit-reserve):
                reason="storage limit"; break
            used=usage(DATA)
            new+=len(todo)
            max_round=max(max_round,(time.monotonic()-tick)*1.25)
            print(f"Published round {i+1}: {new} new components, {used:,} dataset bytes",flush=True)
    RESULTS.mkdir(exist_ok=True,parents=True)
    runlog=RESULTS/"runs.jsonl"
    with runlog.open("a",encoding="utf8") as f:
        f.write(json.dumps(dict(tier=args.tier,new_components=new,elapsed_s=time.monotonic()-start,stop=reason))+"\n")
    if args.damage_count and time.monotonic()-start+30<args.time_limit:
        from ml.preprocessing.geometry.damage import variants
        variants(args.damage_count,args.storage_limit)
    return finalize(full=True,pilot=args.tier=="pilot" and count>=10,reconcile=True)

if __name__=="__main__":
    raise SystemExit(main())

