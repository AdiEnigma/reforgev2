"""Verify local frozen split assignments and the actual training asset inventory."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ml.datasets.loader import ComponentDataset
from ml.models.parameter_registry import manifest_digest

def run(deep=False):
    start=time.perf_counter()
    data=ROOT/"ml/datasets"
    report_path=ROOT/"benchmarks/results/phase2/dataset_verification.json"
    expected={"train":835,"validation":103,"test":112}
    errors=[]
    files={str((Path(folder)/name).relative_to(data)).replace("\\","/") for folder,_,names in os.walk(data) for name in names}
    split_ids={}
    family_splits={}
    counts=Counter()
    sources=Counter()
    seen=set()
    paths={}
    samples={}
    for split,n in expected.items():
        ds=ComponentDataset(split)
        if len(ds)!=n: errors.append(f"{split}: expected {n}, found {len(ds)}")
        split_ids[split]={entry["component_id"] for entry in ds.index}
        if seen.intersection(split_ids[split]): errors.append("Component appears in multiple splits")
        seen.update(split_ids[split])
    h=manifest_digest(data)
    ds=ComponentDataset("all")
    views=0
    for m in ds.index:
        rel=m["annotation"]
        raw=(data/rel).read_bytes()
        h.update(rel.encode())
        h.update(hashlib.sha256(raw).digest())
        r=json.loads(raw)
        c=r["component"]
        counts[c["category"]]+=1
        sources[c["source"]]+=1
        if c["component_id"] not in split_ids[m["split"]] or c["split"]!=m["split"]: errors.append("Split mismatch "+c["component_id"])
        family=c.get("split_family",c["family"])
        if family_splits.setdefault(family,c["split"])!=c["split"]: errors.append("Family crosses split "+family)
        if len(r["images"])!=8: errors.append("Unexpected number of views "+c["component_id"])
        views+=len(r["images"])
        for im in r["images"]:
            if tuple(im["camera"]["size"])!=(256,256): errors.append("Unexpected resolution "+im["image_id"])
            for key in ("rgb","object_mask","feature_mask","depth"):
                if im[key] not in r["artifact_sha256"]: errors.append("No asset hash "+im[key])
            samples.setdefault((c["split"],c["category"],im["calibration"]["scenario"]),im)
        paths.update(r["artifact_sha256"])
    for p in paths:
        if p not in files: errors.append("Missing artifact "+p)
    def verify(item):
        rel,digest=item
        if hashlib.sha256((data/rel).read_bytes()).hexdigest()!=digest:return rel
    if deep and not errors:
        with ThreadPoolExecutor(5) as pool:
            errors.extend("Checksum mismatch "+p for p in pool.map(verify,paths.items()) if p)
    for im in samples.values():
        for key in ("rgb","object_mask","feature_mask","depth"):
            with Image.open(data/im[key]) as image: image.load()
    report=dict(passed=not errors,split_counts={k:len(v) for k,v in split_ids.items()},components=len(seen),images=views,
                categories=counts,sources=sources,unique_referenced_artifacts=len(paths),
                decoded_sample_views=len(samples),complete_inventory_present=not any(e.startswith("Missing artifact") for e in errors),
                artifact_hashes_verified=deep and not errors,release_fingerprint=h.hexdigest(),errors=errors,elapsed_s=time.perf_counter()-start)
    report_path.parent.mkdir(exist_ok=True,parents=True)
    report_path.write_text(json.dumps(report,indent=2))
    print(json.dumps(report))
    return int(bool(errors))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--deep",action="store_true")
    raise SystemExit(run(p.parse_args().deep))

