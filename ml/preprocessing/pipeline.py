import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import time

import cadquery as cq
import numpy as np
from PIL import Image
from cad.generators.components import sample,build
from ml.preprocessing.geometry.inspect_shape import inspect,triangulate
from ml.preprocessing.rendering.views import render

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/"ml/datasets"
RESULTS=ROOT/"benchmarks/results"

def jsonbytes(v): return json.dumps(v,allow_nan=False,separators=(",",":")).encode()
def replace_with_retry(source, target):
    """Retry Windows rename failures caused by transient sharing restrictions."""
    for attempt in range(5):
        try:
            os.replace(source, target)
            return
        except OSError as exc:
            if getattr(exc, "winerror", None) not in (5, 32, 33) or attempt == 4:
                raise
            time.sleep(.05 * 2**attempt)


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name+".", suffix=".partial",
                                     delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        replace_with_retry(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)

def encoded(a,fmt):
    out=io.BytesIO()
    Image.fromarray(a).save(out,format=fmt,**({"quality":92,"method":2} if fmt=="WEBP" else {"compress_level":3}))
    return out.getvalue()

def descriptor(recipe,measured):
    p=recipe["parameters"]
    # Shape-normalized construction descriptor, preserving counts, angles and topology.
    scale=max(measured["bounding_dimensions"])
    discrete={"tooth_count","hole_count","stage_count","rolling_element_count","pressure_angle","shield_present","turns","ratio","wall_ratio"}
    if recipe["category"]=="unknown":
        sub=recipe["subtype"]
        used={"hex_nut":["ratio"],"cup":["wall_ratio"],"knob":["ratio"],"spring":["turns","wall_ratio"],
              "pulley":["ratio"],"bolt":["ratio"],"housing":["ratio","wall_ratio"]}[sub]
        p={k:p.get(k,{"ratio":.5 if sub=="knob" else .46,"wall_ratio":.07}.get(k)) for k in ["diameter","height",*used]}
    def norm(value,k):
        if isinstance(value,list): return [norm(x,k) for x in value]
        return value if k in discrete else round(value/scale,2)
    return [recipe["category"],recipe["subtype"],{k:norm(v,k) for k,v in sorted(p.items())}]

def component_job(args):
    cat,index,seed,views,n,backend,*options=args
    start=time.perf_counter()
    cid=f"{cat}-{index:05d}"
    previous=options[0] if options else None
    abc=options[1] if len(options)>1 else None
    phase2b=bool(options[2]) if len(options)>2 else False
    rec=sample(cat,index,seed,feature_focus=phase2b)
    if abc: rec=abc["feature_model"]
    shape=None if previous or abc else build(rec)
    with tempfile.TemporaryDirectory(prefix="reforge-step-",dir=DATA/".work") as tmp:
        path=Path(tmp)/"model.step"
        if abc:
            path.write_bytes(gzip.decompress((DATA/abc["step"]).read_bytes()))
        elif previous:
            rec=previous["recipe"]
            if previous.get("regenerate_step"): cq.exporters.export(build(rec),str(path))
            else: path.write_bytes(gzip.decompress((DATA/previous["step"]).read_bytes()))
        else: cq.exporters.export(shape,str(path))
        raw=path.read_bytes()
        restored=cq.importers.importStep(str(path)).val()
    measured,physical=inspect(restored,rec)
    supplied=abc or previous
    expected_volume=supplied["geometry"]["volume_mm3"] if supplied else shape.Volume()
    if not np.isclose(expected_volume,physical["volume_mm3"],rtol=2e-6):
        raise ValueError("STEP round-trip changed volume")
    mesh=triangulate(restored,rec)
    desc=descriptor(rec,measured)
    family=hashlib.sha256(jsonbytes(desc)).hexdigest()
    ref=abc["step"] if abc else f"raw/synthetic/{cid}.step.gz"
    payload={} if abc else {ref:gzip.compress(raw,compresslevel=5,mtime=0)}
    split=["train"]*8+["validation","test"]
    p=rec["parameters"]
    valid={k:k in measured for k in p} if cat!="unknown" else {}
    scale=max(measured["bounding_dimensions"])
    ratios={k:(np.asarray(v)/scale).tolist() for k,v in measured.items() if not k.endswith("count") and k not in ("pressure_angle","shield_present")}
    split_index=(index%10+3*(index//10))%10
    if cat=="unknown" and index<10: split_index={4:8,5:9,8:4,9:5}.get(index,index)
    comp=dict(version="1",component_id=cid,category=cat,subtype=rec["subtype"],source="synthetic",source_model_id=cid,
              units="mm",nominal_parameters=p if cat!="unknown" else {},verified_parameters=measured if cat!="unknown" else {},
              normalized_ratios=ratios if cat!="unknown" else {},label_valid=valid,recipe=rec,
              geometry_sha256=hashlib.sha256(raw).hexdigest(),step=ref,geometry=physical,family=family,
              descriptor=desc,split=split[split_index],features=[dict(id=k,index=i+1,semantic=k.split("/")[0]) for i,k in enumerate(mesh[3])])
    if abc:
        comp.update(source="abc",source_model_id=abc["source_model_id"],recipe=None,nominal_parameters={},
                    feature_model=rec,provenance={k:abc[k] for k in ("source_url","source_sha256","archive_md5","member","license","confidence","confidence_basis")})
    from ml.preprocessing.annotation.labels import enrich
    enrich(comp)
    images=[]
    render_s=0
    for view in range(views):
        iid=f"{cid}-v{view:02d}"
        render_seed=int.from_bytes(hashlib.sha256(f"{seed}/{iid}".encode()).digest()[:4],"big")
        tick=time.perf_counter()
        rgb,obj,features,depth,paper,meta=render(mesh,rec,render_seed,view,n,backend,phase2b=phase2b)
        render_s+=time.perf_counter()-tick
        for key,folder,suffix,arr in [("rgb","rgb","webp",rgb),("object_mask","masks","png",obj),
                                      ("feature_mask","feature_masks","png",features),("depth","depth","png",depth)]:
            rel=f"processed/{folder}/{iid}.{suffix}"
            payload[rel]=encoded(arr,suffix.upper())
            meta[key]=rel
        if meta["calibration"]["scenario"]=="a4":
            rel=f"processed/masks/{iid}-a4.png"
            payload[rel]=encoded(paper,"PNG")
            meta["calibration"]["mask"]=rel
        meta.update(version="1",image_id=iid,component_id=cid,depth_mm_per_unit=.1)
        images.append(meta)
    if phase2b:
        comp["split"] = "train"
    record=dict(component=comp,images=images,pipeline_revision=3 if phase2b else 2,settings=dict(seed=seed,views=views,resolution=n,renderer=backend),
                elapsed_s=time.perf_counter()-start,render_s=render_s)
    record["artifact_sha256"]={k:hashlib.sha256(v).hexdigest() for k,v in payload.items()}
    if abc: record["artifact_sha256"][ref]=hashlib.sha256((DATA/ref).read_bytes()).hexdigest()
    folder = "processed/annotations/phase2b" if phase2b else "processed/annotations"
    payload[f"{folder}/{cid}.json"]=jsonbytes(record)
    return cid,payload

def records():
    for path in sorted((DATA/"processed/annotations").glob("*.json")):
        yield json.loads(path.read_bytes())

def usage(path):
    from ml.preprocessing.utils.storage import footprint
    return footprint(path)["logical_bytes"]

def recover(data):
    """Finish a prepared transaction after interruption, before resuming workers."""
    txn=data/".work"/"transaction"
    journal=txn/"prepared.json"
    if not txn.exists(): return
    import shutil
    if journal.exists():
        for rel in json.loads(journal.read_bytes()):
            target=(data/rel).resolve()
            if not target.is_relative_to(data.resolve()): raise ValueError("Invalid transaction path")
            pending=txn/"files"/rel
            if pending.exists():
                target.parent.mkdir(exist_ok=True,parents=True)
                replace_with_retry(pending,target)
            elif not target.exists(): raise ValueError("Incomplete prepared transaction")
    # Only this writer's fixed private staging directory is removed.
    shutil.rmtree(txn)

def publish(batch,limit):
    from ml.preprocessing.utils.storage import footprint,allocation
    import shutil
    state=footprint(DATA)
    total=sum(allocation(len(v),state["cluster_bytes"]) for _,payload in batch for v in payload.values())
    if state["allocation_upper_bytes"]+total+1_000_000>=limit or shutil.disk_usage(DATA).free<total+32_000_000: return False
    txn=DATA/".work"/"transaction"
    recover(DATA)
    paths=[]
    for _,payload in batch:
        for rel,v in payload.items():
            path=txn/"files"/rel
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(v)
            paths.append(rel)
    atomic(txn/"prepared.json",jsonbytes(paths))
    recover(DATA)
    return True

