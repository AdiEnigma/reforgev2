"""Independent artifact and contract audit; streams one component at a time."""
import hashlib
import io
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from jsonschema import Draft202012Validator
from referencing import Registry,Resource
from cad.generators.components import CATEGORIES
from ml.preprocessing.pipeline import DATA,ROOT,RESULTS,atomic,records,usage

def family_key(c): return (c["category"],c["subtype"])
def near_family(a,b):
    if family_key(a)!=family_key(b): return False
    x,y=a["descriptor"][2],b["descriptor"][2]
    return x.keys()==y.keys() and all(np.asarray(x[k]).shape==np.asarray(y[k]).shape and
           np.allclose(np.asarray(x[k],dtype=float),np.asarray(y[k],dtype=float),atol=.005,rtol=0) for k in x)

def dump(path,o): atomic(path,json.dumps(o,indent=2,allow_nan=False).encode())
def loadimg(im,k): return np.asarray(Image.open(DATA/im[k]))

@lru_cache(maxsize=1)
def schema_validators():
    schemas={p.stem:json.loads(p.read_bytes()) for p in (ROOT/"configs/schemas").glob("*.json")}
    registry=Registry().with_resources((v["$id"],Resource.from_contents(v)) for v in schemas.values() if "$id" in v)
    return {name:Draft202012Validator(v,registry=registry) for name,v in schemas.items()}

def audit_record(rec,validators,payload=None):
    c=rec["component"]
    validators["ComponentAnnotation"].validate(c)
    buffers={}
    for rel,digest in rec["artifact_sha256"].items():
        path=(DATA/rel).resolve()
        if not path.is_relative_to(DATA): raise ValueError("Path outside dataset")
        buffers[rel]=payload[rel] if payload is not None and rel in payload else path.read_bytes()
        if hashlib.sha256(buffers[rel]).hexdigest()!=digest:
            raise ValueError("Artifact integrity error "+rel)
    def image(im,key):
        with Image.open(io.BytesIO(buffers[im[key]])) as src: return np.array(src)
    if c["step"] not in buffers: raise ValueError("STEP missing from integrity manifest")
    if len(rec["images"])!=rec["settings"]["views"]: raise ValueError("Incomplete view set")
    if any(ok!=(k in c["verified_parameters"]) for k,ok in c["label_valid"].items()): raise ValueError("Regression mask")
    for im in rec["images"]:
        validators["ImageAnnotation"].validate(im)
        if im["component_id"]!=c["component_id"]: raise ValueError("Component mismatch")
        rgb=image(im,"rgb")
        obj=image(im,"object_mask")>0
        lab=image(im,"feature_mask")
        dep=image(im,"depth")
        n=rec["settings"]["resolution"]
        if rgb.shape!=(n,n,3) or lab.shape!=(n,n) or dep.shape!=(n,n) or not np.array_equal(obj,lab>0) or not obj.any():
            raise ValueError("Mask alignment or image dimensions")
        intensity=rgb[obj].mean()
        if intensity<8 or intensity>251: raise ValueError("Underexposed or overexposed object")
        if rgb[obj].std()<1 and abs(intensity-rgb[~obj].mean())<3: raise ValueError("Indistinguishable object silhouette")
        valid=obj.copy()
        if im["calibration"]["scenario"]=="a4":
            paper=image(im["calibration"],"mask")>0
            if (paper&obj).any() or not paper.any(): raise ValueError("Reference mask")
            valid|=paper
        from ml.preprocessing.rendering.views import project
        e=im["calibration"]
        if e["scenario"]=="a4":
            corners=np.array(e["corners_world_mm"])
            if not np.allclose(project(corners,im["camera"])[:,:2],e["corners_px"]): raise ValueError("A4 projection mismatch")
        if e["scenario"]=="manual":
            ends=np.array(e["endpoints_world_mm"])
            if not np.isclose(np.linalg.norm(ends[1]-ends[0]),e["value"]) or not np.allclose(project(ends,im["camera"])[:,:2],e["endpoints_px"]):
                raise ValueError("Manual evidence mismatch")
        if not np.array_equal(dep>0,valid): raise ValueError("Metric depth coverage")
        near,far=im["camera"]["clipping"]
        if dep[valid].min()*.1<near-.051 or dep[valid].max()*.1>far+.051: raise ValueError("Metric depth range")
        hist=np.bincount(lab.ravel(),minlength=len(c["features"])+1)
        if [(f["feature_id"],f["index"]) for f in im["features"]]!=[(f["id"],f["index"]) for f in c["features"]]:
            raise ValueError("CAD feature identity mismatch")
        for f in im["features"]:
            if hist[f["index"]]!=f["visible_pixels"] or f["visible_pixels"]>f["projected_pixels"]: raise ValueError("Feature visibility")

def sheet(examples):
    n=128
    rows=[]
    for cat,rec in examples.items():
        for view in [0,5,6]:
            if view>=len(rec["images"]): continue
            im=rec["images"][view]
            rgb=Image.open(DATA/im["rgb"]).convert("RGB")
            lab=loadimg(im,"feature_mask").astype(np.int32)
            depth=loadimg(im,"depth").astype(float)
            valid=depth>0
            depth[valid]=55+200*(depth[valid]-depth[valid].min())/max(1,np.ptp(depth[valid]))
            overlay=rgb.copy()
            draw=ImageDraw.Draw(overlay)
            for f in im["features"]:
                if f["keypoint_visible"]:
                    x,y=f["keypoint_px"]
                    draw.ellipse((x-2,y-2,x+2,y+2),fill="red")
            if im["calibration"]["scenario"]=="a4":
                corners=[tuple(pt) for pt in im["calibration"]["corners_px"]]
                draw.line(corners+[corners[0]],fill="lime",width=2)
            elif im["calibration"]["scenario"]=="manual":
                ends=[tuple(pt) for pt in im["calibration"]["endpoints_px"]]
                draw.line(ends,fill="orange",width=2)
            rows.append((cat+" / "+str(view),[rgb,Image.open(DATA/im["object_mask"]),Image.fromarray(np.uint8(lab[:,:,None]*[73,151,229]%256)),Image.fromarray(depth.astype(np.uint8)),overlay]))
    if not rows:return
    out=Image.new("RGB",(5*n,len(rows)*(n+18)),"white")
    draw=ImageDraw.Draw(out)
    for i,(label,images) in enumerate(rows):
        y=i*(n+18)
        draw.text((2,y+2),label,fill="black")
        for j,img in enumerate(images): out.paste(img.resize((n,n)),(j*n,y+18))
    out.save(RESULTS/"contact_sheet.jpg",quality=88)

def audit_path(path):
    try:
        audit_record(json.loads(path.read_bytes()),schema_validators())
    except Exception as e:
        return f"{path.stem}: {str(e)[:400]}"
    return None

def finalize(full=False,pilot=False,reconcile=False):
    tick=time.monotonic()
    RESULTS.mkdir(parents=True,exist_ok=True)
    cats,images,subs,splits,scenarios,missing,labels=[Counter() for _ in range(7)]
    renderers=Counter()
    overlaps=[]
    fractions={}
    groups={}
    examples={}
    errors=[]
    dup=valid=total_images=abc_total=0
    elapsed=render_s=0.
    manifests=[]
    from ml.preprocessing.validation.families import cluster
    assignments,pairs=cluster([rec["component"] for rec in records()])
    if reconcile:
        from ml.preprocessing.annotation.labels import enrich
        for rec in records():
            c=rec["component"]
            target,family=assignments[c["component_id"]]
            if target!=c["split"] or family!=c.get("split_family",c["family"]) or "parameter_status" not in c:
                enrich(c)
                c.update(split=target,split_family=family)
                atomic(DATA/f"processed/annotations/{c['component_id']}.json",json.dumps(rec,separators=(",",":")).encode())
    if full:
        paths=sorted((DATA/"processed/annotations").glob("*.json"))
        if len(paths)>40:
            with ProcessPoolExecutor(3) as pool:
                errors.extend(e for e in pool.map(audit_path,paths,chunksize=6) if e)
        else:
            errors.extend(e for e in map(audit_path,paths) if e)
    for rec in records():
        c=rec["component"]
        cid,cat=c["component_id"],c["category"]
        if c["split"]!=assignments[cid][0]: errors.append("Near-duplicate family crosses splits: "+cid)
        for other in groups.setdefault(family_key(c),[]):
            if near_family(c,other):
                dup+=1
                errors.append(f"Near duplicate {cid} / {other['component_id']}")
        groups[family_key(c)].append(c)
        examples.setdefault(cat,rec)
        cats[cat]+=1
        images[cat]+=len(rec["images"])
        subs[cat+"/"+c["subtype"]]+=1
        splits[cat+"/"+c["split"]]+=1
        for k,v in c["label_valid"].items():
            labels[cat+"/"+k]+=1
            if not v: missing[cat+"/"+k]+=1
        for im in rec["images"]:
            scenario=im["calibration"]["scenario"]
            scenarios[cat+"/"+scenario]+=1
            renderers[im["quality"]["renderer"]]+=1
            fraction=im["quality"]["object_fraction"]
            fractions.setdefault(scenario,[]).append(fraction)
            alignment=im["quality"].get("framebuffer_alignment")
            if isinstance(alignment,(float,int)): overlaps.append(alignment)
        valid+=int(c["geometry"]["valid"])
        abc_total+=int(c["source"]=="abc")
        total_images+=len(rec["images"])
        elapsed+=rec["elapsed_s"]
        render_s+=rec["render_s"]
        manifests.append(dict(component_id=cid,category=cat,split=c["split"],annotation=f"processed/annotations/{cid}.json"))
    damage=[]
    for path in sorted((DATA/"damage").glob("*/damage.json")):
        d=json.loads(path.read_bytes())
        base=d["base_component"]
        if reconcile and d["split"]!=assignments[base][0]:
            d["split"]=assignments[base][0]
            atomic(path,json.dumps(d,separators=(",",":")).encode())
        if d["split"]!=assignments[base][0] or not (DATA/d["nominal_step"]).is_file():
            errors.append("Damage family mismatch "+base)
        if full:
            import gzip
            raw=gzip.decompress((DATA/d["damaged_step"]).read_bytes())
            if hashlib.sha256(raw).hexdigest()!=d["geometry_sha256"]: errors.append("Damaged STEP checksum "+base)
            for im in d["images"]:
                pixels=loadimg(im,"damage_mask")
                if (pixels>0).sum()!=im["visible_damage_pixels"] or loadimg(im,"rgb").shape[:2]!=pixels.shape:
                    errors.append("Damage mask mismatch "+base)
        damage.append(d)
    if damage:
        atomic(DATA/"manifests/damage.jsonl",b"".join(json.dumps({k:r[k] for k in ("base_component","family","split","damaged_step","volume_loss_mm3")}).encode()+b"\n" for r in damage))
    for split in ["train","validation","test","all"]:
        selected=[m for m in manifests if split=="all" or m["split"]==split]
        path=DATA/("manifests" if split=="all" else "splits")/(split+".jsonl")
        atomic(path,("".join(json.dumps(m)+"\n" for m in selected)).encode())
    abc=DATA/"raw/abc/inspection.json"
    rejected=int(abc.exists() and json.loads(abc.read_bytes())["assignment"] is None)
    screening=DATA/"raw/abc/screening.jsonl"
    reviewed=[json.loads(line) for line in screening.read_bytes().splitlines()] if screening.exists() else []
    statistics=dict(components=sum(cats.values()),by_category=cats,images=total_images,images_by_category=images,
                    synthetic=sum(cats.values())-abc_total,accepted_abc=abc_total,abc_reviewed=int(abc.exists())+len(reviewed),
                    rejected_abc=rejected+sum(row["category"] is None for row in reviewed),
                    abc_verified_candidates=sum(bool(row["category"]) for row in reviewed),
                    abc_screen_rejection_reasons=Counter(row["rejection_reason"] for row in reviewed if not row["category"]),
                    abc_verified_excluded_from_release=sum(bool(row["category"]) for row in reviewed)-abc_total,
                    renderers=renderers,framebuffer_iou_min=min(overlaps,default=None),
                    object_fraction_median={k:float(np.median(v)) for k,v in fractions.items()},
                    diagnostic_damaged_gears=len(damage),diagnostic_damage_images=sum(len(r["images"]) for r in damage),
                    unknown=cats["unknown"],by_subtype=subs,split_counts=splits,calibration_counts=scenarios,
                    missing_labels=missing,label_occurrences=labels,valid_cad=valid)
    dump(RESULTS/"dataset_statistics.json",statistics)
    from ml.preprocessing.utils.storage import footprint
    fs=footprint(DATA)
    dep=footprint(ROOT/".venv")
    acquisition=usage(DATA/"raw/abc")
    storage=dict(dataset_bytes=fs["logical_bytes"],dataset_allocation_upper_bytes=fs["allocation_upper_bytes"],
                 volume_cluster_bytes=fs["cluster_bytes"],dataset_files=fs["files"],limit_bytes=4_000_000_000,
                 venv_bytes=dep["logical_bytes"],venv_allocation_upper_bytes=dep["allocation_upper_bytes"],abc_acquisition_bytes=acquisition,
                 pretrained_weight_bytes=0,projected_sprint_bytes=round((fs["logical_bytes"]-acquisition)*1050/max(1,sum(cats.values())))+acquisition)
    dump(RESULTS/"storage_report.json",storage)
    runs=RESULTS/"runs.jsonl"
    perf=dict(component_worker_seconds=elapsed,render_worker_seconds=render_s,
              images_per_render_worker_second=total_images/render_s if render_s else None,
              generation_runs=[json.loads(l) for l in runs.read_text().splitlines()] if runs.exists() else [])
    dump(RESULTS/"generation_performance.json",perf)
    audit=dict(passed=full and bool(manifests) and not errors,components_checked=sum(cats.values()) if full else 0,
               images_checked=total_images if full else 0,normalized_fingerprint_duplicates=dup,
               near_duplicate_pairs=len(pairs),near_duplicate_tolerance=.015,
               cross_split_near_duplicates=sum(1 for e in errors if "crosses splits" in e),
               errors=errors,validation_seconds=time.monotonic()-tick)
    if full: dump(RESULTS/"dataset_validation.json",audit)
    if pilot and all(cats[k]==10 and images[k]==80 for k in CATEGORIES) and cats["unknown"]>0:
        dump(RESULTS/"pilot_validation.json",audit)
    sheet(examples)
    (RESULTS/"inspection.html").write_text('<!doctype html><title>ReForge dataset</title><h1>Dataset inspection</h1><p>RGB, object silhouette, feature instances, camera depth and visible keypoints. Green outlines mark A4 corners.</p><img src="contact_sheet.jpg" alt="Category contact sheet"><pre>'+json.dumps(statistics,indent=2)+'</pre>',encoding="utf8")
    print(json.dumps(dict(components=sum(cats.values()),images=total_images,bytes=storage["dataset_bytes"],errors=errors[:4])),flush=True)
    return int(bool(errors) or (full and not audit["passed"]))

