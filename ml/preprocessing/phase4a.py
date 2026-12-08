"""Single-writer, opt-in ABC training overlay and evidence audit."""
from collections import Counter,defaultdict
import gzip
import hashlib
import io
import json
from pathlib import Path
import tempfile
import time
import subprocess

import numpy as np
from PIL import Image
from ml.datasets.loader import CLASSES, ComponentDataset, PHASE2B_TRAIN, PHASE4A_TRAIN
from ml.preprocessing.acquisition.abc import MODEL,BASE
from ml.preprocessing.acquisition.brep import read_step, recognize, describe
from ml.preprocessing.acquisition.phase4a_chunks import chunks, selected
from ml.preprocessing.geometry.inspect_shape import triangulate
from ml.preprocessing.pipeline import DATA,RESULTS,atomic,encoded,jsonbytes,publish
from ml.preprocessing.rendering.views import render
from ml.preprocessing.utils.storage import footprint
from ml.preprocessing.screening_ledger import ScreeningLedger

REPORT=RESULTS/"phase4a"
CACHE=DATA/"raw/abc"
LEDGER=REPORT/"screening.jsonl"
LICENSE="Creator retains copyright. ABC dataset, Koch et al., CVPR 2019. See Onshape Terms of Use 1.g.ii."
EXAMPLE=dict(creator="Mark Gibson",document="Mark's First Document",metadata_url=BASE+MODEL.replace("_step_","_metadata_")+".yml",
             source_url=BASE+MODEL+".step",member=MODEL+".step")
TASKS=("category","object_segmentation","semantic_segmentation","normalized_dimensions","physical_dimensions","feature_counts","recipe")


def lines(path):
    return [json.loads(x) for x in path.read_bytes().splitlines()] if path.exists() else []


def historic():
    rows=lines(CACHE/"screening.jsonl")
    reasons=Counter(r["rejection_reason"] for r in rows if not r["category"])
    cats=Counter(r["category"] for r in rows if r["category"])
    topology=sum(reasons.values())-reasons["Mixed hole diameters outside current label representation"]-reasons["Invalid or multi-solid candidate"]-reasons["Outside calibration or plate aspect range"]
    single=json.loads((CACHE/"inspection.json").read_bytes())
    reasons[single["reason"]]+=1
    return dict(examined=len(rows)+1,archive_members=len(rows),individual_examples=1,accepted=sum(cats.values()),accepted_categories=cats,exact_reasons=reasons,
        zero_solid_candidates=sum(r.get("solids")==0 for r in rows),individual_unverified_category=1,invalid_or_non_solid=reasons["Invalid or multi-solid candidate"],unsupported_topology_or_category=topology,
        unsupported_category_alone=None,missing_engineering_labels_only=reasons["Mixed hole diameters outside current label representation"],
        calibration_or_aspect_range=reasons["Outside calibration or plate aspect range"],missing_units_logged=0,
        parsing_failures_logged=0,geometry_duplicates_logged=0,duplicate_source_documents=sum(cats.values())-
        len({r["source_model_id"].split("_")[1] for r in rows if r["category"]}),
        interpretation="Recognizer failures do not establish category incompatibility. Original rules did not audit source units.")


def compactness(area,volume):
    # Rotation, translation, scale and STEP serialization independent. Collisions
    # conservatively withhold a candidate rather than leak it across splits.
    return area**1.5/volume


class UnclassifiedQuota(ValueError):
    pass


def measure(path,title,*,allow_unclassified=True,profile=None):
    profile={} if profile is None else profile
    started=time.perf_counter()
    try:
        shape,source_units,metric=read_step(path)
    finally:
        profile["step_import"]=profile.get("step_import",0)+time.perf_counter()-started
    started=time.perf_counter()
    try:
        return measure_shape(shape,source_units,metric,title,allow_unclassified)
    finally:
        profile["recognition_and_brep"]=profile.get("recognition_and_brep",0)+time.perf_counter()-started


def measure_shape(shape,source_units,metric,title,allow_unclassified):
    raw=describe(shape)
    if raw["solids"]>24: raise ValueError("assembly budget")
    q,cat,sub,p,names=recognize(shape,title)
    if not cat and not allow_unclassified: raise UnclassifiedQuota("unclassified quota")
    info=raw if q is shape else describe(q)
    if not np.allclose([raw["volume"],raw["area"]],[info["volume"],info["area"]],rtol=1e-7):
        raise ValueError("canonical transform changed geometry")
    p={k:v for k,v in p.items() if k not in ("hub_height","raised_face_height") or v>0}
    p["bounding_dimensions"]=info["bounds"]
    return q,source_units,metric,info,cat,sub,p,names


def payload(path,attr,result,seed):
    q,source_units,metric,info,cat,sub,p,names=result
    model=path.stem
    cid="abc-"+model
    raw=path.read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    if model==MODEL and digest!="579e4b3e18709f6888a4179f189926e40c35a35c156392ec593105cf1650a60c":
        raise ValueError("cached example source checksum mismatch")
    ref=f"raw/abc/phase4a/{model}.step.gz"
    files={ref:gzip.compress(raw,mtime=0)}
    mesh=triangulate(q,None,names)
    scale=max(info["bounds"])
    ratios={k:(np.asarray(v)/scale).tolist() for k,v in p.items() if not k.endswith("count") and k!="shield_present"}
    counts={k:v for k,v in p.items() if k.endswith("count")}
    tasks=dict(zip(TASKS,[cat is not None,True,any(n!="body" for n in names),bool(ratios),metric,bool(counts),False],strict=True))
    c=dict(component_id=cid,source="abc",source_model_id=model,source_document_id=model.split("_")[1],
           source_root=1,source_root_policy="First transferred STEP root; preserve its complete solid assembly",
           category=cat,subtype=sub,step=ref,split="train",source_units=source_units,units="mm" if metric else None,
           geometry_sha256=digest,provenance=dict(attr,license=LICENSE,source_sha256=digest),
           brep=info,brep_coordinate_units="mm" if metric else "unscaled importer coordinates",
           face_semantics=names,unassigned_body=True,recipe=None,nominal_parameters={},availability=tasks,
           verified_parameters=p if metric else counts,normalized_ratios=ratios,label_valid={k:True for k in p},
           features=[dict(id=k,index=i+1,semantic=k.split("/")[0]) for i,k in enumerate(mesh[3])])
    if metric and sub and cat in ("flange","plate_with_holes","stepped_shaft","bracket","bearing"):
        from cad.generators.components import build
        from ml.evaluation.reconstruction import distances,tessellation
        params={k:v for k,v in p.items() if k!="bounding_dimensions"}
        if cat=="flange":
            params.setdefault("hub_height",0)
            params.setdefault("raised_face_height",0)
        recipe=dict(version="1",category=cat,subtype=sub,parameters=params)
        try:
            rebuilt=build(recipe)
            metrics=distances(tessellation(rebuilt),tessellation(q),rebuilt.Volume(),q.Volume(),False)
            c["reconstruction_comparison"]=metrics
            if metrics["volumetric_iou"]>.995 and metrics["volume_absolute_relative_error"]<1e-6 and q.cut(rebuilt).Volume()<q.Volume()*1e-7:
                c["reconstructed_recipe"]=recipe
                tasks["recipe"]=True
        except (KeyError,ValueError,RuntimeError):
            pass
    images=[]
    for i in range(8):
        iid=f"{cid}-v{i:02d}"
        rng=int.from_bytes(hashlib.sha256(f"{seed}/{iid}".encode()).digest()[:4],"big")
        rgb,obj,mask,_,paper,meta=render(mesh,{"category":cat or "unknown"},rng,i,384,"cpu",True,uncalibrated=not metric)
        for key,array,ext in (("rgb",rgb,"webp"),("object_mask",obj,"png"),("feature_mask",mask,"png")):
            rel=f"processed/phase4a/{iid}-{key}.{ext}"
            files[rel]=encoded(array,ext.upper())
            meta[key]=rel
        if meta["calibration"]["scenario"]=="a4":
            rel=f"processed/phase4a/{iid}-a4.png"
            files[rel]=encoded(paper,"PNG")
            meta["calibration"]["mask"]=rel
        meta.update(component_id=cid,image_id=iid)
        images.append(meta)
    rec=dict(component=c,images=images,settings=dict(resolution=384,views=8,renderer="cpu",seed=seed),
             artifact_sha256={k:hashlib.sha256(v).hexdigest() for k,v in files.items()})
    rel=f"processed/annotations/phase4a/{cid}.json"
    files[rel]=jsonbytes(rec)
    return dict(component_id=cid,split="train",category=cat,annotation=rel),files


def validate(row,work,files=None):
    def read(rel): return files[rel] if files is not None else (DATA/rel).read_bytes()
    r=json.loads(read(row["annotation"]))
    c=r["component"]
    if row["split"]!="train" or c["split"]!="train" or c["component_id"]!=row["component_id"] or c["category"]!=row["category"] or len(r["images"])!=8:
        raise ValueError("overlay manifest mismatch")
    for rel,digest in r["artifact_sha256"].items():
        if hashlib.sha256(read(rel)).hexdigest()!=digest: raise ValueError("artifact checksum mismatch")
    path=work/"verify.step"
    path.write_bytes(gzip.decompress(read(c["step"])))
    if hashlib.sha256(path.read_bytes()).hexdigest()!=c["geometry_sha256"]: raise ValueError("source checksum mismatch")
    _,_,metric,info,cat,sub,p,names=measure(path,c["provenance"]["document"])
    if (cat,sub,names,metric)!=(c["category"],c["subtype"],c["face_semantics"],c["availability"]["physical_dimensions"]) or jsonbytes(info)!=jsonbytes(c["brep"]):
        raise ValueError("saved STEP evidence mismatch")
    for key,value in c["verified_parameters"].items():
        if not np.allclose(value,p[key]): raise ValueError("engineering parameter mismatch")
    for key,value in c["normalized_ratios"].items():
        if not np.allclose(value,np.asarray(p[key])/max(info["bounds"])): raise ValueError("normalized dimension mismatch")
    for im in r["images"]:
        if not metric and im["calibration"]["scenario"]!="uncalibrated": raise ValueError("scale evidence without source units")
        obj=np.array(Image.open(io.BytesIO(read(im["object_mask"]))))>0
        mask=np.array(Image.open(io.BytesIO(read(im["feature_mask"]))))
        if obj.shape!=(384,384) or not obj.any() or not np.array_equal(mask>0,obj) or mask.max()>len(c["features"]):
            raise ValueError("render correspondence mismatch")
        for f in im["features"]:
            if np.count_nonzero(mask==f["index"])!=f["visible_pixels"]: raise ValueError("visibility mismatch")
    return c


def write_report(path,data):
    try:
        atomic(path,data)
    except OSError as exc:
        print(f"Could not publish benchmark report {path.name} ({exc}).",flush=True)


def gallery(rows):
    for row in rows[:4]:
        r=json.loads((DATA/row["annotation"]).read_bytes())
        c=r["component"]
        sheet=Image.new("RGB",(384*3,384*2))
        for j,i in enumerate((1,7)):
            im=r["images"][i]
            with Image.open(DATA/im["rgb"]) as image: rgb=np.asarray(image.convert("RGB"))
            with Image.open(DATA/im["feature_mask"]) as image: mask=np.array(image)
            obj=mask>0
            tint=rgb.copy()
            tint[obj]=(rgb[obj]*.55+[85,65,12]).astype("uint8")
            for f in c["features"]:
                if f["id"]!="body": tint[mask==f["index"]]=[32,190,156]
            for k,a in enumerate([rgb,(obj*255).astype("uint8"),tint]):
                sheet.paste(Image.fromarray(a),(384*k,384*j))
        write_report(REPORT/(c["component_id"]+".png"),encoded(np.asarray(sheet),"PNG"))
        from itertools import combinations
        holes=c["brep"]["holes"]
        spacing=[]
        for a,b in combinations(holes,2):
            ends=np.asarray(a["end_centers"])
            axis=(ends[1]-ends[0])/a["depth"]
            other=np.diff(b["end_centers"],axis=0)[0]/b["depth"]
            if abs(axis@other)>.99999:
                spacing.append(dict(faces=[a["face"],b["face"]],distance=float(np.linalg.norm(np.cross(axis,ends[0]-b["end_centers"][0])))))
        write_report(REPORT/(c["component_id"]+".json"),jsonbytes(dict(source_step=c["step"],source_root=c["source_root"],parameters=c["verified_parameters"],
               image_columns=["RGB","object mask","overlay: amber object, green verified semantic face"],parallel_hole_spacing=spacing,units=c["units"],
               unavailable=[k for k,v in c["availability"].items() if not v],source=c["provenance"],brep=c["brep"])))

def run(args,start):
    if not 1<=args.abc_target<=600 or args.abc_members<0 or args.download_limit<0 or args.abc_chunk is not None and not 0<=args.abc_chunk<100:
        raise SystemExit("Invalid ABC target, chunk or budget")
    REPORT.mkdir(exist_ok=True,parents=True)
    manifest=DATA/PHASE4A_TRAIN
    rows=lines(manifest)
    if rows and not (args.resume or args.validate_only or args.report_only): raise SystemExit("Pass --resume for an existing overlay")
    history=historic()
    write_report(REPORT/"historical_screening.json",jsonbytes(history))
    docs=set()
    mass=[]
    hashes=set()
    families=defaultdict(list)
    from ml.preprocessing.validation.families import signature
    base=ComponentDataset("all",DATA)
    overlay=lines(DATA/PHASE2B_TRAIN)
    train=sum(r["split"]=="train" for r in base.index)+len(overlay)
    if train!=3000: raise ValueError("Expected frozen 3000-component training release")
    from ml.models.parameter_registry import release_fingerprint
    fingerprint=release_fingerprint(str(DATA),True)
    pin=DATA/"processed/annotations/phase4a/base.sha256"
    if rows and pin.read_text()!=fingerprint: raise ValueError("Base release changed")
    for row in base.index+overlay:
        c=json.loads((DATA/row["annotation"]).read_bytes())["component"]
        g=c["geometry"]
        mass.append(compactness(g["surface_area_mm2"],g["volume_mm3"]))
        hashes.add(c["geometry_sha256"])
        if c["category"] in CLASSES[:-1]:
            key,vector=signature(c)
            families[key].append(vector)
        if c["source"]=="abc": docs.add(c["source_model_id"].split("_")[1])
    def duplicate(doc,digest,info):
        if doc in docs: return "duplicate source document"
        x=compactness(info["area"],info["volume"])
        if digest in hashes or np.isclose(mass,x,rtol=2e-6,atol=0).any(): return "duplicate geometry or compactness collision"
    def family_check(c,register=False):
        if not c["category"] or not c["units"]: return
        g=c["brep"]
        key,vec=signature(dict(c,geometry=dict(surface_area_mm2=g["area"],volume_mm3=g["volume"])))
        if any(np.max(abs(v-vec))<=.015 for v in families[key]):
            raise ValueError("near duplicate geometry family")
        if register: families[key].append(vec)
    accepted=[]
    def remember(c):
        reason=duplicate(c["source_document_id"],c["geometry_sha256"],c["brep"])
        if reason: raise ValueError(reason)
        docs.add(c["source_document_id"])
        hashes.add(c["geometry_sha256"])
        mass.append(compactness(c["brep"]["area"],c["brep"]["volume"]))
        family_check(c,True)
        accepted.append(c)
    stats={"download_bytes":0}
    stop="cache exhausted"
    acquisition_failed=False
    checked=0
    ledger=ScreeningLedger(LEDGER,DATA/".work"/"phase4a-screening.jsonl")
    profile={}
    screened=0
    unclassified_limit=max(1,args.abc_target//5)

    def log(model,status):
        nonlocal screened
        tick=time.perf_counter()
        ledger.append(model,status,args.abc_target)
        profile["checkpoint"]=profile.get("checkpoint",0)+time.perf_counter()-tick
        screened+=1
        elapsed=time.monotonic()-start
        reasons=Counter(e["status"] for e in ledger.current.values() if e["status"]!="accepted")
        print(f"ABC {screened} screened this run ({len(ledger.current)} unique), "
              f"{len(accepted)} accepted, {sum(c['category'] is not None for c in accepted)} category-verified, "
              f"{60*screened/max(elapsed,.001):.1f}/min, {elapsed:.1f}s | {dict(reasons)}",flush=True)

    def skip_duplicate_document(model):
        if model.split("_")[1] in docs:
            log(model,"duplicate source document")
            return True
        return False

    deadline=start+args.time_limit
    with tempfile.TemporaryDirectory(dir=DATA/".work",prefix="phase4a-") as tmp:
        work=Path(tmp)
        for row in rows:
            c=validate(row,work) if args.validate_only else json.loads((DATA/row["annotation"]).read_bytes())["component"]
            remember(c)
            if args.validate_only: checked+=1
        ledger.reconcile((c["source_model_id"] for c in accepted),args.abc_target)
        seen={model for model,row in ledger.current.items() if row["status"]!="unpublished"
              and (row["status"]!="unclassified quota" or max(1,row.get("target",0)//5)>=unclassified_limit)}
        def candidates():
            # Existing canonical imports are already covered by their source documents.
            for r in lines(CACHE/"screening.jsonl"):
                if r["category"] and r["source_model_id"] not in seen and r["source_model_id"].split("_")[1] in docs:
                    log(r["source_model_id"],"duplicate source document")
                    seen.add(r["source_model_id"])
            if MODEL not in seen and (CACHE/(MODEL+".step")).exists(): yield CACHE/(MODEL+".step"),EXAMPLE
            if args.abc_chunk is not None:
                free=args.storage_limit-footprint(DATA)["allocation_upper_bytes"]-192_000_000
                archives=chunks(CACHE/"phase4a-cache",args.abc_chunk,args.download_limit,free,deadline,stats)
                yield from selected(archives,work,seen,args.abc_members or 1000,deadline,skip=skip_duplicate_document,profile=profile)
        if not (args.validate_only or args.report_only):
            stream=candidates()
            try:
                while len(rows)<args.abc_target and time.monotonic()<deadline:
                    candidate=next(stream,None)
                    if candidate is None: break
                    path,attr=candidate
                    model=path.stem
                    doc=model.split("_")[1]
                    if skip_duplicate_document(model):
                        continue
                    try:
                        digest=hashlib.sha256(path.read_bytes()).hexdigest()
                        if digest in hashes: raise ValueError("duplicate geometry or compactness collision")
                        quota_available=sum(c["category"] is None for c in accepted)<unclassified_limit
                        result=measure(path,attr["document"],allow_unclassified=quota_available,profile=profile)
                        _,_,metric,info,category,subtype,parameters,_=result
                        reason=duplicate(doc,digest,info)
                        if reason: raise ValueError(reason)
                        family_check(dict(category=category,subtype=subtype,units=metric,brep=info,
                                          verified_parameters=parameters))
                        tick=time.perf_counter()
                        row,files=payload(path,attr,result,args.seed)
                        c=validate(row,work,files)
                        profile["render_and_validate"]=profile.get("render_and_validate",0)+time.perf_counter()-tick
                    except (ValueError,RuntimeError,IndexError,StopIteration) as exc:
                        log(model,str(exc) or type(exc).__name__)
                        continue
                    release={PHASE4A_TRAIN.as_posix():b"".join(jsonbytes(r)+b"\n" for r in [*rows,row]),
                             pin.relative_to(DATA).as_posix():fingerprint.encode()}
                    if not publish([(model,files),("manifest",release)],args.storage_limit):
                        stop="storage limit"
                        break
                    rows.append(row)
                    remember(c)
                    log(model,"accepted")
                    checked+=1
                if len(rows)>=args.abc_target: stop="target reached"
                elif time.monotonic()>=deadline: stop="time limit"
                elif args.abc_chunk is not None and stop=="cache exhausted": stop="selected archive member budget or eligible pool exhausted"
            except (OSError,ValueError,subprocess.SubprocessError) as exc:
                stop=str(exc)
                acquisition_failed=True
            finally:
                stream.close()
        else: stop="validation" if args.validate_only else "report only"
    ledger.publish()
    gallery(rows)
    cats=Counter(c["category"] or "unclassified" for c in accepted)
    storage=footprint(DATA)
    report=dict(frozen_training_components=train,release_fingerprint=fingerprint,target=args.abc_target,
        unique_candidates=len(ledger.current),outcomes=Counter(e["status"] for e in ledger.current.values()),
        screening=dict(screened_this_run=screened,elapsed_seconds=time.monotonic()-start,
                       candidates_per_minute=60*screened/max(time.monotonic()-start,.001),
                       profile_seconds=profile,report_publish_seconds=ledger.publish_seconds,
                       deferred_report_publications=ledger.deferred),
        accepted=len(rows),categories=cats,missing_categories=[k for k in CLASSES[:-1] if not cats[k]],
        full_label=sum(all(c["availability"].values()) for c in accepted),partial_label=sum(not all(c["availability"].values()) for c in accepted),task_coverage={k:sum(c["availability"][k] for c in accepted) for k in TASKS},
        physical_parameter_coverage=Counter(k for c in accepted for k in c["verified_parameters"] if c["units"]),
        normalized_parameter_coverage=Counter(k for c in accepted for k in c["normalized_ratios"]),
        unique_source_documents=len({c["source_document_id"] for c in accepted}),
        surface_types=Counter(k for c in accepted for k in c["brep"]["surfaces"]),
        distinct_surface_histograms=len({tuple(sorted(c["brep"]["surfaces"].items())) for c in accepted}),
        validation=dict(verified_records_this_run=checked,split_and_duplicate_checks=len(rows),within_storage_cap=storage["allocation_upper_bytes"]<args.storage_limit),
        storage=storage,download_bytes_this_run=stats["download_bytes"],stop=stop)
    write_report(REPORT/("validation.json" if args.validate_only else "release.json"),jsonbytes(report))
    print(json.dumps(report,indent=2))
    return int(acquisition_failed or not report["validation"]["within_storage_cap"] or (args.validate_only and not rows))
