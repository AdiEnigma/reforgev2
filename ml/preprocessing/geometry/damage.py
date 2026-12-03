"""Optional chipped gear variants. The nominal family and split are inherited."""
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import cadquery as cq
from cad.generators.components import box
from ml.preprocessing.pipeline import DATA,atomic,encoded,jsonbytes,publish,usage
from ml.preprocessing.geometry.inspect_shape import triangulate
from ml.preprocessing.rendering.views import render

def variants(count,limit):
    if not 0<=count<=12: raise ValueError("Diagnostic subset supports 0..12 variants")
    result=[]
    for path in sorted((DATA/"processed/annotations").glob("spur_gear-*.json")):
        if len(result)>=count: break
        row=json.loads(path.read_bytes())
        c=row["component"]
        if c["source"]!="synthetic": continue
        dest=f"damage/{c['component_id']}"
        record_path=DATA/dest/"damage.json"
        if record_path.exists():
            result.append(json.loads(record_path.read_bytes()))
            continue
        if limit-usage(DATA)<16_000_000: break
        recipe=dict(c["recipe"])
        p=recipe["parameters"]
        m,h,tip=p["module"],p["face_width"],p["outer_diameter"]/2
        x,z=tip-.55*m,.62*h
        width=2.9*m
        recipe["damage_cut"]=dict(x=x,z=z,half_width=width/2)
        with tempfile.TemporaryDirectory(dir=DATA/".work") as tmp:
            step=Path(tmp)/"gear.step"
            step.write_bytes(gzip.decompress((DATA/c["step"]).read_bytes()))
            nominal=cq.importers.importStep(str(step)).val()
            damaged=nominal.cut(box(2*m,width,h,x+m,0,z).val())
            cq.exporters.export(damaged,str(step))
            restored=cq.importers.importStep(str(step)).val()
            raw=step.read_bytes()
        lost=nominal.Volume()-restored.Volume()
        if not restored.isValid() or len(restored.Solids())!=1 or not 0<lost<.02*nominal.Volume():
            raise ValueError("Invalid damaged gear")
        mesh=triangulate(restored,recipe)
        if "damage" not in mesh[3]: raise ValueError("Chip surface missing")
        step_path=dest+"/chipped.step.gz"
        files={step_path:gzip.compress(raw,mtime=0)}
        ims=[]
        for i,im in enumerate(row["images"]):
            rgb,obj,feature,depth,paper,meta=render(mesh,recipe,im["rendering_seed"],i,im["camera"]["size"][0])
            region=(feature==mesh[3].index("damage")+1).astype("uint8")*255
            for key,arr,fmt in [("rgb",rgb,"WEBP"),("damage_mask",region,"PNG")]:
                name=dest+f"/v{i:02d}-{key}."+fmt.lower()
                files[name]=encoded(arr,fmt)
                meta[key]=name
            ims.append(dict(nominal_image=im["image_id"],rgb=meta["rgb"],damage_mask=meta["damage_mask"],
                            visible_damage_pixels=int((region>0).sum()),camera=meta["camera"]))
        record=dict(version="1",damage="single_chipped_tooth",base_component=c["component_id"],family=c["family"],
                    split=c["split"],nominal_step=c["step"],damaged_step=step_path,geometry_sha256=hashlib.sha256(raw).hexdigest(),
                    cut=recipe["damage_cut"],volume_loss_mm3=lost,images=ims)
        files[dest+"/damage.json"]=jsonbytes(record)
        if not publish([(dest,files)],limit): break
        result.append(record)
    compact=[{k:r[k] for k in ("base_component","family","split","damaged_step","volume_loss_mm3")} for r in result]
    atomic(DATA/"manifests/damage.jsonl",b"".join(jsonbytes(r)+b"\n" for r in compact))
    return len(result)

