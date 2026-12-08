"""Conservative STEP recognizers. All acceptance decisions use topology and mass properties."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

import cadquery as cq
import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Surface

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/"python-engine")]
from ml.preprocessing.geometry.inspect_shape import cylinder,inspect
from ml.preprocessing.pipeline import atomic,DATA,jsonbytes,usage

def canonical(shape,normal,xdir=None):
    plane=cq.Plane(origin=(0,0,0),normal=normal,xDir=xdir)
    q=shape.moved(plane.location.inverse)
    box=q.BoundingBox()
    return q.translate((-(box.xmin+box.xmax)/2,-(box.ymin+box.ymax)/2,-box.zmin))

def classify(shape):
    faces=shape.Faces()
    types=Counter(f.geomType() for f in faces)
    if len(shape.Solids())!=1 or not shape.isValid() or shape.Volume()<=0: raise ValueError("Invalid or multi-solid candidate")
    if set(types)-{"PLANE","CYLINDER"} or not types["CYLINDER"]: raise ValueError("Outside supported analytic recognizers")
    planar=[f for f in faces if f.geomType()=="PLANE"]
    if not planar: raise ValueError("Missing end planes")
    candidates=[f for f in planar if len(f.Wires())>=3]
    if not candidates:
        return recognize_shaft(shape,faces)
    cap=max(candidates,key=lambda f:f.Area())
    boundary=cap.outerWire().Edges()
    rect=len(boundary)==4 and all(e.geomType()=="LINE" for e in boundary)
    circular=len(boundary)==1 and boundary[0].geomType()=="CIRCLE" and boundary[0].IsClosed()
    if not rect and not circular: raise ValueError("Ambiguous plate outline")
    xdir=max(boundary,key=lambda e:e.Length()).tangentAt() if rect else None
    q=canonical(shape,cap.normalAt(),xdir)
    box=q.BoundingBox()
    l,w,h=box.xlen,box.ylen,box.zlen
    if min(l,w)<4*h or max(l,w)>240 or min(l,w)<12 or h<.5: raise ValueError("Outside calibration or plate aspect range")
    tubes=[(f,cylinder(f)) for f in q.Faces() if f.geomType()=="CYLINDER"]
    if any(c is None or abs(f.BoundingBox().zlen-h)>.001 for f,c in tubes): raise ValueError("Partial or nonparallel cylinder")
    holes=[(x,y,d) for _,(x,y,d) in tubes if not(circular and abs(d-l)<.001)]
    if len(holes)<2: raise ValueError("Insufficient repeated through holes")
    area=(l*w if rect else math.pi*l*l/4)-sum(math.pi*d*d/4 for _,_,d in holes)
    if not np.isclose(area*h,q.Volume(),rtol=1e-5): raise ValueError("Measured volume disagrees with analytical blind-feature exclusion")
    central=[k for k in holes if math.hypot(*k[:2])<.001]
    if central and circular:
        bore=central[0][2]
        pattern=[k for k in holes if k not in central]
        angles=sorted(math.atan2(y,x)%(2*math.pi) for x,y,_ in pattern)
        gaps=np.diff(angles+[angles[0]+2*math.pi]) if angles else []
        radii=[math.hypot(x,y) for x,y,_ in pattern]
        if len(pattern)<3 or np.ptp(radii)>.001 or np.ptp(gaps)>.001: raise ValueError("Ambiguous annular part or eccentric pattern")
        cat,sub="flange","plain"
        p=dict(outer_diameter=l,bore_diameter=bore,thickness=h,pitch_circle_diameter=2*radii[0],
               hub_height=0,raised_face_height=0)
        holes=pattern
    else:
        cat,sub="plate_with_holes","rectangular" if rect else "circular"
        p=dict(length=l,width=w,thickness=h)
        if circular: p["outer_diameter"]=l
    if np.ptp([d for _,_,d in holes])>.001: raise ValueError("Mixed hole diameters outside current label representation")
    holes.sort()
    p.update(hole_count=len(holes),hole_diameter=holes[0][2],hole_centers=[[x,y] for x,y,_ in holes])
    return q,dict(version="1",category=cat,subtype=sub,parameters=p)

def recognize_shaft(shape,faces,*,named_shaft=False):
    cyl=next(f for f in faces if f.geomType()=="CYLINDER")
    normal=BRepAdaptor_Surface(cyl.wrapped).Cylinder().Axis().Direction().Coord()
    q=canonical(shape,normal)
    box=q.BoundingBox()
    if not named_shaft and (box.zlen<1.4*max(box.xlen,box.ylen) or not 10<box.zlen<220): raise ValueError("No supported through-hole plate or elongated turned shaft")
    stages=[]
    for f in q.Faces():
        if f.geomType()=="CYLINDER":
            c=cylinder(f)
            if c is None or math.hypot(*c[:2])>.001: raise ValueError("Off-axis shaft feature")
            b=f.BoundingBox()
            stages.append((b.zmin,b.zmax,c[2]))
    stages.sort()
    if not 2<=len(stages)<=8 or any(abs(s[1]-t[0])>.001 or abs(s[2]-t[2])<.001 for s,t in zip(stages,stages[1:])):
        raise ValueError("Overlapping or noncontiguous stage topology")
    lengths=[b-a for a,b,d in stages]
    ds=[d for a,b,d in stages]
    volume=sum(math.pi*d*d*h/4 for d,h in zip(ds,lengths))
    if not np.isclose(volume,q.Volume(),rtol=1e-5): raise ValueError("Mass inconsistent with solid shaft")
    n=len(ds)
    return q,dict(version="1",category="stepped_shaft",subtype={2:"two_stage",3:"three_stage"}.get(n,"multi_stage"),
                  parameters=dict(stage_count=n,total_length=sum(lengths),stage_lengths=lengths,stage_diameters=ds))

def screen(archive,max_members,limit,seconds=240):
    deadline=time.monotonic()+seconds
    folder=DATA/"raw/abc"
    status=json.loads((folder/"chunk_status.json").read_bytes())
    listing=subprocess.check_output(["tar","-tvf",str(archive)],text=True,encoding="utf8")
    index_path=folder/"screening.jsonl"
    review=[json.loads(line) for line in index_path.read_bytes().splitlines()] if index_path.exists() else []
    done={r["member"] for r in review}
    sizes={}
    for line in listing.splitlines():
        parts=line.split()
        if len(parts)<9: continue
        member=parts[-1]
        if member not in done and re.fullmatch(r"[0-9]{8}/[0-9A-Za-z_]+\.step",member) and 0<int(parts[4])<=350_000:
            sizes[member]=int(parts[4])
            if len(sizes)==max_members: break
    if usage(DATA)+sum(sizes.values())*3+4_000_000>limit: raise ValueError("Selection exceeds dataset budget")
    with tempfile.TemporaryDirectory(dir=DATA/".work",prefix="abc-screen-") as tmp:
        names=Path(tmp)/"members.txt"
        names.write_text("\n".join(sizes)+"\n",encoding="ascii")
        subprocess.run(["tar","-xf",str(archive),"-C",tmp,"-T",str(names)],check=True,timeout=min(seconds,180))
        for member,size in sizes.items():
            if time.monotonic()>=deadline: break
            src=Path(tmp)/member
            evidence=dict(member=member,source_model_id=src.stem,source_url=status["source_url"],
                          archive_md5=status["md5"],license="Creator copyright; see ABC and Onshape terms 1.g.ii",
                          source_sha256=hashlib.sha256(src.read_bytes()).hexdigest())
            try:
                s=cq.importers.importStep(str(src)).val()
                evidence.update(surfaces=Counter(f.geomType() for f in s.Faces()),solids=len(s.Solids()))
                q,rec=classify(s)
                measured,geo=inspect(q,rec)
                out=Path(tmp)/"canonical.step"
                cq.exporters.export(q,str(out))
                canonical_shape=cq.importers.importStep(str(out)).val()
                inspect(canonical_shape,rec)
                rel=f"raw/abc/accepted/{src.stem}.step.gz"
                atomic(DATA/rel,gzip.compress(out.read_bytes(),mtime=0))
                evidence.update(category=rec["category"],step=rel,feature_model=rec,verified_parameters=measured,
                                geometry=geo,confidence_basis="Analytic surface, cross-section, topology and volume agreement",confidence="verified_by_rule")
            except Exception as exc:
                evidence.update(category=None,rejection_reason=str(exc))
            review.append(evidence)
    atomic(folder/"screening.jsonl",b"".join(jsonbytes(r)+b"\n" for r in review))
    print("Screened",len(review),"candidates",Counter(r["category"] for r in review))

def release_archive(folder):
    status_path=folder/"chunk_status.json"
    info=json.loads(status_path.read_bytes())
    archive=(folder/info["name"]).resolve()
    if archive.parent!=folder.resolve() or not re.fullmatch(r"abc_\d{4}_step_v00\.7z",archive.name):
        raise ValueError("Unexpected archive path")
    if archive.is_file() and (folder/"screening.jsonl").is_file():
        with archive.open("rb") as stream: digest=hashlib.file_digest(stream,"md5").hexdigest()
        if digest!=info["md5"]: raise ValueError("Unrecognized download checksum")
        archive.unlink()
        info["cache_released"]=True
        atomic(status_path,jsonbytes(info))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--max-members",type=int,default=160)
    args=parser.parse_args()
    screen(DATA/"raw/abc/abc_0027_step_v00.7z",args.max_members,4_000_000_000)

