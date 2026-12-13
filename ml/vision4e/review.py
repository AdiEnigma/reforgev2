"""Verify the default cache and sample duplicate pairs without changing a release."""
from collections import Counter,defaultdict
from io import BytesIO
import json
import zipfile
import cv2
import numpy as np
from PIL import Image, ImageDraw
from .data import CACHE,DATA,manifest
from .pipeline import RESULTS
from ml.preprocessing.utils.storage import footprint


def sheet(pairs,path):
    canvas=Image.new("RGB",(1056,196*((len(pairs)+2)//3)),(23,28,36))
    draw=ImageDraw.Draw(canvas)
    for j,(left,right,label) in enumerate(pairs):
        x=j%3*352
        y=j//3*196
        for k,image in enumerate([left,right]):
            image.thumbnail((172,172))
            canvas.paste(image,(x+k*176,y))
        draw.text((x,y+174),label,fill=(255,255,255))
    canvas.save(path,quality=93)


def audit():
    visual=RESULTS/"visuals"
    visual.mkdir(parents=True,exist_ok=True)
    rows={r["id"]:r for split in ("train","validation","test") for r in manifest("real-"+split)}
    checks=Counter()
    hints=Counter()
    flags=Counter()
    samples=defaultdict(list)
    seen=set()
    for p in sorted(CACHE.glob("*.zip")):
        with zipfile.ZipFile(p) as z:
            meta=json.loads(z.read("metadata.json"))
            if meta["model"][0]!="facebook/sam2.1-hiera-small" or "depth" in meta: continue
            if z.testzip(): raise ValueError(p)
            hints[meta["media"]["hint"]]+=1
            checks["images"]+=1
            for j,item in enumerate(meta["objects"]):
                rid=item["id"]
                row=rows[rid]
                assert rid not in seen and row["verified"]==item["source_verified"]
                seen.add(rid)
                flags.update(item["flags"])
                checks["flagged"]+=int(bool(item["flags"]))
                mask=cv2.imdecode(np.frombuffer(z.read(f"{j}.png"),np.uint8),0)
                assert mask.shape==(row["height"],row["width"])
                checks["masks"]+=1
                checks["proposals"]+=int(bool(item.get("proposal",{}).get("pixels")))
                if not mask.any(): continue
                checks["crop_pairs"]+=1
                group=(row["category"],bool(item["flags"]))
                if len(samples[group])<2:
                    a,b=[Image.open(BytesIO(z.read(f"{j}-{k}.jpg"))).convert("RGB") for k in ("crop","neutral")]
                    samples[group].append((a,b,row["category"]+" / "+(",".join(item["flags"]) or "clear")+" / "+meta["media"]["hint"]))
    assert seen==rows.keys()
    sheet([s for k in sorted(samples) for s in samples[k]],visual/"prompt-review.jpg")
    archives={}
    def read(a,n):
        if a not in archives: archives[a]=zipfile.ZipFile(DATA/a)
        return Image.open(BytesIO(archives[a].read(n))).convert("RGB")
    pairs=[]
    used=set()
    for r in rows.values():
        if r["member"] in used: continue
        for a,n in r.get("also_in",[]):
            typ="resized" if a!=r["archive"] else "renamed" if n.split(".rf.")[0]!=r["member"].split(".rf.")[0] else "re-encoded"
            token=(typ,r["category"])
            if token in used: continue
            used.update([token,r["member"]])
            left=read(r["archive"],r["member"])
            right=read(a,n)
            pairs.append((left,right,typ+" / "+r["category"]))
            break
    for archive in archives.values(): archive.close()
    sheet(pairs,visual/"duplicate-review.jpg")
    print(json.dumps(dict(checks=checks,hints=hints,flags=flags,pairs=len(pairs),storage=footprint(DATA)),indent=2))


if __name__=="__main__": audit()
