"""Screen Phase 4D archive candidates for prior exposure before Phase 4G inference."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import zipfile

from PIL import Image

from .data import DATA, manifest
from .independent import DIGEST, ROOT, local, read_annotations
from ml.preprocessing.phase4d import group_key

OUT = ROOT/"reports/phase4g/archive"
TARGETS = {"gear":"spur_gear","bearing":"bearing","flange":"flange"}


def digest(path):
    with path.open("rb") as stream:
        import hashlib
        return hashlib.file_digest(stream,"sha256").hexdigest()


def asset_hashes(path):
    scenes=read_annotations(path)
    assets=set()
    for scene in scenes:
        assets.add(scene["image"])
        for obj in scene["objects"]:
            if obj["category"] not in TARGETS.values():
                raise ValueError("Only three archive target labels are allowed")
            if obj.get("mask"): assets.add(obj["mask"])
    return {name:digest(local(path.parent,name)) for name in sorted(assets)}


def lock_data(path):
    return dict(annotations_sha256=digest(path),assets_sha256=asset_hashes(path),
                inference_policy_sha256=DIGEST)


def verify_lock(path,lock):
    if json.loads(lock.read_bytes())!=lock_data(path):
        raise ValueError("Archive cohort digest mismatch")


def aliases(row):
    return {(row["archive"],row["member"]),*map(tuple,row.get("also_in",[]))}


def exclusions(row,used_groups,used_hashes,used_files,reviewed_stems):
    reasons=[]
    if row["group"] in used_groups: reasons.append("exposed group")
    if row["pixel_hash"] in used_hashes: reasons.append("exposed pixels or reviewed duplicate pair")
    if aliases(row)&used_files: reasons.append("exposed member or archive alias")
    if any(group_key(member) in reviewed_stems for _,member in aliases(row)):
        reasons.append("reviewed source stem")
    return reasons


def reviewed_files(sources,reviews):
    files=set()
    resolved=set()
    for name,source in sources.items():
        archive=f"incoming/{name}-v1.zip"
        if digest(DATA/archive)!=source["sha256"]: raise ValueError("Source archive digest mismatch")
        with zipfile.ZipFile(DATA/archive) as z:
            for member in sorted(n for n in z.namelist() if n.endswith("_annotations.coco.json")):
                doc=json.loads(z.read(member))
                images={i["id"]:i["file_name"] for i in doc["images"]}
                for a in doc["annotations"]:
                    key=f"{source['sha256']}/{member}/{a['id']}"
                    if key in reviews:
                        resolved.add(key)
                        files.add((archive,str(PurePosixPath(member).parent/images[a["image_id"]])))
    if resolved!=set(reviews): raise ValueError("Unresolved historic review IDs")
    return files


def screen():
    sources=json.loads((ROOT/"reports/phase4d/dataset_audit.json").read_bytes())["sources"]
    active=[r for split in ("train","validation","test") for r in manifest("real-"+split)]
    queue=manifest("review")
    incoming=DATA/"incoming"
    reviewed=reviewed_files(sources,json.loads((incoming/"reviews.json").read_bytes()))
    files=set(reviewed)
    for r in active: files.update(aliases(r))
    for path in (DATA/"phase4e").glob("*.zip"):
        with zipfile.ZipFile(path) as z:
            meta=json.loads(z.read("metadata.json"))
            files.add((meta["archive"],meta["member"]))
    groups={r["group"] for r in active}
    groups.update(r["group"] for r in queue if aliases(r)&files)
    hashes={r["pixel_hash"] for r in active}
    for a,b,_ in json.loads((incoming/"duplicates.json").read_bytes()): hashes.update((a,b))
    for path in (ROOT/"test_images").rglob("*"):
        if path.suffix.lower() in (".jpg",".jpeg",".png",".webp"):
            with Image.open(path) as img: hashes.add(sha256(img.convert("RGB").tobytes()).hexdigest())
    stems={group_key(m) for _,m in reviewed}
    grouped=defaultdict(list)
    for r in queue:
        if r["source_label"] in TARGETS: grouped[r["pixel_hash"]].append(r)
    ledger=[]
    prelim=Counter()
    for pixel_hash,rows in sorted(grouped.items()):
        r=rows[0]
        reasons=exclusions(r,groups,hashes,files,stems)
        labels=sorted({TARGETS[x["source_label"]] for x in rows})
        if not reasons:
            prelim.update(labels)
            reasons.append("prior contact-sheet exposure unresolved: no complete image membership record")
            if not r.get("physical_id"):
                reasons.append("physical-part identity unresolved: filename group only")
        ledger.append(dict(pixel_hash=pixel_hash,group=r["group"],members=sorted(aliases(r)),
            source_categories=labels,source_annotation_ids=[x["id"] for x in rows],
            physical_id=r.get("physical_id"),approved=False,reasons=reasons))
    return ledger,dict(sources={k:{f:v[f] for f in ("url","author","license","version","attribution","sha256")}
        for k,v in sources.items()},resolved_review_members=len(reviewed),source_images_screened=len(ledger),
        candidates_after_recorded_exclusions=dict(prelim),approved={cat:0 for cat in TARGETS.values()},
        status="No group could be cleared against the undocumented membership of development contact sheets.")


def main():
    ledger,summary=screen()
    OUT.mkdir(parents=True,exist_ok=True)
    manifest_path=OUT/"annotations.json"
    lock=OUT/"cohort.lock.json"
    if manifest_path.exists() or lock.exists(): raise FileExistsError("Archive cohort already frozen")
    (OUT/"eligibility.jsonl").write_text("".join(json.dumps(r)+"\n" for r in ledger))
    (OUT/"screening.json").write_text(json.dumps(summary,indent=2))
    manifest_path.write_text('{"images":[]}\n')
    lock.write_text(json.dumps(lock_data(manifest_path),indent=2))
    print(json.dumps(summary,indent=2))


if __name__=="__main__": main()

