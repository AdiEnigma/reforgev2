"""Phase 4D branch of the existing single-writer preparation CLI."""
import argparse
from collections import Counter
import json
import os
import re
from urllib.error import HTTPError

from ml.preprocessing.acquisition.phase4d import Budget, PROJECTS, download
from ml.preprocessing.phase4d import synthetic, records, partition, SPLITS
from ml.preprocessing.pipeline import atomic, jsonbytes
from ml.preprocessing.utils.storage import footprint
from ml.scope import TRAIN_CLASSES


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase4d", action="store_true", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--download", action="store_true")
    mode.add_argument("--offline", action="store_true")
    mode.add_argument("--validate-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--freeze-real", action="store_true")
    parser.add_argument("--storage-limit", type=int, default=8_000_000_000)
    return parser.parse_args()


def acquire(folder, name, args, budget, info):
    paths = [p for p in folder.glob(name+"-v*.zip") if re.fullmatch(name+r"-v[1-9]\d*\.zip",p.name)]
    if len(paths)>1:
        raise ValueError(f"Keep one active export for {name}")
    if paths:
        return paths[0]
    if args.download:
        try:
            return download(folder, name, budget, args.resume)
        except HTTPError as e:
            info["status"] = f"HTTP {e.code}"
        except Exception as e:
            # Exception text may contain API keys or signed links.
            info["status"] = type(e).__name__
        if not os.getenv("ROBOFLOW_API_KEY"):
            info["status"] += " (ROBOFLOW_API_KEY unset)"
    else:
        info["status"] = "no local archive"


def publish(path, rows, budget, validate, frozen=True):
    data = b"".join(jsonbytes(row)+b"\n" for row in rows)
    if path.exists() and path.read_bytes()==data:
        return
    if validate or (path.exists() and frozen):
        raise ValueError(f"Missing or changed frozen manifest: {path.name}")
    budget.reserve(len(data))
    atomic(path, data)


def run_phase4d(root,args):
    folder = root/"incoming"
    out = root/"phase4d"
    report = root.parents[1]/"reports"/"phase4d"/"dataset_audit.json"
    budget = Budget(root,args.storage_limit)
    if not args.validate_only:
        folder.mkdir(exist_ok=True)
        out.mkdir(exist_ok=True)
    review = folder/"reviews.json"
    reviews = json.loads(review.read_bytes()) if review.exists() else {}
    sources, images = {}, []
    for name,project in PROJECTS.items():
        info = sources[name] = dict(url="https://universe.roboflow.com/"+project,
            catalog_versions=1,
            author=project.split("/")[0], license="CC BY 4.0", version=None,
            attribution="Credit author, link project and https://creativecommons.org/licenses/by/4.0/ and indicate filtering, grouping, crops and relabeling.")
        path = acquire(folder,name,args,budget,info)
        if path:
            info.update(status="available",version=int(path.stem.split("-v")[-1]))
            images.extend(records(root,path,info,reviews))
    duplicates = Counter(exact=0,near=0,duplicate_objects=0,duplicate_annotations=0)
    real = list(partition(images,root,duplicates))
    # Reserve unknown places for reviewed objects first. Keep excess
    # provisional examples in review, outside the active manifests.
    unknown = {r["pixel_hash"] for r in real if r["verified"] and r["category"]=="unknown"}
    for r in sorted(real,key=lambda r:r["pixel_hash"]):
        if r["category"]=="unknown" and r["split"]=="train" and len(unknown)<500:
            unknown.add(r["pixel_hash"])
    synth = list(synthetic(root))
    counts = Counter()
    for info in sources.values():
        counts.update(info.get("counts",{}))
    ambiguous = [r for r in real if r["category"] is None]
    accepted = [r for r in real if r["category"] is not None and (r["verified"] or
                (r["split"]=="train" and (r["category"]!="unknown" or r["pixel_hash"] in unknown)))]
    trusted = [r for r in accepted if r["verified"]]
    freeze = args.freeze_real or any((out/f"real-{s}.jsonl").exists() for s in SPLITS[1:])
    if freeze and (not trusted or not all(s["version"] for s in sources.values())):
        raise ValueError("Both archives and verified examples required to freeze real evaluation")
    if freeze and not all(any(r["split"]==s for r in trusted) for s in SPLITS[1:]):
        raise ValueError("Review both real evaluation splits before freezing")
    splits = {}
    for split in SPLITS:
        subset = [r for r in synth if r["split"]==split]
        publish(out/f"synthetic-{split}.jsonl", subset,budget,args.validate_only)
        real_split = [r for r in accepted if r["split"]==split and (split=="train" or r["verified"])]
        if split=="train" or freeze:
            publish(out/f"real-{split}.jsonl",real_split,budget,args.validate_only,split!="train")
        splits[split] = dict(synthetic=Counter(r["category"] for r in subset),
            views=sum(r["views"] for r in subset), real_objects=Counter(r["category"] for r in real_split),
            real_groups=len({r["group"] for r in real if r["split"]==split}))
    publish(out/"review.jsonl",[r for r in real if not r["verified"]],budget,args.validate_only,False)
    photos = {k:len({r["pixel_hash"] for r in accepted if r["category"]==k}) for k in TRAIN_CLASSES}
    audit = dict(sources=sources, synthetic_components=len(synth), synthetic_views=sum(r["views"] for r in synth),
        original_counts=Counter(r["original_category"] for r in synth),
        retained_counts=Counter(r["category"] for r in synth), splits=splits,
        real=dict(photos=photos,accepted=len(accepted),verified=len(trusted),ambiguous=len(ambiguous),
            unique_images=len({r["pixel_hash"] for r in accepted}),
            verified_images={k:len({r["pixel_hash"] for r in trusted if r["category"]==k}) for k in TRAIN_CLASSES},
            verified_objects=Counter(r["category"] for r in trusted),
            provisional_train=len(accepted)-len(trusted),
            pending_review=len(real)-len(trusted),rejected=duplicates["filtered_objects"]+sum(counts[k] for k in
            ("invalid_annotations","unsupported","review_rejected","corrupt_objects")),
            duplicates=duplicates, frozen=freeze), storage=footprint(root),
        peak_allocation_bound=budget.peak,limit=budget.limit)
    if args.baseline:
        from ml.inference.phase4d import baseline
        audit["baseline"] = baseline(root,synth+(trusted if freeze else []))
    if audit["storage"]["allocation_upper_bytes"]>budget.limit:
        raise ValueError("Storage exceeded")
    if not args.validate_only:
        atomic(report,json.dumps(audit,indent=2,allow_nan=False).encode())
    print(json.dumps(audit,indent=2))
