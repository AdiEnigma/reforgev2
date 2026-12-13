"""Reference original files only. Group before partitioning or filtering."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256, file_digest
import io
import json
import math
from pathlib import PurePosixPath
import re
import zipfile

import numpy as np
from PIL import Image

from ml.datasets.loader import ComponentDataset
from ml.datasets.phase4d import supervision
from ml.scope import active_category, TRAIN_CLASSES

SPLITS = ("train", "validation", "test")


def synthetic(root):
    seen = set()
    for split in SPLITS:
        dataset = ComponentDataset(split, root, phase2b=True)
        def verify(row):
            data = (root / row["annotation"]).read_bytes()
            record = json.loads(data)
            c, images = record["component"], record["images"]
            cid = c["component_id"]
            if c["source"] == "abc":
                return None
            if (cid != row["component_id"] or c["source"] != "synthetic"
                    or row["split"] != split or c["category"] != row["category"] or not images):
                raise ValueError(f"Inconsistent synthetic record {cid}")
            for image in images:
                p = root / image["rgb"]
                if image["component_id"] != cid or sha256(p.read_bytes()).hexdigest() != record["artifact_sha256"][image["rgb"]]:
                    raise ValueError(f"Invalid view {p}")
            cat = active_category(c["category"])
            return dict(row, domain="synthetic", verified=True, original_category=c["category"],
                        category=cat, views=len(images), annotation_sha256=sha256(data).hexdigest(),
                        availability=supervision(True, cat))

        # Only reads run concurrently. Emit results in original manifest order.
        with ThreadPoolExecutor(max_workers=4) as pool:
            for row in pool.map(verify,dataset.index):
                if row is None:
                    continue
                if row["component_id"] in seen:
                    raise ValueError("Component occurs in multiple splits")
                seen.add(row["component_id"])
                yield row


def label(name):
    name = re.sub(r"[-_ ]+", " ", name.strip().lower())
    if name in ("spur gear", "bearing", "ball bearing", "flange"):
        return {"spur gear":"spur_gear", "ball bearing":"bearing"}.get(name, name)
    if name in ("nut", "bolt", "washer", "spring", "retaining ring", "plate", "circular plate"):
        return "unknown"
    if any(word in name for word in ("helical", "worm", "bevel")):
        return "reject"
    return None


def valid_box(box, width, height):
    if not isinstance(box, list) or len(box)!=4 or not all(
            type(v) in (float, int) and math.isfinite(v) for v in box):
        return False
    x,y,w,h = box
    return x>=0 and y>=0 and w>0 and h>0 and x+w<=width and y+h<=height


def group_key(name):
    stem = PurePosixPath(name).stem.lower().split(".rf.")[0]
    return re.sub(r"([_.-](jpg|jpeg|png|aug|flip|rot|copy|view)[_.-]*\d*)+$", "", stem)


def records(root, path, stats, reviews):
    with path.open("rb") as f:
        digest = file_digest(f, "sha256").hexdigest()
    stats["sha256"] = digest
    counts = stats["counts"] = Counter()
    classes = stats["source_labels"] = Counter()
    with zipfile.ZipFile(path) as z:
        files = z.namelist()
        manifests = sorted(n for n in files if n.endswith("_annotations.coco.json"))
        if not manifests or len(set(files)) != len(files):
            raise ValueError("Expected unique ZIP entries and COCO JSON")
        for manifest in manifests:
            doc = json.loads(z.read(manifest))
            categories = {c["id"]:c["name"] for c in doc["categories"]}
            images = {im["id"]:im for im in doc["images"]}
            if len(categories)!=len(doc["categories"]) or len(images)!=len(doc["images"]):
                raise ValueError("Conflicting COCO identifiers")
            objects = defaultdict(list)
            ids = Counter(a.get("id") for a in doc["annotations"])
            for a in doc["annotations"]:
                im = images.get(a.get("image_id"))
                name = categories.get(a.get("category_id"))
                if (not im or not isinstance(name,str) or type(a.get("id"))!=int or ids[a["id"]]!=1
                        or any(type(im.get(k))!=int or im[k]<=0 for k in ("width","height"))
                        or not isinstance(im.get("file_name"),str)
                        or a.get("iscrowd") or not valid_box(a.get("bbox"), im["width"], im["height"])):
                    counts["invalid_annotations"] += 1
                    continue
                classes[name] += 1
                key = f"{digest}/{manifest}/{a['id']}"
                cat = label(name)
                if cat == "reject":
                    counts["unsupported"] += 1
                    continue
                decision = reviews.get(key)
                if decision is not None and decision not in (*TRAIN_CLASSES, "reject"):
                    raise ValueError("Invalid review decision")
                objects[im["id"]].append(dict(id=key, source_label=name, bbox=a["bbox"],
                    category=decision or cat, verified=decision is not None,
                    physical_id=a.get("component_id")))
            for iid, im in sorted(images.items()):
                if not objects[iid]:
                    counts["empty_images"] += 1
                    continue
                member = str(PurePosixPath(manifest).parent / im["file_name"])
                try:
                    with Image.open(io.BytesIO(z.read(member))) as img:
                        if img.size != (im["width"], im["height"]):
                            raise ValueError("Size mismatch")
                        rgb = img.convert("RGB")
                        pixel_hash = sha256(rgb.tobytes()).hexdigest()
                        thumb = np.array(rgb.convert("L").resize((16,16)), dtype=np.int16)
                        preview = np.asarray(rgb.resize((96,96)))
                except (OSError, KeyError, ValueError, zipfile.BadZipFile, Image.DecompressionBombError):
                    counts["corrupt_images"] += 1
                    counts["corrupt_objects"] += len(objects[iid])
                    continue
                keys = ["file/"+group_key(member)]
                if re.fullmatch(r"[abt]\d+",group_key(member)):
                    keys.append("series/workshop")
                elif group_key(member).isdigit():
                    keys.append("series/tray")
                if im.get("original_file_name"):
                    keys.append("file/"+group_key(im["original_file_name"]))
                for prop in ("component_id", "source_image_id", "original_id", "group_id"):
                    if im.get(prop) is not None:
                        keys.append(prop+"/"+str(im[prop]))
                keys.extend("component_id/"+str(o["physical_id"]) for o in objects[iid] if o["physical_id"] is not None)
                yield dict(domain="real", archive=path.relative_to(root).as_posix(), member=member,
                           image_id=iid, width=rgb.width, height=rgb.height, pixel_hash=pixel_hash,
                           objects=objects[iid], keys=keys, thumb=thumb, preview=preview)


def partition(images, root, stats):
    parents = {}
    def find(k):
        while parents.setdefault(k,k)!=k:
            parents[k] = parents[parents[k]]
            k = parents[k]
        return k

    def join(a,b):
        x,y = sorted((find(a), find(b)))
        parents[y] = x

    exact, buckets, keep = {}, defaultdict(list), []
    originals = defaultdict(list)
    for im in images:
        key = im["keys"][0]
        for other in im.pop("keys"):
            join(key,other)
        im["key"] = key
        thumb = im.pop("thumb")
        preview = im.pop("preview")
        signature = np.packbits(thumb[:,1:] > thumb[:,:-1]).tobytes()
        fingerprint = (im["width"], im["height"], im["pixel_hash"])
        match = exact.get(fingerprint)
        kind = "exact"
        # Both v1 exports contain the same files re-encoded at different
        # resolutions. Require both the original filename and RGB agreement.
        stem = PurePosixPath(im["member"]).stem.lower().split(".rf.")[0]
        if match is None:
            for ref, reference in originals[stem]:
                delta = np.abs(preview.astype(np.int16)-reference)
                if delta.mean()<=2.5 and delta.max()<=40:
                    match, kind = ref, "near"
                    break
        if match is None:
            for ref, small in buckets[signature]:
                if (ref["width"],ref["height"]) != fingerprint[:2] or np.abs(thumb-small).mean()>1.5:
                    continue
                # Confirm candidate on full-resolution RGB, including local outliers.
                def pixels(row):
                    with zipfile.ZipFile(root/row["archive"]) as z:
                        with Image.open(io.BytesIO(z.read(row["member"]))) as img:
                            return np.asarray(img.convert("RGB"), dtype=np.int16)
                delta = np.abs(pixels(im)-pixels(ref))
                if delta.mean()<=1.5 and delta.max()<=15:
                    match, kind = ref, "near"
                    break
        if match is None:
            exact[fingerprint] = im
            originals[stem].append((im,preview))
            buckets[signature].append((im,thumb))
            keep.append(im)
        else:
            join(key,match["key"])
            stats[kind] += 1
            stats["duplicate_objects"] += len(im["objects"])
            if im["archive"]!=match["archive"]:
                stats["cross_archive"] += 1
            match.setdefault("also_in",[]).append([im["archive"],im["member"]])
            def labels(row):
                return sorted(o["source_label"].lower() for o in row["objects"])
            if labels(im)!=labels(match):
                match["conflict"] = True
    groups = sorted({find(im["key"]) for im in keep}, key=lambda k:sha256(k.encode()).digest())
    n = len(groups)
    splits = {k:("train" if i<round(.8*n) else "validation" if i<round(.9*n) else "test")
              for i,k in enumerate(groups)}
    # Apply visually confirmed matches across renamed originals without
    # reshuffling unrelated groups or depending on classification results.
    links = root/"incoming/duplicates.json"
    if links.exists():
        by_hash = {im["pixel_hash"]: im for im in keep}
        aliases = {}
        def canonical(h):
            while h in aliases:
                h = aliases[h]
            return h
        for a,b,duplicate in json.loads(links.read_bytes()):
            if a not in by_hash or b not in by_hash:
                raise ValueError("Duplicate decisions do not match these archives")
            join(by_hash[a]["key"],by_hash[b]["key"])
            x,y = sorted((canonical(a),canonical(b)))
            if duplicate and x!=y:
                aliases[y]=x
        for h in aliases:
            ref = by_hash[canonical(h)]
            im = by_hash[h]
            ref.setdefault("also_in",[]).extend([[im["archive"],im["member"]],*im.get("also_in",[])])
            stats["near"] += 1
            stats["reviewed_near"] += 1
            stats["duplicate_objects"] += len(im["objects"])
        keep = [im for im in keep if im["pixel_hash"] not in aliases]
    for im in keep:
        group = find(im.pop("key"))
        objects = im.pop("objects")
        seen = set()
        for obj in objects:
            box = tuple(obj["bbox"])
            if box in seen:
                stats["duplicate_annotations"] += 1
                continue
            seen.add(box)
            row = dict(im, **obj, group=group, split=splits[group])
            if obj["category"]=="reject" or (obj["source_label"]=="gear" and label(im["member"])=="reject"):
                stats["filtered_objects"] += 1
                continue
            if (im.get("conflict") and not obj["verified"]) or any(o["bbox"]==obj["bbox"] and o["category"]!=obj["category"] for o in objects):
                row.update(category=None, verified=False, conflict=True)
            row["availability"] = supervision(False, row["category"])
            yield row
