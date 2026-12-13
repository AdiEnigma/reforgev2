"""Framework-independent component-grouped dataset. All arrays are HWC or HW."""
import json
from pathlib import Path
import numpy as np
from PIL import Image

SEMANTICS=("background","teeth","gear_face","bore","hub","keyway","hole","flange_face","rim",
           "raised_face","stage","groove","base","upright","gusset","slot","inner_ring","outer_ring",
           "ball","shield","plate_surface","body","damage")
CLASSES=("spur_gear","flange","stepped_shaft","bracket","bearing","plate_with_holes","unknown")
PHASE2B_TRAIN = Path("splits/phase2b-train.jsonl")
PHASE2B_BASE = Path("processed/annotations/phase2b/base.sha256")

def evidence_for_model(e):
    if e["scenario"]=="uncalibrated": return dict(scenario="uncalibrated")
    if e["scenario"]=="a4":
        return {k:e[k] for k in ("scenario","corners_px","dimensions_mm")}
    return {k:e[k] for k in ("scenario","feature_id","endpoints_px","value","units")}

PHASE4A_TRAIN = Path("splits/phase4a-train.jsonl")

class ComponentDataset:
    def __init__(self,split="train",root=None,phase2b=False,phase4a=False):
        if split not in ("train","validation","test","all"): raise ValueError("Invalid split")
        self.root=Path(root) if root else Path(__file__).resolve().parent
        manifest=self.root/("manifests" if split=="all" else "splits")/(split+".jsonl")
        self.index=[json.loads(s) for s in manifest.read_bytes().splitlines()]
        if (phase2b or phase4a) and split == "train":
            extra = [json.loads(line) for line in (self.root / PHASE2B_TRAIN).read_bytes().splitlines()]
            ids = {row["component_id"] for row in self.index}
            if not extra or any(row["split"] != "train" or not row["annotation"].startswith("processed/annotations/phase2b/")
                                for row in extra) or len(ids | {row["component_id"] for row in extra}) != len(ids) + len(extra):
                raise ValueError("Invalid Phase 2B training manifest")
            self.index.extend(extra)
        if phase4a and split == "train":
            ids = {row["component_id"] for row in self.index}
            for line in (self.root / PHASE4A_TRAIN).read_bytes().splitlines():
                row = json.loads(line)
                cid = row["component_id"]
                if cid in ids or row["split"] != "train" or row["annotation"] != f"processed/annotations/phase4a/{cid}.json":
                    raise ValueError("Invalid Phase 4A training manifest")
                ids.add(cid)
                self.index.append(row)

    def __len__(self): return len(self.index)

    def record(self,index):
        return json.loads((self.root/self.index[index]["annotation"]).read_bytes())

    def view(self,index,view_index=0):
        r=self.record(index)
        return self._sample(r["component"],r["images"][view_index])

    def __getitem__(self,index):
        r=self.record(index)
        return [self._sample(r["component"],im) for im in r["images"]]

    def _sample(self,c,im):
        return self.load_sample(self.root,c,im)

    @staticmethod
    def load_sample(root,c,im):
        def pixels(key):
            with Image.open(root/im[key]) as img: return np.array(img)
        evidence=im["calibration"]
        inputs=dict(rgb=pixels("rgb"),calibration=evidence_for_model(evidence))
        # Inputs and targets have independent dictionaries. No camera, ID,
        # recipe or ground-truth physical dimensions enter the input tensor.
        instances=pixels("feature_mask")
        lut=np.zeros(256,np.uint8)
        for f in c["features"]: lut[f["index"]]=SEMANTICS.index(f["id"].split("/")[0])
        if "availability" in c:
            # Index zero remains background. Unassigned object faces are ignored.
            for feature in c["features"]:
                if feature["id"] == "body" and c.get("unassigned_body"):
                    lut[feature["index"]] = 255
        valid=dict(c["label_valid"])
        visible=set(im["visible_feature_ids"])
        if c["category"]=="bearing" and (c["subtype"]=="shielded" or not any(f.startswith("ball/") for f in visible)):
            for key in ("rolling_element_count","rolling_element_diameter","pitch_diameter"): valid[key]=False
        ratios={k:v for k,v in c["normalized_ratios"].items() if valid.get(k,False)}
        discrete={k:v for k,v in c["verified_parameters"].items() if k.endswith("count") and valid.get(k)}
        metric={k:v for k,v in c["verified_parameters"].items() if valid.get(k,False)} if evidence["scenario"]!="uncalibrated" else {}
        targets=dict(category=c["category"],class_index=CLASSES.index(c["category"]) if c["category"] else -1,subtype=c["subtype"],
                     unknown=c["category"]=="unknown",object_mask=pixels("object_mask")>0,feature_instance=instances,
                     semantic_mask=lut[instances] if c.get("availability", {}).get("semantic_segmentation", True) else np.full_like(instances,255),features=im["features"],regression_valid=valid,
                     normalized_ratios=ratios,discrete=discrete,calibrated_parameters=metric)
        return dict(inputs=inputs,targets=targets)

