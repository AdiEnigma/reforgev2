"""Framework-independent component-grouped dataset. All arrays are HWC or HW."""
import json
from pathlib import Path
import numpy as np
from PIL import Image

SEMANTICS=("background","teeth","gear_face","bore","hub","keyway","hole","flange_face","rim",
           "raised_face","stage","groove","base","upright","gusset","slot","inner_ring","outer_ring",
           "ball","shield","plate_surface","body","damage")
CLASSES=("spur_gear","flange","stepped_shaft","bracket","bearing","plate_with_holes","unknown")

def evidence_for_model(e):
    if e["scenario"]=="uncalibrated": return dict(scenario="uncalibrated")
    if e["scenario"]=="a4":
        return {k:e[k] for k in ("scenario","corners_px","dimensions_mm")}
    return {k:e[k] for k in ("scenario","feature_id","endpoints_px","value","units")}

class ComponentDataset:
    def __init__(self,split="train",root=None):
        if split not in ("train","validation","test","all"): raise ValueError("Invalid split")
        self.root=Path(root) if root else Path(__file__).resolve().parent
        manifest=self.root/("manifests" if split=="all" else "splits")/(split+".jsonl")
        self.index=[json.loads(s) for s in manifest.read_bytes().splitlines()]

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
        def pixels(key):
            with Image.open(self.root/im[key]) as img: return np.array(img)
        evidence=im["calibration"]
        inputs=dict(rgb=pixels("rgb"),calibration=evidence_for_model(evidence))
        # Inputs and targets have independent dictionaries. No camera, ID,
        # recipe or ground-truth physical dimensions enter the input tensor.
        instances=pixels("feature_mask")
        lut=np.zeros(256,np.uint8)
        for f in c["features"]: lut[f["index"]]=SEMANTICS.index(f["id"].split("/")[0])
        valid=dict(c["label_valid"])
        visible=set(im["visible_feature_ids"])
        if c["category"]=="bearing" and (c["subtype"]=="shielded" or not any(f.startswith("ball/") for f in visible)):
            for key in ("rolling_element_count","rolling_element_diameter","pitch_diameter"): valid[key]=False
        ratios={k:v for k,v in c["normalized_ratios"].items() if valid.get(k,False)}
        discrete={k:v for k,v in c["verified_parameters"].items() if k.endswith("count") and valid.get(k)}
        metric={k:v for k,v in c["verified_parameters"].items() if valid.get(k,False)} if evidence["scenario"]!="uncalibrated" else {}
        targets=dict(category=c["category"],class_index=CLASSES.index(c["category"]),subtype=c["subtype"],
                     unknown=c["category"]=="unknown",object_mask=pixels("object_mask")>0,feature_instance=instances,
                     semantic_mask=lut[instances],features=im["features"],regression_valid=valid,
                     normalized_ratios=ratios,discrete=discrete,calibrated_parameters=metric)
        return dict(inputs=inputs,targets=targets)

