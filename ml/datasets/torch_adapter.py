"""PyTorch views of the frozen component-level splits."""
from functools import lru_cache
import math
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from ml.datasets.loader import ComponentDataset,SEMANTICS
from ml.inference.preprocessing import preprocess_image
from ml.models.parameter_registry import CATEGORY_RATIOS,CATEGORY_COUNTS,COUNT_RANGES,DEPENDENCY,DISCRETE_NAMES,FEATURES,RATIO_NAMES,SUBTYPES

class TorchComponentDataset(Dataset):
    def __init__(self,split="train",resolution=256,augment=False,seed=42,crop_resolution=None,phase2b=False,phase4a=False):
        self.base=self.components=ComponentDataset(split,phase2b=phase2b,phase4a=phase4a)
        self.resolution=resolution
        self.crop_resolution=crop_resolution
        self.augment=augment
        self.seed=seed
        cv2.setNumThreads(0)

    def __len__(self): return len(self.base)*8

    @lru_cache(maxsize=24)
    def record(self,i): return self.base.record(i)

    def __getitem__(self,index):
        epoch = None
        if isinstance(index, tuple):
            epoch, index = index
        ci,vi=divmod(int(index),8)
        r=self.record(ci)
        c,im=r["component"],r["images"][vi]
        sample=self.base._sample(c,im)
        t=sample["targets"]
        rgb=sample["inputs"]["rgb"]
        evidence=dict(sample["inputs"]["calibration"])
        obj=t["object_mask"]; sem=t["semantic_mask"]
        h,w=obj.shape
        flip=False
        if self.augment:
            # Epoch-keyed augmentation is independent of worker assignment or restarts.
            rng_seed = ([self.seed, epoch, index] if epoch is not None
                        else int(torch.randint(0, 2**30, ()).item()) + self.seed)
            rng = np.random.default_rng(rng_seed)
            scene=rgb.astype(np.float32)/255
            scene=(scene**rng.uniform(.85,1.18)-.5)*rng.uniform(.87,1.13)+.5
            scene=scene*rng.uniform(.90,1.10,3)+rng.uniform(-.055,.055)
            if rng.random()<.25:
                scene*=np.linspace(rng.uniform(.75,1),1,w)[None,:,None]
            if rng.random()<.15 and evidence["scenario"]!="a4":
                bg=~obj
                scene[bg]=scene[bg]*.45+.55*rng.uniform(.12,.72,3)
            rgb=np.uint8(np.clip(scene*255+rng.normal(0,1.3,(h,w,1)),0,255))
            if rng.random()<.15:rgb=cv2.GaussianBlur(rgb,(3,3),.55)
            if rng.random()<.15:rgb=cv2.imdecode(cv2.imencode(".jpg",rgb,[cv2.IMWRITE_JPEG_QUALITY,85])[1],cv2.IMREAD_COLOR)
            flip=rng.random()<.5
            if flip:
                rgb=rgb[:,::-1];obj=obj[:,::-1];sem=sem[:,::-1]
                for k in ("corners_px","endpoints_px"):
                    if k in evidence:evidence[k]=[[w-1-x,y] for x,y in evidence[k]]
        out=preprocess_image(rgb,evidence,self.resolution,self.crop_resolution)
        cat=c["category"]; S=len(SEMANTICS)
        presence=np.zeros(S,np.float32);visibility=presence.copy();pm=presence.copy();vm=pm.copy()
        kp=np.zeros((S,2),np.float32);km=pm.copy()
        feats=sorted(t["features"],key=lambda f:f["feature_id"])
        for name in FEATURES.get(cat, ()):
            if c.get("availability") and not any(f["feature_id"].split("/")[0]==name for f in feats): continue
            j=SEMANTICS.index(name)
            obs=[f for f in feats if f["feature_id"].split("/")[0]==name]
            presence[j]=bool(obs);pm[j]=1
            visibility[j]=any(f["visible_pixels"]>=2 for f in obs)
            vm[j]=1
            if obs and not visibility[j]:pm[j]=0
            for f in obs:
                if f["keypoint_visible"]:
                    x,y=f["keypoint_px"]
                    kp[j]=[(w-1-x if flip else x)/(w-1),y/(h-1)];km[j]=1;break
        visible={SEMANTICS[j] for j in np.nonzero(visibility)[0]}
        values=dict(t["normalized_ratios"]);counts=dict(t["discrete"])
        centers=values.get("hole_centers",[])
        for i,(x,y) in enumerate(sorted(centers,key=lambda p:(math.atan2(p[1],p[0]),math.hypot(*p)))):
            values[f"hole_centers[{i}].x"]=x;values[f"hole_centers[{i}].y"]=y
        if centers and (not c.get("availability") or cat=="spur_gear"):
            values["web_pitch_circle_diameter"]=2*np.mean([math.hypot(x,y) for x,y in centers])
            counts.setdefault("hole_count",len(centers))
        for key in ("stage_lengths","stage_diameters"):
            for i,val in enumerate(values.get(key,[])):values[f"{key}[{i}]"]=val
        availability=c.get("availability", {})
        physical_ok=(c.get("units")=="mm" and availability.get("physical_dimensions", True)
                     and im["calibration"].get("valid", True))
        chord=(evidence["value"] if physical_ok and evidence["scenario"]=="manual"
               and evidence["feature_id"]=="surface_chord" and evidence["units"]=="mm" else 0.)
        bounds=c["verified_parameters"].get("bounding_dimensions")
        if chord and bounds and max(bounds)>0:
            values["reference_chord_ratio"]=chord/max(bounds)
        def observable(name):
            if name in ("thickness","face_width","width") and vi%8 in (0,1) and (name!="width" or cat=="bearing"):return False
            if cat=="stepped_shaft" and vi%8 in (0,1) and (name=="total_length" or name.startswith("stage_lengths")):return False
            if name.startswith("stage_") and "[" in name:
                if "stage/"+name.split("[")[1][:-1] not in im["visible_feature_ids"]:return False
            return not DEPENDENCY.get(name) or DEPENDENCY[name] in visible
        ratios=np.zeros(len(RATIO_NAMES),np.float32);rm=np.zeros_like(ratios)
        dc=np.zeros(len(DISCRETE_NAMES),np.int64);dm=np.zeros(len(dc),np.float32)
        for name in CATEGORY_RATIOS.get(cat, ()):
            if availability.get("normalized_dimensions", True) and name in values and observable(name):
                j=RATIO_NAMES.index(name);ratios[j]=values[name];rm[j]=1
        for name in CATEGORY_COUNTS.get(cat, ()):
            if availability.get("feature_counts", True) and name in counts and observable(name):
                lo,hi=COUNT_RANGES[name];v=counts[name]
                if lo<=v<=hi:
                    j=DISCRETE_NAMES.index(name);dc[j]=v;dm[j]=1
        def resize(a):
            interpolation = cv2.INTER_NEAREST_EXACT if self.crop_resolution else cv2.INTER_NEAREST
            return cv2.resize(a,(self.resolution,self.resolution),interpolation=interpolation)
        out.update({k:torch.as_tensor(v) for k,v in dict(category=t["class_index"],subtype=SUBTYPES[cat].index(c["subtype"]) if c["subtype"] else -1,
                   chord_mm=chord,target_extent_mm=max(bounds) if physical_ok and bounds else 0.,
                   object_mask=resize(obj.astype(np.float32)),semantic=resize(sem).astype(np.int64),ratios=ratios,ratio_mask=rm,
                   counts=dc,count_mask=dm,presence=presence,visibility=visibility,presence_mask=pm,visibility_mask=vm,
                   keypoints=kp,keypoint_mask=km,bbox=out["bbox"],component_index=ci,view_index=vi).items()})
        return out

