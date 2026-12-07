"""Offline image-only decoding and robust category-routed view fusion."""
import hashlib
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image
from ml.datasets.loader import CLASSES,SEMANTICS
from ml.models.parameter_registry import CATEGORY_COUNTS,CATEGORY_RATIOS,COUNT_RANGES,DISCRETE_NAMES,FEATURES,RATIO_NAMES,SUBTYPES,DEPENDENCY
from ml.inference.calibration import normalize_evidence,scale_evidence
from ml.inference.recipe_adapter import recipe_from_parameters,InsufficientEvidence

def median(values,weights):
    order=np.argsort(values)
    w=np.asarray(weights)[order]
    return float(np.asarray(values)[order][np.searchsorted(w.cumsum(),w.sum()/2)])

class Predictor:
    @classmethod
    def from_checkpoint(cls,path,device="cpu"):
        from ml.training.checkpoint import load_model
        model,ck=load_model(path,device)
        inst=cls()
        inst.model=model.eval()
        inst.device=device
        inst.resolution=ck["config"].get("resolution",256)
        inst.threshold=float(ck.get("threshold",1.))
        with open(path,"rb") as f: inst.identifier=hashlib.file_digest(f,"sha256").hexdigest()
        return inst

    @torch.inference_mode()
    def predict_views(self,images,calibration=None,full_frame_only=False):
        from ml.inference.preprocessing import preprocess_image
        if not images: raise ValueError("At least one image is required")
        evidence=calibration or [{} for _ in images]
        if len(evidence)!=len(images): raise ValueError("One calibration entry required per image")
        views=[]
        for image,e in zip(images,evidence):
            if isinstance(image,(str,Path)):
                with Image.open(image) as im: image=np.array(im.convert("RGB"))
            h,w=image.shape[:2]
            e=normalize_evidence(e,(h,w))
            t=preprocess_image(image,e,self.resolution)
            if full_frame_only: t["crop"]=t["full"]
            out=self.model(*(t[k][None].to(self.device) for k in ("full","crop","evidence")))
            def arr(k,op): return op(out[k][0].float()).cpu().numpy()
            v={k:arr(k,lambda x:x.softmax(-1)) for k in ("category","subtype","counts")}
            v.update({k:arr(k,torch.sigmoid) for k in ("presence","visibility")})
            v["ratios"]=arr("ratios",lambda x:x)
            v["object_mask"]=cv2.resize(arr("object",torch.sigmoid)[0],(w,h))>.5
            v["semantic_mask"]=cv2.resize(arr("semantic",lambda x:x.argmax(0)).astype("uint8"),(w,h),interpolation=cv2.INTER_NEAREST)
            v["keypoints"]=arr("keypoints",lambda x:x)*[w-1,h-1]
            v["evidence"]=e
            views.append(v)
        return views

    def fuse(self,views):
        probs=np.mean([v["category"] for v in views],axis=0)
        idx=int(probs.argmax())
        rejected=idx==6 or 1-max(probs[:-1])>=self.threshold
        if rejected: idx=6
        cat=CLASSES[idx]
        selected=[v for v in views if v["category"].argmax()==idx]
        warnings=[]
        if len(selected)!=len(views): warnings.append("View categories disagree with the fused decision.")
        if not selected: selected=[max(views,key=lambda v:v["category"][idx])]
        weights=np.maximum([v["category"][idx] for v in selected],1e-6)
        subtype=SUBTYPES[cat][np.argmax(np.average([v["subtype"][idx,:len(SUBTYPES[cat])] for v in selected],axis=0,weights=weights))]
        def feature(k):
            return {name:float(np.average([v[k][SEMANTICS.index(name)] for v in selected],weights=weights)) for name in FEATURES[cat]}
        presence,visibility=feature("presence"),feature("visibility")
        def active(k):
            dep=DEPENDENCY.get(k)
            return not(dep and (presence.get(dep,0)<.5 or max(v["visibility"][SEMANTICS.index(dep)] for v in selected)<.5 or (subtype=="shielded" and dep=="ball")))
        ratios={}
        counts={}
        confidence={}
        scales=[]
        for v in selected:
            r={k:float(v["ratios"][idx,RATIO_NAMES.index(k)]) for k in CATEGORY_RATIOS[cat] if active(k)}
            scales.append(scale_evidence(v["evidence"],r))
        for k in CATEGORY_RATIOS[cat]:
            if not active(k) or k=="reference_chord_ratio": continue
            vals=[v["ratios"][idx,RATIO_NAMES.index(k)] for v in selected]
            value=median(vals,weights)
            if k.startswith("hole_centers") or value>0:
                ratios[k]=value
                dep=DEPENDENCY.get(k)
                confidence[k]=float(probs[idx])*visibility.get(dep,1.)/(1+float(np.median(abs(np.asarray(vals)-value))))
        for k in CATEGORY_COUNTS[cat]:
            if active(k):
                dist=np.average([v["counts"][idx,DISCRETE_NAMES.index(k)] for v in selected],weights=weights,axis=0)
                counts[k]=int(dist.argmax())
                confidence[k]=float(probs[idx]*dist.max())
        for k in list(ratios):
            if "[" in k:
                slot=int(k.split("[")[1].split("]")[0])
                if slot>=counts.get("hole_count" if k.startswith("hole_centers") else "stage_count",0):
                    del ratios[k]
        sizes=[s["scale_mm"] for s in scales if s["scale_mm"] is not None]
        scale=float(np.median(sizes)) if sizes else None
        if sizes and max(sizes)>1.5*min(sizes):
            warnings.append("Scale references disagree; metric prediction withheld.")
            scale=None
        physical={k:v*scale for k,v in ratios.items()} if scale else {}
        recipe=None
        if not rejected:
            angle={"pressure_angle":20.} if cat=="spur_gear" else {}
            if angle: warnings.append("Pressure angle assumed 20 degrees for the standard unshifted gear recipe.")
            try: recipe,assumptions=recipe_from_parameters(cat,subtype,physical or {k:v*100 for k,v in ratios.items()},counts,angle)
            except (InsufficientEvidence,ValueError,TypeError) as exc: warnings.append(str(exc))
            else:
                warnings.extend(assumptions)
                if not scale: warnings.append("Recipe uses an assumed 100 mm bounding dimension for proportional visualization.")
        estimates=[dict(version="1",parameter=k,value=v,units=unit,origin=origin,confidence=confidence[k],uncertainty=None,provenance=src)
                   for group,unit,origin,src in [(ratios,"1","model_predicted","normalized head"),(counts,"1","model_predicted","count head"),(physical,"mm","geometrically_derived","reference scale times model ratio")] for k,v in group.items()]
        if cat=="spur_gear":
            estimates.append(dict(version="1",parameter="pressure_angle",value=20.,units="deg",origin="assumed",confidence=0.,uncertainty=None,provenance="Phase 1 standard gear construction assumption"))
        return dict(version="1",component_id="input",model_version="2.0",checkpoint_id=self.identifier,input_image_count=len(views),
                    predicted_category=cat,category_probabilities=dict(zip(CLASSES,map(float,probs))),predicted_subtype=subtype,unknown_rejected=rejected,
                    scale_status="calibrated" if scale else "relative",calibration_mode=sorted({v["evidence"]["scenario"] for v in views}),
                    scale_mm=scale,scale_observations=scales,ratio_parameters=ratios,discrete_parameters=counts,physical_parameters=physical,
                    feature_presence=presence,feature_visibility=visibility,estimates=estimates,recipe=recipe,status="partial",
                    parameter_confidence_semantics="Uncalibrated class and feature scores adjusted by cross-view agreement; count scores include their categorical probability.",
                    reconstruction_status="candidate" if recipe else "insufficient_evidence",warnings=warnings)

    def predict(self,images,calibration=None,output_dir=None):
        start=time.perf_counter()
        views=self.predict_views(images,calibration)
        result=self.fuse(views)
        if output_dir:
            folder=Path(output_dir)
            folder.mkdir(parents=True,exist_ok=True)
            result["masks"]=[]
            for i,v in enumerate(views):
                paths={}
                for k in ("object_mask","semantic_mask"):
                    p=folder/f"view_{i}_{k}.png"
                    Image.fromarray(v[k].astype("uint8")*(255 if k=="object_mask" else 1)).save(p)
                    paths[k]=str(p)
                result["masks"].append(paths)
        result["latency_seconds"]=time.perf_counter()-start
        return result

