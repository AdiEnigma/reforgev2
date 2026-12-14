"""Offline image-only decoding and robust category-routed view fusion."""
import hashlib
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image
from ml.datasets.loader import CLASSES,SEMANTICS
from ml.scope import active_category
from ml.models.parameter_registry import CATEGORY_COUNTS,CATEGORY_RATIOS,COUNT_RANGES,DISCRETE_NAMES,FEATURES,RATIO_NAMES,SUBTYPES,DEPENDENCY
from ml.inference.calibration import normalize_evidence,scale_evidence
from ml.inference.recipe_adapter import recipe_estimates,recipe_from_parameters,InsufficientEvidence

def classify(probs, threshold):
    """Apply the legacy confidence threshold before routing to active classes."""
    if 1-max(probs[:-1]) >= threshold:
        return "unknown"
    return active_category(CLASSES[int(probs.argmax())])

def median(values,weights):
    order=np.argsort(values)
    w=np.asarray(weights)[order]
    return float(np.asarray(values)[order][np.searchsorted(w.cumsum(),w.sum()/2)])

class Predictor:
    solver_mode="analytical"
    standard_gear_angle=None
    strict_reconstruction=False
    use_sam=True
    _sam_models=None

    @classmethod
    def from_checkpoint(cls,path,device="cpu"):
        from ml.training.checkpoint import load_model
        model,ck=load_model(path,device)
        inst=cls()
        inst.model=model.eval()
        inst.device=device
        inst.resolution=ck["config"].get("resolution",256)
        inst.crop_resolution=ck["config"].get("crop_resolution") if ck["config"].get("phase2b") else None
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
            if self.solver_mode!="neural":
                from ml.inference.calibration import phase3_evidence
                try:
                    e=phase3_evidence(e,image)
                    pose=e.get("_pose_reference") if e and e.get("elevated_reference") else None
                    e=normalize_evidence(e,(h,w))
                    if pose: e["pose_reference"]=pose
                except (ValueError,cv2.error) as exc:
                    if not isinstance(e,dict) or e.get("scenario")!="a4": raise
                    e={"scenario":"uncalibrated","reason":f"A4 evidence rejected: {exc}"}
            else:
                e=normalize_evidence(e,(h,w))
            t=preprocess_image(image,e,self.resolution,getattr(self,"crop_resolution",None))
            if full_frame_only: t["crop"]=t["full"]
            out=self.model(*(t[k][None].to(self.device) for k in ("full","crop","evidence")))
            def arr(k,op): return op(out[k][0].float()).cpu().numpy()
            v={k:arr(k,lambda x:x.softmax(-1)) for k in ("category","subtype","counts")}
            v.update({k:arr(k,torch.sigmoid) for k in ("presence","visibility")})
            v["ratios"]=arr("ratios",lambda x:x)
            v["object_mask"]=cv2.resize(arr("object",torch.sigmoid)[0],(w,h))>.5
            if self.solver_mode != "neural":
                om = v["object_mask"]
                area_frac = float(om.mean())
                x_o, y_o, bw_o, bh_o = cv2.boundingRect(om.astype(np.uint8)) if om.any() else (0, 0, 0, 0)
                fill_o = float(om.sum()) / max(float(bw_o * bh_o), 1.0)
                border_sides = sum(int(a.any()) for a in (om[0], om[-1], om[:, 0], om[:, -1])) if om.any() else 4
                f_img = image.astype(np.float32)
                b_px = np.concatenate([f_img[:4].reshape(-1, 3), f_img[-4:].reshape(-1, 3), f_img[:, :4].reshape(-1, 3), f_img[:, -4:].reshape(-1, 3)], 0)
                border_std = float(np.mean(np.std(b_px, axis=0)))
                degenerate = area_frac < 0.008 or area_frac > 0.94 or fill_o < 0.14 or border_sides >= 3

                sam_weights = Path(__file__).resolve().parents[2] / "ml/pretrained/phase4e/small/model.safetensors"
                used_sam = False
                if self.use_sam and not full_frame_only and sam_weights.exists() and (degenerate or border_std > 12.0):
                    try:
                        from ml.vision4e.models import Models, crop as sam_crop
                        if self._sam_models is None:
                            self._sam_models = Models(device=str(self.device), size="small", tiny_fallback=False)
                        props = self._sam_models.run(self._sam_models.segment, image, None, 5)
                        if props:
                            c_res = int(getattr(self, "crop_resolution", None) or self.resolution)
                            best_pair = None
                            for prop in props[:3]:
                                p_mask = prop["mask"]
                                rgb_c, _, _ = sam_crop(image, p_mask, size=c_res, occupancy=0.85)
                                c_tensor = torch.from_numpy(rgb_c.transpose(2, 0, 1)).float().div(255.0)
                                mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
                                std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
                                c_tensor = (c_tensor - mean) / std
                                out_s = self.model(t["full"][None].to(self.device), c_tensor[None].to(self.device), t["evidence"][None].to(self.device))
                                p_cat = out_s["category"][0].float().softmax(-1).cpu().numpy()
                                target_ev = float(max(p_cat[CLASSES.index(k)] for k in ("spur_gear", "flange", "bearing")))
                                score_s = 0.88 * float(prop["rank"]) + 0.12 * target_ev
                                if best_pair is None or score_s > best_pair[0]:
                                    best_pair = (score_s, p_mask, out_s)
                            if best_pair is not None:
                                _, v["object_mask"], out_best = best_pair
                                def arr_s(k, op): return op(out_best[k][0].float()).cpu().numpy()
                                v.update({k: arr_s(k, lambda x: x.softmax(-1)) for k in ("category", "subtype", "counts")})
                                v.update({k: arr_s(k, torch.sigmoid) for k in ("presence", "visibility")})
                                v["ratios"] = arr_s("ratios", lambda x: x)
                                v["keypoints"] = arr_s("keypoints", lambda x: x) * [w - 1, h - 1]
                                used_sam = True
                    except Exception:
                        used_sam = False

                if not used_sam and degenerate:
                    from ml.inference.geometric_engine import localize_object
                    loc = localize_object(image, mask=None)
                    if loc["found"] and loc["outer_contour"] is not None:
                        repaired = np.zeros((h, w), dtype=np.uint8)
                        cv2.drawContours(repaired, [loc["outer_contour"]], -1, 1, thickness=-1)
                        for hc in loc["hole_contours"]:
                            cv2.drawContours(repaired, [hc], -1, 0, thickness=-1)
                        v["object_mask"] = repaired > 0
            v["semantic_mask"]=cv2.resize(arr("semantic",lambda x:x.argmax(0)).astype("uint8"),(w,h),interpolation=cv2.INTER_NEAREST)
            v["keypoints"]=arr("keypoints",lambda x:x)*[w-1,h-1]
            v["evidence"]=e
            if self.solver_mode!="neural": v["rgb"]=image
            views.append(v)
        return views

    def fuse(self,views):
        if len(views) > 1:
            log_k = float(np.log(len(CLASSES)))
            view_weights = []
            for v in views:
                p = np.clip(np.asarray(v["category"], dtype=np.float64), 1e-8, 1.0)
                entropy = float(-np.sum(p * np.log(p)))
                view_weights.append(max(0.05, 1.0 - entropy / log_k))
            probs = np.average([v["category"] for v in views], axis=0, weights=view_weights)
        else:
            probs = np.mean([v["category"] for v in views], axis=0)
        geo_summary = None
        if self.solver_mode != "neural" and any(v.get("rgb") is not None for v in views):
            from ml.inference.geometry_classifier import geometry_assisted_classification
            probs, geo_summary = geometry_assisted_classification(probs, views)
        idx=int(probs.argmax())
        rejected=classify(probs,self.threshold)=="unknown"
        if rejected: idx=CLASSES.index("unknown")
        elif self.solver_mode!="neural" and set(np.argsort(probs)[-2:])=={1,5} and abs(probs[1]-probs[5])<.22:
            from ml.inference.analytical import extract
            evidence=[]
            for v in views:
                if v["category"].argmax() not in (1,5): continue
                obs=extract(v["rgb"],v["object_mask"],"flange","plain",v["evidence"])
                if {"bore_diameter","pitch_circle_diameter"}<=obs["ratios"].keys(): evidence.append(1)
                else:
                    plate=extract(v["rgb"],v["object_mask"],"plate_with_holes","rectangular",v["evidence"])
                    if plate["details"].get("face_hole_centers"): evidence.append(5)
            if evidence and len(set(evidence))==1:
                probs=probs.copy()
                probs[evidence[0]]+=.22
                probs/=probs.sum()
                idx=int(probs.argmax())
        cat=active_category(CLASSES[idx])
        if cat=="unknown":
            rejected=True
            idx=CLASSES.index(cat)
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
        assumptions=[]
        diagnostics=[]
        if rejected:
            diagnostics.append("Component category was rejected by the classifier.")
        elif self.solver_mode=="neural":
            dims=physical or {k:v*100 for k,v in ratios.items()}
            recipe_subtype="exterior_only" if cat=="bearing" and subtype=="shielded" else subtype
            try:
                if cat=="spur_gear" and self.strict_reconstruction and subtype=="keyway":
                    raise InsufficientEvidence("Strict keyway reconstruction requires analytical bore-face measurements.")
                recipe,assumptions=recipe_from_parameters(cat,recipe_subtype,dims,counts,
                    {"pressure_angle":self.standard_gear_angle},approximate_gear=not self.strict_reconstruction)
                if cat=="spur_gear" and subtype in ("keyway","webbed"):
                    assumptions.append("Angular indexing of the bore keyway or web holes against the teeth assumed by the CAD convention")
            except InsufficientEvidence as exc: diagnostics.append(f"Neural recipe: {exc}")
            else:
                if not scale: assumptions.append("Relative STEP uses a nominal 100 mm bounding dimension.")
        estimates=[dict(version="1",parameter=k,value=v,units=unit,origin=origin,confidence=confidence[k],uncertainty=None,provenance=src)
                   for group,unit,origin,src in [(ratios,"1","model_predicted","normalized head"),(counts,"1","model_predicted","count head"),(physical,"mm","geometrically_derived","reference scale times model ratio")] for k,v in group.items()]
        result=dict(version="1",component_id="input",model_version="2.0",checkpoint_id=self.identifier,input_image_count=len(views),
                    predicted_category=cat,category_probabilities=dict(zip(CLASSES,map(float,probs))),predicted_subtype=subtype,unknown_rejected=rejected,
                    scale_status="calibrated" if scale else "relative",calibration_mode=sorted({v["evidence"]["scenario"] for v in views}),
                    scale_mm=scale,scale_observations=scales,ratio_parameters=ratios,discrete_parameters=counts,physical_parameters=physical,
                    feature_presence=presence,feature_visibility=visibility,estimates=estimates,recipe=recipe,status="partial",
                    parameter_confidence_semantics="Uncalibrated class and feature scores adjusted by cross-view agreement; count scores include their categorical probability.",
                    reconstruction_status=("exterior_only" if recipe and recipe["subtype"]=="exterior_only" else
                                           "approximate" if recipe else "insufficient_evidence"),
                    geometric_evidence=geo_summary,
                    recipe_assumptions=assumptions,reconstruction_diagnostics=diagnostics,warnings=warnings+assumptions)
        if self.solver_mode!="neural":
            from ml.inference.solver import refine
            return refine(result,views,self.solver_mode,self.standard_gear_angle,self.strict_reconstruction)
        if recipe:
            estimates.extend(recipe_estimates(recipe,assumptions,self.standard_gear_angle))
        return result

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

