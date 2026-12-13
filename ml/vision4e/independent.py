"""Independent, exhaustively annotated scene evaluation with the frozen Phase 4F policy."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from ml.scope import TRAIN_CLASSES
from ml.models.parameter_registry import CATEGORY_COUNTS, COUNT_RANGES
from .four_class import fused
from .metrics import match, divide
from .models import Models, bbox, iou
from .pipeline import ROOT, checkpoint, classify_image, localized, measure, export, save_rgb

DIGEST = "e4ee9682a338e10a2a890ca081d07842e994602b82564cb159153f7cd8b2a7ff"
DATA = ROOT/"test_images/independent"
PENDING = "Independent evaluation pending fresh annotated photos."
REVIEW_LABELS = {"no suitable proposal", "partial or incorrect segmentation", "incorrect crop",
                 "candidate filtering rejection", "classification error",
                 "engineering feature extraction failure", "unresolved"}


def freeze(benchmark, weights):
    data = json.loads(benchmark.read_bytes())
    policy = data["policy"]
    digest = hashlib.sha256(json.dumps(policy,sort_keys=True).encode()).hexdigest()
    if digest != DIGEST or data["policy_sha256"] != digest:
        raise ValueError("Phase 4F policy digest mismatch")
    with weights.open("rb") as stream:
        if hashlib.file_digest(stream,"sha256").hexdigest()!=policy["checkpoints"]["phase4f"]:
            raise ValueError("Phase 4F checkpoint digest mismatch")
    return policy


def local(root, name):
    path = (root/name).resolve()
    if not path.is_relative_to(root.resolve()) or Path(name).is_absolute():
        raise ValueError(f"Expected relative input path: {name}")
    return path


def read_annotations(path):
    images = json.loads(path.read_bytes())["images"]
    if not isinstance(images,list): raise ValueError("images must be a list")
    seen, categories = set(), {}
    for scene in images:
        photo = local(path.parent,scene["image"])
        if photo in seen or type(scene["exhaustive"]) is not bool or not isinstance(scene["objects"],list):
            raise ValueError(f"Duplicate image or invalid scene: {photo}")
        seen.add(photo)
        rgb = cv2.imread(str(photo))
        if rgb is None: raise ValueError(f"Unreadable image: {photo}")
        h,w = rgb.shape[:2]
        ids = set()
        for obj in scene["objects"]:
            if obj.get("review_failure") and (obj["review_failure"] not in REVIEW_LABELS or not obj.get("review_note")):
                raise ValueError("Manual failure attribution requires a recognized label and review_note")
            cid,cat = obj["component_id"],obj["category"]
            if not isinstance(cid,str) or not cid.strip() or cid in ids or cat not in TRAIN_CLASSES or categories.setdefault(cid,cat)!=cat:
                raise ValueError(f"Invalid component ID/category in {photo}")
            ids.add(cid)
            x,y,u,v = obj["box"]
            if not all(type(a) is int for a in obj["box"]) or not (0<=x<u<=w and 0<=y<v<=h):
                raise ValueError(f"Invalid original-pixel box in {photo}")
            for key,n in obj.get("visible_counts",{}).items():
                allowed={"spur_gear":{"tooth_count","hole_count"},"flange":{"hole_count"},"bearing":{"visible_ball_count"}}
                if key not in allowed.get(cat,set()) or type(n) is not int or n<0:
                    raise ValueError(f"Invalid verified count: {key}={n}")
            for field in ("dimensions_mm","ratios"):
                for value in obj.get(field,{}).values():
                    if type(value) not in (int,float) or not math.isfinite(value) or value<=0:
                        raise ValueError(f"Invalid measurement {field}")
            if obj.get("mask"):
                mask=cv2.imread(str(local(path.parent,obj["mask"])),0)
                if mask is None or mask.shape!=(h,w) or not mask.any(): raise ValueError("Invalid reference mask")
    return images


def classification(cm, extras):
    classes={}
    for i,cat in enumerate(TRAIN_CLASSES):
        tp=int(cm[i,i])
        support=int(cm[i].sum())
        assigned=int(cm[:,i].sum()+extras[i])
        classes[cat]=dict(support=support,assigned=assigned,precision=divide(tp,assigned),
                          recall=divide(tp,support),f1=divide(2*tp,support+assigned))
    supported=[c["f1"] for c in classes.values() if c["support"]]
    return dict(per_class=classes,macro_f1_supported=divide(sum(supported),len(supported)),
                macro_f1_four_class=divide(sum(supported),4) if len(supported)==4 else None,
                confusion=cm.tolist(),unmatched_by_class=extras.tolist())


def localization_evidence(reference, rows, trace):
    """Record box-overlap evidence without treating it as mask correctness."""
    stages = []
    for reason in ("decoder_quality", "mask_quality", "low_fill", "overlap_suppression",
                   "candidate_limit", "rank_cutoff"):
        events = [event for event in trace if event["reason"] == reason
                  and iou(event["box"], reference["box"]) >= .5]
        if events:
            best = max(events, key=lambda event: iou(event["box"], reference["box"]))
            stages.append(dict(stage=reason, count=len(events),
                best_box_iou=iou(best["box"], reference["box"]),
                example={key: best[key] for key in ("mask", "score", "stability", "flags", "rank")
                         if key in best}))
    return dict(matching_rejected_stages=stages,
                best_selected_box_iou=max((iou(row["box"], reference["box"]) for row in rows), default=0.),
                mask_correctness_verified=False, cause_confirmed=False)


def count_capability(category, key, truth, method, profile="baseline"):
    """Describe representable outputs of the current frozen inference path."""
    neural = key in CATEGORY_COUNTS[category] and COUNT_RANGES[key][0] <= truth <= COUNT_RANGES[key][1]
    analytical_minimum = {"tooth_count": 1, "hole_count": 3, "visible_ball_count": 3}
    allowed = {"spur_gear": {"tooth_count", "hole_count"}, "flange": {"hole_count"},
               "bearing": {"visible_ball_count"}}
    analytical = key in allowed.get(category, set()) and truth >= analytical_minimum[key]
    if profile=="phase4g2b" and truth==0 and (category,key) in (("spur_gear","hole_count"),("bearing","visible_ball_count")):
        analytical=True
    return {"neural": neural, "analytical": analytical, "fused": neural or analytical}[method]


class Scores:
    def __init__(self, three_targets=False, engineering_profile="baseline"):
        self.three_targets=three_targets
        self.engineering_profile=engineering_profile
        self.cm=np.zeros((4,5),int)
        self.exhaustive=self.cm.copy()
        self.oracle=self.cm.copy()
        self.extras=np.zeros(4,int)
        self.n=self.full=self.partial_extras=0
        self.box_sum=0.
        self.ids=set()
        self.features=defaultdict(Counter)
        self.feature_diagnostics=defaultdict(Counter)
        self.errors=defaultdict(list)
        self.dimensions=Counter()
        self.failure=Counter()

    def scene(self,scene,rows,crops,trace,root):
        gt=scene["objects"]
        if self.three_targets and any(g["category"]=="unknown" for g in gt):
            raise ValueError("Archive ground truth must contain only the three target categories")
        mapping,overlap=match(gt,rows)
        self.n+=1
        self.full+=scene["exhaustive"]
        cm=np.zeros_like(self.cm)
        details=[]
        for j,p in enumerate(rows):
            if j not in mapping.values():
                if scene["exhaustive"]: self.extras[TRAIN_CLASSES.index(p["category"])]+=1
                elif not self.three_targets or p["category"]!="unknown": self.partial_extras+=1
        for i,(g,crop) in enumerate(zip(gt,crops,strict=True)):
            self.ids.add(g["component_id"])
            cat=g["category"]
            a=TRAIN_CLASSES.index(cat)
            self.oracle[a,TRAIN_CLASSES.index(crop["category"])]+=1
            p=rows[mapping[i]] if i in mapping else None
            cm[a,TRAIN_CLASSES.index(p["category"]) if p else 4]+=1
            issues=[]
            engineering_evidence={}
            mask_iou=None
            box_iou=float(overlap[i,mapping[i]]) if p else 0.
            self.box_sum+=box_iou
            if not p:
                rejected=any(t["reason"] not in ("proposed","selected") and iou(t["box"],g["box"])>=.5 for t in trace)
                issues.append("candidate filtering rejection" if rejected else
                              "unresolved" if any(iou(r["box"],g["box"])>=.5 for r in rows) else "no suitable proposal")
            else:
                if g.get("mask"):
                    mask=cv2.imread(str(local(root,g["mask"])),0)>0
                    mask_iou=float((mask&p["mask"]).sum()/(mask|p["mask"]).sum())
                    if mask_iou<.5: issues.append("partial or incorrect segmentation")
                if p["category"]!=cat:
                    issues.append("classification error")
                    if crop["category"]==cat and not g.get("review_failure"): issues.append("unresolved")
            correct=p is not None and p["category"]==cat
            for k,truth in g.get("visible_counts",{}).items():
                feature=(p["geometry"]["features"].get(k,{}) if correct else {})
                methods=dict(neural=p["neural"]["counts"].get(k) if correct else None,
                             analytical=feature.get("value"),fused=p["fused_counts"].get(k) if correct else None)
                for method,val in methods.items():
                    c=self.features[f"{cat}/{k}/{method}"]
                    c["eligible"]+=1
                    c["returned"]+=int(val is not None)
                    c["correct"]+=int(val==truth)
                    supported=count_capability(cat,k,truth,method,self.engineering_profile)
                    upstream="ready" if correct else "missed_localization" if p is None else "incorrect_category"
                    status=("unsupported_target" if not supported else upstream if not correct else
                            "unavailable" if val is None else "correct" if val==truth else "incorrect")
                    engineering_evidence[f"{k}/{method}"]=dict(reference=truth,estimate=val,
                        supported=supported,upstream=upstream,status=status)
                    self.feature_diagnostics[f"{cat}/{k}/{method}"][status]+=1
                if correct and methods["fused"]!=truth: issues.append("engineering feature extraction failure")
            ratios=dict(g.get("ratios",{}))
            dims=g.get("dimensions_mm",{})
            self.dimensions.update(dims.keys())
            if dims.get("outer_diameter"):
                for k,value in dims.items():
                    if k!="outer_diameter": ratios.setdefault(k,value/dims["outer_diameter"])
            for k,truth in ratios.items():
                error=self.errors[f"{cat}/{k}"]
                estimate=p["geometry"]["ratios"].get(k) if correct else None
                error.append(abs(estimate-truth) if estimate is not None else None)
                if correct and estimate is None: issues.append("engineering feature extraction failure")
            if g.get("review_failure"):
                issues.append(g["review_failure"])
            issues=list(dict.fromkeys(issues))
            self.failure.update(issues)
            details.append(dict(component_id=g["component_id"],category=cat,selected_index=mapping.get(i),
                box_iou=box_iou,mask_iou=mask_iou,annotated_crop=crop,failures=issues,
                localization_evidence=localization_evidence(g,rows,trace) if p is None else None,
                classification_evidence=("prediction_changes_with_framing" if crop["category"]==cat
                                         else "reference_crop_also_incorrect") if p is not None and not correct else None,
                engineering_evidence=engineering_evidence))
        self.cm+=cm
        if scene["exhaustive"]: self.exhaustive+=cm
        return details

    def result(self):
        n=int(self.cm.sum())
        matched=int(self.cm[:,:4].sum())
        correct=int(np.trace(self.cm))
        result=dict(images=self.n,physical_parts=len(self.ids),objects=n,exhaustive_images=self.full,
            matched=matched,missed=n-matched,localization_recall=divide(matched,n),
            box_iou_all=divide(self.box_sum,n),box_iou_matched=divide(self.box_sum,matched),
            annotated_crop_accuracy=divide(int(np.trace(self.oracle)),n),automatic_accuracy=divide(correct,n),
            accuracy_given_match=divide(correct,matched),automatic_confusion_all=self.cm.tolist(),
            annotated_crop=classification(self.oracle,np.zeros(4,int)),automatic_exhaustive=classification(self.exhaustive,self.extras),
            false_positives_per_exhaustive_image=divide(int(self.extras.sum()),self.full),
            unmatched_in_partial_scenes=self.partial_extras,feature_counts=self.features,
            feature_diagnostics=self.feature_diagnostics,
            ratio_errors={k:dict(eligible=len(v),returned=sum(x is not None for x in v),
                mae=divide(sum(x for x in v if x is not None),sum(x is not None for x in v))) for k,v in self.errors.items()},
            dimensions_mm_reference_counts=self.dimensions,absolute_mm_mae=None,failure_counts=self.failure)
        if self.three_targets:
            for name in ("annotated_crop","automatic_exhaustive"):
                summary=result[name]
                values=[summary["per_class"][cat]["f1"] for cat in TRAIN_CLASSES[:3]
                        if summary["per_class"][cat]["support"]]
                summary["macro_f1_three_target"]=sum(values)/3 if len(values)==3 else None
            result.update(false_positives_per_exhaustive_image=divide(int(self.extras[:3].sum()),self.full),
                          unknown_predictions_on_targets=int(self.cm[:,3].sum()),
                          unknown_unmatched_exhaustive=int(self.extras[3]))
        return result


def predict(rgb,model,engine,policy,folder):
    folder.mkdir(parents=True)
    events=[]
    def record(mask,reason,**info):
        name=f"proposal-{len(events):03}.png"
        if not cv2.imwrite(str(folder/name),np.uint8(mask)*255): raise OSError(name)
        events.append(dict(mask=name,box=bbox(mask),reason=reason,**info))
    args=SimpleNamespace(**policy)
    chosen=policy["selected"]["phase4f"]
    regions=engine.run(engine.segment,rgb,None,args.grid,record)
    proposals=localized(model,rgb,regions,args,chosen["variant"])
    kept=[]
    for r in proposals:
        confidence=max(r["probabilities"].values())
        keep=r["rank"]>=chosen["cutoff"]
        record(r["mask"],"selected" if keep else "rank_cutoff",rank=r["rank"],category=r["category"],
               confidence=confidence,transform=r["transform"])
        if keep:
            r["confidence"]=confidence
            kept.append(r)
    rows=measure(rgb,kept)
    for r in rows: r["fused_counts"]=fused(r,chosen["fusion_threshold"])
    export(folder,rgb,rows,None,args,dict(policy_sha256=DIGEST,proposals=events))
    overlay=rgb.copy()
    for e in events:
        x,y,u,v=e["box"]
        if u<=x or v<=y: continue
        color=(30,240,80) if e["reason"]=="selected" else (240,100,20)
        cv2.rectangle(overlay,(x,y),(u-1,v-1),color,1)
        label=e["reason"] if "confidence" not in e else f"{e['reason']} {e['category']} {e['confidence']:.2f}"
        cv2.putText(overlay,label,(x,max(y,14)),0,.4,color,1)
    save_rgb(folder/"proposal-review.jpg",overlay)
    return rows,events


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annotations",type=Path,default=DATA/"annotations.json")
    p.add_argument("--output",type=Path,default=ROOT/"reports/phase4g/independent")
    p.add_argument("--validate-only",action="store_true")
    p.add_argument("--archive-lock",type=Path,help="Verify frozen archive cohort and score three target categories")
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    args=p.parse_args()
    policy=freeze(ROOT/"reports/phase4f/benchmark.json",ROOT/"ml/checkpoints/phase4f/best.pt")
    if args.archive_lock:
        from .archive_holdout import verify_lock
        verify_lock(args.annotations,args.archive_lock)
    scenes=read_annotations(args.annotations)
    if not scenes:
        print("No approved archive images; inference skipped." if args.archive_lock else PENDING)
        return
    if args.validate_only:
        print(f"Verified frozen policy and annotations for {len(scenes)} scenes.")
        return
    if args.output.exists(): p.error("Choose a fresh output directory")
    sam=ROOT/"ml/pretrained/phase4e/small"
    for name in ("model.safetensors","config.json","preprocessor_config.json"):
        if not (sam/name).is_file(): raise FileNotFoundError(sam/name)
    model=checkpoint("phase4f",args.device)
    model.temperature=policy["selected"]["phase4f"]["temperature"]
    engine=Models(args.device,policy["sam"],False,518)
    scores=Scores(three_targets=bool(args.archive_lock))
    for i,scene in enumerate(scenes):
        rgb=cv2.imread(str(local(args.annotations.parent,scene["image"])))[:,:,::-1].copy()
        folder=args.output/f"scene-{i:04}"
        rows,trace=predict(rgb,model,engine,policy,folder)
        crops=[]
        for j,g in enumerate(scene["objects"]):
            x,y,u,v=g["box"]
            patch=rgb[y:v,x:u]
            crops.append(classify_image(model,patch)[0])
            save_rgb(folder/f"reference-{j}-crop.png",patch)
        detail=scores.scene(scene,rows,crops,trace,args.annotations.parent)
        (folder/"evaluation.json").write_text(json.dumps(dict(scene=scene,objects=detail),indent=2,allow_nan=False))
    result=dict(policy_sha256=DIGEST,checkpoint_sha256=model.identifier,classes=TRAIN_CLASSES,
                annotations_sha256=hashlib.sha256(args.annotations.read_bytes()).hexdigest(),**scores.result())
    (args.output/"evaluation.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(args.output/"evaluation.json")


if __name__=="__main__": main()

