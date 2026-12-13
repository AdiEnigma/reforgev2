"""IoU-first one-to-one scoring. Missed unknowns are misses too."""
from collections import Counter,defaultdict
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from ml.scope import TRAIN_CLASSES as LABELS
from .models import iou


def divide(a,b):
    return float(a/b) if b else None


def mean(values):
    return float(np.mean(values)) if len(values) else None


def match(gt,pred):
    overlaps=np.array([[iou(g["box"],p["box"]) for p in pred] for g in gt])
    if not gt or not pred: return {},overlaps.reshape(len(gt),len(pred))
    # Maximize valid matches before IoU. Below-threshold boxes cannot steal matches.
    row,col=linear_sum_assignment((overlaps>=.5)*(10+overlaps),maximize=True)
    return {int(i):int(j) for i,j in zip(row,col) if overlaps[i,j]>=.5},overlaps


def references(target,category):
    mask=np.uint8(target["object_mask"])
    shapes,tree=cv2.findContours(mask,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    holes=sum(cv2.contourArea(c)>4 and tree[0,i,3]>=0 for i,c in enumerate(shapes))
    expected={}
    if category=="spur_gear" and "tooth_count" in target["discrete"] and not any(a.any() for a in (mask[0],mask[-1],mask[:,0],mask[:,-1])):
        expected["tooth_count"]=target["discrete"]["tooth_count"]
    if category=="flange" and holes>=target["discrete"].get("hole_count",999)+1:
        expected["hole_count"]=target["discrete"]["hole_count"]
    if category=="bearing" and target["subtype"]=="open":
        balls=sum(f["feature_id"].startswith("ball/") and f["visible_pixels"]>=5 for f in target["features"])
        if balls: expected["visible_ball_count"]=balls
    return expected


class Metrics:
    def __init__(self):
        self.cm=np.zeros((4,5),int)
        self.fp=np.zeros(4,int)
        self.boxes=[]
        self.masks=[]
        self.counts=defaultdict(Counter)
        self.errors=defaultdict(list)
        self.stage=Counter()
        self.neural=Counter()
        self.frames=0
        self.seconds=0.
        self.peak=0
        self.transitions=0
        self.support=0

    def add(self,gt,pred,seconds,peak):
        self.frames+=1
        self.seconds+=seconds
        self.peak=max(self.peak,peak)
        mapping,overlaps=match(gt,pred)
        for j,p in enumerate(pred):
            if j not in mapping.values(): self.fp[LABELS.index(p["category"])]+=1
        for i,g in enumerate(gt):
            p=pred[mapping[i]] if i in mapping else None
            label=g["category"]
            a=LABELS.index(label)
            self.cm[a,LABELS.index(p["category"]) if p else 4]+=1
            self.boxes.append(float(overlaps[i,mapping[i]]) if p else 0.)
            if label=="flange":
                self.stage[p["category"] if p else "missed"]+=1
                if p: self.neural[p["winner"]]+=1
            if p and "geometry" in p:
                f=p["geometry"]["features"]
                self.transitions+=int(f.get("visible_width_cue",{}).get("value") is not None)
                self.support+=sum("+ relative depth" in v["method"] for v in f.values())
            if "target" not in g: continue
            t=g["target"]
            mask=t["object_mask"]
            self.masks.append(float((mask&p["mask"]).sum()/(mask|p["mask"]).sum()) if p else 0.)
            obs=p.get("geometry",p["neural"]) if p and p["category"]==label else {}
            for name,n in g["visible"].items():
                c=self.counts[name]
                c["eligible"]+=1
                v=obs.get("counts",{}).get(name)
                if name=="visible_ball_count": v=obs.get("features",{}).get(name,{}).get("value")
                if v is not None:
                    c["returned"]+=1
                    c["correct"]+=int(v==n)
            ref=t["normalized_ratios"]
            for k in ("bore_diameter","inner_diameter","hole_diameter","pitch_circle_diameter","root_diameter"):
                value=obs.get("ratios",{}).get(k)
                if value is not None and k in ref:
                    self.errors[k].append(abs(value-ref[k]/ref.get("outer_diameter",1.)))
        return mapping

    def output(self):
        cm=self.cm
        n=int(cm.sum())
        correct=int(np.trace(cm))
        matched=int(cm[:,:4].sum())
        per={}
        for i,k in enumerate(LABELS):
            tp=int(cm[i,i])
            total=int(cm[i].sum())
            assigned=int(cm[:,i].sum()+self.fp[i])
            per[k]=dict(support=total,precision=divide(tp,assigned) or 0.,recall=divide(tp,total),
                        f1=divide(2*tp,total+assigned) or 0.)
        return dict(images=self.frames,objects=n,correct=correct,matched=matched,missed=n-matched,
                    false_positives=int(self.fp.sum()),fp_by_class=self.fp.tolist(),confusion=cm.tolist(),
                    accuracy=divide(correct,n),conditional_accuracy=divide(correct,matched),
                    balanced_accuracy=mean([v["recall"] for v in per.values() if v["support"]]),
                    per_class=per,unknown_recall=per["unknown"]["recall"],unknown_predictions=int(cm[:,3].sum()),
                    coverage=divide(cm[:,:3].sum(),n),abstention=divide(cm[:,3:].sum(),n),
                    box_iou=mean(self.boxes),matched_box_iou=divide(sum(self.boxes),matched),
                    mask_iou=mean(self.masks),flange_outcomes=self.stage,flange_raw_winners=self.neural,
                    visible_counts={k:dict(**c,accuracy=divide(c["correct"],c["returned"]),
                        end_to_end=divide(c["correct"],c["eligible"])) for k,c in self.counts.items()},
                    ratio_mae={k:dict(n=len(v),mae=mean(v)) for k,v in self.errors.items()},
                    relative_transitions=self.transitions,depth_supported_boundaries=self.support,
                    seconds_per_image=divide(self.seconds,self.frames),peak_allocated_bytes=int(self.peak))
