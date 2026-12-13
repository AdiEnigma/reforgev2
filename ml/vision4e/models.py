"""Image-only SAM2.1 and relative depth. No compiled SAM extensions."""
import gc
import json
import cv2
import numpy as np
import torch
from .weights import weights


def bbox(mask):
    x,y,w,h=cv2.boundingRect(mask.astype(np.uint8))
    return [x,y,x+w,y+h]


def iou(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0]))
    y=max(0,min(a[3],b[3])-max(a[1],b[1]))
    return x*y/max(1,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-x*y)


def crop(rgb,mask,size=384,occupancy=.85):
    if not .1<=occupancy<=1 or not mask.any():
        raise ValueError("Invalid occupancy or empty mask")
    x,y,u,v=bbox(mask)
    side=int(np.ceil(max(u-x,v-y)/occupancy))
    left,top=(x+u-side)//2,(y+v-side)//2
    scale=size/side
    transform=np.array([[scale,0,(.5-left)*scale-.5],[0,scale,(.5-top)*scale-.5]])
    def render(image):
        return cv2.warpAffine(image,transform,(size,size),borderValue=(127,)*3)
    return render(rgb),render(np.where(mask[:,:,None],rgb,127)),transform


def quality(mask,score):
    flags=[]
    fraction=mask.mean()
    if fraction<.006: flags.append("tiny")
    if fraction>.94: flags.append("background")
    if score<.65: flags.append("low_score")
    sides=sum(int(a.any()) for a in [mask[0],mask[-1],mask[:,0],mask[:,-1]])
    if sides>=3: flags.append("background_border")
    elif sides: flags.append("clipped")
    return flags


def candidates(raw,limit=5,trace=None):
    scored=[]
    for mask,score,stability in raw:
        flags=quality(mask,score)
        if set(flags)-{"clipped"} or stability<.72:
            if trace: trace(mask, "mask_quality", flags=flags, stability=stability, score=score)
            continue
        x,y,u,v=box=bbox(mask)
        h,w=mask.shape
        fill=mask.sum()/((u-x)*(v-y))
        if fill<.08:
            if trace: trace(mask, "low_fill", fill=float(fill))
            continue
        center=1-np.hypot((x+u)/w-1,(y+v)/h-1)/1.4143
        rank=.45*score+.2*stability+.16*center+.1*min(fill*2,1)+.09*min(mask.mean()*8,1)-.14*bool(flags)
        scored.append(dict(mask=mask,box=box,score=score,stability=stability,rank=float(rank),flags=flags))
    selected=[]
    for r in sorted(scored,key=lambda r:-r["rank"]):
        if len(selected)>=limit:
            if trace: trace(r["mask"], "candidate_limit", rank=r["rank"])
            continue
        if any(iou(r["box"],s["box"])>.55 or
               np.logical_and(r["mask"],s["mask"]).sum()>.88*min(r["mask"].sum(),s["mask"].sum()) for s in selected):
            if trace: trace(r["mask"], "overlap_suppression", rank=r["rank"])
            continue
        selected.append(r)
        if trace: trace(r["mask"], "proposed", rank=r["rank"])
        if len(selected)>=limit and not trace: break
    return selected


class Models:
    def __init__(self,device="cuda",size="small",tiny_fallback=False,depth_size=518):
        if device=="cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Use --device cpu")
        self.device,self.size,self.tiny_fallback=device,size,tiny_fallback
        self.depth_size=depth_size
        self.sam=self.depth_model=None
        self.recoveries=[]

    def run(self,fn,*args):
        while True:
            try:
                with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16,
                        enabled=self.device=="cuda" and torch.cuda.is_bf16_supported()):
                    return fn(*args)
            except torch.cuda.OutOfMemoryError:
                if self.device!="cuda": raise
            self.sam=self.depth_model=None
            gc.collect()
            torch.cuda.empty_cache()
            if self.tiny_fallback and self.size=="small" and fn==self.segment:
                self.size="tiny"
            else:
                self.device="cpu"
            self.recoveries.append([self.size,self.device])

    def segment(self,rgb,boxes=None,grid=5,trace=None,raw_output=False):
        if self.sam is None:
            from transformers import Sam2Config,Sam2Model
            path=weights(self.size)
            config=Sam2Config.from_dict(json.loads((path/"config.json").read_bytes()))
            model,info=Sam2Model.from_pretrained(path,config=config,local_files_only=True,output_loading_info=True)
            if info["missing_keys"] or info["mismatched_keys"]:
                raise RuntimeError(str(info["missing_keys"]))
            self.sam=model.eval().to(self.device)
        h,w=rgb.shape[:2]
        image=cv2.resize(rgb,(1024,1024),interpolation=cv2.INTER_LINEAR)
        tensor=torch.as_tensor(image,device=self.device).float()/255
        tensor=(tensor-tensor.new_tensor([.485,.456,.406]))/tensor.new_tensor([.229,.224,.225])
        features=self.sam.get_image_embeddings(tensor.permute(2,0,1)[None].contiguous())
        if boxes is None:
            axis=(np.arange(grid)+.5)*1024/grid
            prompts=np.stack(np.meshgrid(axis,axis),-1).reshape(-1,1,2)
        else:
            prompts=np.asarray(boxes)*[1024/w,1024/h,1024/w,1024/h]
        raw=[]
        for j in range(0,len(prompts),8):
            prompt=torch.as_tensor(prompts[j:j+8],device=self.device,dtype=torch.float32)[None]
            key="input_points" if boxes is None else "input_boxes"
            out=self.sam(image_embeddings=features,multimask_output=boxes is None,**{key:prompt})
            logits=out.pred_masks.flatten(0,2).float()
            scores=out.iou_scores.flatten().float()
            stable=(logits>1).sum((1,2))/(logits>-1).sum((1,2)).clamp(min=1)
            use=(scores>=.65)&(stable>=.72) if boxes is None and not raw_output else torch.ones_like(scores,dtype=torch.bool)
            if trace and boxes is None:
                for logit,score,st in zip(logits[~use].cpu().numpy(),scores[~use].tolist(),stable[~use].tolist()):
                    trace(cv2.resize(logit,(w,h))>0,"decoder_quality",score=score,stability=st)
            for logit,score,st in zip(logits[use].cpu().numpy(),scores[use].tolist(),stable[use].tolist()):
                raw.append((cv2.resize(logit,(w,h))>0,score,st))
        return candidates(raw,trace=trace) if boxes is None and not raw_output else raw

    def depth(self,rgb):
        if self.depth_model is None:
            from transformers import AutoImageProcessor,AutoModelForDepthEstimation
            path=weights("depth")
            self.processor=AutoImageProcessor.from_pretrained(path,local_files_only=True,use_fast=False)
            self.depth_model=AutoModelForDepthEstimation.from_pretrained(path,local_files_only=True).eval().to(self.device)
        inputs=self.processor(images=rgb,return_tensors="pt",size={"height":self.depth_size,"width":self.depth_size})
        pred=self.depth_model(**inputs.to(self.device)).predicted_depth[0].float().cpu().numpy()
        return cv2.resize(pred,rgb.shape[1::-1],interpolation=cv2.INTER_CUBIC)
