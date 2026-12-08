"""Losses use the annotated category for supervision only."""
import itertools
import torch
from torch.nn import functional as F
from ml.models.parameter_registry import RATIO_NAMES,DISCRETE_NAMES
from ml.datasets.loader import SEMANTICS

DEFAULT_WEIGHTS=dict(category=1.,subtype=.45,object=1.,semantic=.65,ratios=3.,counts=.45,
                     presence=.16,visibility=.18,keypoints=.22,geometry=.08)

def masked(values,mask):
    return (values*mask).sum()/mask.sum().clamp_min(1)

def balanced_semantic_loss(logits, labels):
    # Each stride-two logit sees the distribution of its four source pixels.
    # Preserve thin features without building one-hot masks at full resolution.
    b,c,h,w = logits.shape
    cells = labels.reshape(b,h,2,w,2).permute(0,2,4,1,3).reshape(b,4,h,w)
    target = torch.zeros_like(logits).scatter_add_(1,cells.clamp_max(c-1),(cells!=255).to(logits.dtype)*.25)
    counts = target.sum((0,2,3))
    # Cap inverse-square-root weights so isolated pixels cannot dominate.
    weight = (counts.max()/counts.clamp_min(1)).sqrt().clamp(max=8)
    logp = logits.log_softmax(1)
    p = logp.exp()
    weighted = target*weight[None,:,None,None]
    focal = -(weighted*(1-p).square()*logp).sum()/weighted.sum().clamp_min(1)
    dice = 1-(2*(p*target).sum((0,2,3))+1)/((p*target.sum(1,keepdim=True)).sum((0,2,3))+counts+1)
    return focal+masked(dice,weight*(counts>0))


def multitask_loss(out,b,weights=None,balanced=False):
    cat=b["category"]
    idx=torch.arange(len(cat),device=cat.device)
    sub=out["subtype"][idx,cat.clamp_min(0)].float()
    ratios=out["ratios"][idx,cat.clamp_min(0)].float()
    counts=out["counts"][idx,cat.clamp_min(0)].float()
    semantic=out["semantic"].float()
    size=semantic.shape[2:]
    obj=F.interpolate(b["object_mask"].reshape(len(cat),1,*b["object_mask"].shape[-2:]).float(),size=size,mode="area")
    logits=out["object"].float()
    prob=logits.sigmoid()
    dice=1-(2*(prob*obj).sum((1,2,3))+1)/((prob+obj).sum((1,2,3))+1)
    loss={}
    loss["category"]=masked(F.cross_entropy(out["category"].float(),cat,ignore_index=-1,reduction="none"),cat>=0)
    loss["subtype"]=masked(F.cross_entropy(sub,b["subtype"],ignore_index=-1,reduction="none"),b["subtype"]>=0)
    loss["object"]=F.binary_cross_entropy_with_logits(logits,obj)+dice.mean()
    if balanced:
        loss["semantic"]=balanced_semantic_loss(semantic,b["semantic"])
    else:
        seg=F.interpolate(b["semantic"][:,None].float(),size=size,mode="nearest")[:,0].long()
        sw=torch.ones(len(SEMANTICS),device=cat.device)
        sw[0]=.18
        onehot=F.one_hot(seg.clamp_max(len(SEMANTICS)-1),len(SEMANTICS)).permute(0,3,1,2).float()
        onehot=onehot*(seg!=255)[:,None]
        semprob=semantic.softmax(1)*(seg!=255)[:,None]
        s_truth=onehot.sum((0,2,3))
        sdice=1-(2*(onehot*semprob).sum((0,2,3))+1)/(s_truth+semprob.sum((0,2,3))+1)
        loss["semantic"]=(F.cross_entropy(semantic,seg,weight=sw,ignore_index=255,reduction="sum")/(sw[seg.clamp_max(len(sw)-1)]*(seg!=255)).sum().clamp_min(1e-8))+masked(sdice,(s_truth>0).float())
    regression=F.smooth_l1_loss(ratios,b["ratios"].float(),reduction="none",beta=.08)
    mask=b["ratio_mask"].float()
    # Four plate holes form an unordered set. Compare all 24 assignments,
    # carrying the validity bits with the corresponding target coordinates.
    slots=[RATIO_NAMES.index(f"hole_centers[{i}].{axis}") for i in range(4) for axis in ("x","y")]
    permutations=torch.tensor(list(itertools.permutations(range(4))),device=cat.device)
    target=b["ratios"][:,slots].reshape(-1,4,2)[:,permutations]
    valid=mask[:,slots].reshape(-1,4,2)[:,permutations]
    pred=ratios[:,slots].reshape(-1,1,4,2).expand_as(target)
    set_loss=(F.smooth_l1_loss(pred,target,reduction="none",beta=.08)*valid).sum((2,3)).min(1).values
    base=(regression*mask).sum(1)
    fixed=(regression[:,slots]*mask[:,slots]).sum(1)
    from ml.datasets.loader import CLASSES
    loss["ratios"]=(base+torch.where(cat==CLASSES.index("plate_with_holes"),set_loss-fixed,0.)).sum()/mask.sum().clamp_min(1)
    true_counts=b["counts"].long().clamp(0,counts.shape[-1]-1)
    ce=F.cross_entropy(counts.flatten(0,1),true_counts.flatten(),reduction="none").reshape_as(true_counts)
    loss["counts"]=masked(ce,b["count_mask"])
    for name in ("presence","visibility"):
        val=F.binary_cross_entropy_with_logits(out[name].float(),b[name].float(),reduction="none")
        loss[name]=masked(val,b[name+"_mask"])
    loss["keypoints"]=masked((out["keypoints"].float()-b["keypoints"]).abs().mean(-1),b["keypoint_mask"])
    geom=ratios.sum()*0
    for small,large in (("bore_diameter","outer_diameter"),("inner_diameter","outer_diameter"),("hole_diameter","pitch_circle_diameter")):
        if small in RATIO_NAMES and large in RATIO_NAMES:
            i,j=RATIO_NAMES.index(small),RATIO_NAMES.index(large)
            geom=geom+masked(F.relu(ratios[:,i]-ratios[:,j]),b["ratio_mask"][:,i]*b["ratio_mask"][:,j])
    loss["geometry"]=geom
    w={**DEFAULT_WEIGHTS,**(weights or {})}
    total=sum(w[k]*v for k,v in loss.items())
    return total,loss

