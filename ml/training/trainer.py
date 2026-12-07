"""Bounded GPU training using rotating views of each training component."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time
import numpy as np
import psutil
import torch
from torch.utils.data import DataLoader
import yaml
from ml.datasets.loader import CLASSES,SEMANTICS
from ml.models.parameter_registry import REGISTRY_VERSION,release_fingerprint
from ml.models.multitask import MultiTaskModel
from ml.models.losses import multitask_loss
from ml.training.checkpoint import atomic_save

ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/"benchmarks/results/phase2"

def write(name,data):
    REPORT.mkdir(parents=True,exist_ok=True)
    path=REPORT/name
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
    os.replace(tmp,path)

def indices(ds,epoch,views,seed):
    rng=random.Random(seed)
    seq=[]
    for i in range(len(ds)//8):
        perm=list(range(8))
        rng.shuffle(perm)
        seq.extend(i*8+perm[(epoch*views+j)%8] for j in range(views))
    random.Random(seed+epoch).shuffle(seq)
    return seq

def loader(ds,seq,batch,workers):
    return DataLoader(ds,batch_size=batch,sampler=seq,num_workers=workers,pin_memory=True)

def run_epoch(model,dl,dev,amp,opt=None,limit=None):
    model.train(opt is not None)
    if opt is not None and not next(model.encoder.parameters()).requires_grad: model.encoder.eval()
    sums={}
    n=0
    scores=[]
    labels=[]
    for raw in dl:
        if limit and n and time.monotonic()>limit: break
        b={k:v.to(dev,non_blocking=True) for k,v in raw.items() if isinstance(v,torch.Tensor)}
        with torch.set_grad_enabled(opt is not None),torch.autocast(dev.type,dtype=torch.bfloat16,enabled=amp):
            out=model(b["full"],b["crop"],b["evidence"])
            total,parts=multitask_loss(out,b)
        if not torch.isfinite(total): raise ValueError(f"Nonfinite loss {parts}")
        if opt is not None:
            opt.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():
            prob=out["category"].float().softmax(1)
            scores.extend(prob.cpu().tolist())
            labels.extend(b["category"].cpu().tolist())
            truth=b["object_mask"].reshape(len(prob),1,*b["object_mask"].shape[-2:]).float()
            pred=torch.nn.functional.interpolate(out["object"].float(),truth.shape[-2:],mode="bilinear",align_corners=False)>0
            truth=truth.bool()
            iou=((pred&truth).flatten(1).sum(1)/(pred|truth).flatten(1).sum(1).clamp_min(1)).mean()
            rows=torch.arange(len(prob),device=dev)
            err=(out["ratios"][rows,prob.argmax(1)].float()-b["ratios"]).abs()
            mask=b["ratio_mask"]
            mae=(err*mask).sum()/mask.sum().clamp_min(1)
            for key,val in dict(**parts,loss=total,object_iou=iou,ratio_mae=mae).items():
                sums[key]=sums.get(key,0.)+float(val.detach())*len(prob)
            n+=len(prob)
    metrics={k:v/n for k,v in sums.items()}
    p=np.asarray(scores)
    y=np.asarray(labels)
    metrics.update(accuracy=float((p.argmax(1)==y).mean()),images=n)
    threshold=.5
    if opt is None:
        best=-1
        for t in np.linspace(.15,.95,33):
            reject=(p.argmax(1)==6)|(1-p[:,:6].max(1)>=t)
            f1=2*np.sum(reject&(y==6))/max(1,reject.sum()+(y==6).sum())
            if f1>=best: best,threshold=f1,float(t)
    return metrics,threshold

def main():
    from ml.datasets.torch_adapter import TorchComponentDataset
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",default="configs/training/baseline.yaml")
    parser.add_argument("--time-limit",type=float,default=3600)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"ml/checkpoints")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--smoke-test",action="store_true")
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--mixed-precision",action=argparse.BooleanOptionalAction,default=None)
    for key in ["batch-size","epochs","workers","seed","views-per-epoch"]: parser.add_argument("--"+key,type=int)
    args=parser.parse_args()
    cfg=yaml.safe_load(Path(args.config).read_text())
    for k in ["batch_size","epochs","workers","seed","mixed_precision","views_per_epoch"]:
        if getattr(args,k) is not None: cfg[k]=getattr(args,k)
    seed=cfg["seed"]
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(2)
    dev=torch.device(args.device)
    if dev.type!="cuda" and not args.smoke_test: raise ValueError("Full training requires CUDA")
    if dev.type=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    amp=bool(cfg["mixed_precision"] and dev.type=="cuda" and torch.cuda.is_bf16_supported())
    train=TorchComponentDataset("train",resolution=cfg["resolution"],augment=not args.smoke_test,seed=seed)
    val=TorchComponentDataset("validation",resolution=cfg["resolution"])
    model=MultiTaskModel(cfg,pretrained=not args.resume).to(dev)
    other=[p for name,p in model.named_parameters() if not name.startswith("encoder.")]
    opt=torch.optim.AdamW([{"params":model.encoder.parameters(),"lr":cfg["backbone_lr"]},{"params":other,"lr":cfg["head_lr"]}],weight_decay=cfg["weight_decay"])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg["epochs"],eta_min=1e-6)
    if args.smoke_test:
        picks=[next(i for i,m in enumerate(train.base.index) if m["category"]==cat)*8+6 for cat in CLASSES]
        batch=next(iter(loader(train,picks,7,0)))
        vals=[]
        for _ in range(24):
            metrics,_=run_epoch(model,[batch],dev,amp,opt)
            vals.append(metrics["loss"])
        write("smoke_test.json",dict(losses=vals,device=str(dev),bf16=amp,passed=vals[-1]<vals[0]*.9))
        print("tiny batch loss",vals[0],vals[-1],flush=True)
        if vals[-1]>=vals[0]*.9: raise RuntimeError("Tiny-batch overfit failed")
        return
    digest=release_fingerprint()
    start_epoch=0
    step=0
    history=[]
    best=-float("inf")
    stale=0
    dest=args.output_dir
    if args.resume:
        ck=torch.load(dest/"last.pt",map_location="cpu",weights_only=False)
        if ck["release_fingerprint"]!=digest: raise ValueError("Release mismatch")
        model.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"]);scheduler.load_state_dict(ck["scheduler"])
        start_epoch=ck["epoch"]+1;step=ck["global_step"];history=ck["history"];best=ck["best"];stale=ck["stale"]
        torch.set_rng_state(ck["rng"]);random.setstate(ck["python_rng"]);np.random.set_state(ck["numpy_rng"])
        torch.cuda.set_rng_state(ck["cuda_rng"])
    start=time.monotonic()
    resources=[]
    for epoch in range(start_epoch,cfg["epochs"]):
        if time.monotonic()-start>=args.time_limit: break
        tick=time.monotonic()
        model.encoder.requires_grad_(epoch>0)
        seq=indices(train,epoch,cfg["views_per_epoch"],seed)
        while True:
            try:
                tr,_=run_epoch(model,loader(train,seq,cfg["batch_size"],cfg["workers"]),dev,amp,opt,start+args.time_limit)
                break
            except torch.OutOfMemoryError:
                if cfg["batch_size"]<=1: raise
                cfg["batch_size"]//=2
                print("OOM: reducing batch size to",cfg["batch_size"],"and retrying epoch",flush=True)
                opt.zero_grad(set_to_none=True);torch.cuda.empty_cache()
        va,threshold=run_epoch(model,loader(val,indices(val,0,2,seed+7),cfg["batch_size"],cfg["workers"]),dev,amp)
        step+=math.ceil(tr["images"]/cfg["batch_size"])
        duration=time.monotonic()-tick
        history.append(dict(epoch=epoch+1,global_step=step,train=tr,validation=va,duration_s=duration))
        score=va["accuracy"]+.6*va["object_iou"]-.7*va["ratio_mae"]
        improved=score>best
        best=max(score,best);stale=0 if improved else stale+1
        scheduler.step()
        base=dict(config=cfg,model=model.state_dict(),classes=CLASSES,semantics=SEMANTICS,registry_version=REGISTRY_VERSION,
                  release_fingerprint=digest,threshold=threshold,epoch=epoch,global_step=step,validation=va,normalization="ImageNet RGB, Phase 1 dimensionless ratios")
        saved=dict(**base,optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),scaler=None,history=history,
                   rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),best=best,stale=stale)
        atomic_save(saved,dest/"last.pt")
        if improved: atomic_save(saved,dest/"best.pt");atomic_save(base,dest/"inference.pt")
        try: gpu=subprocess.check_output(["nvidia-smi","--query-gpu=utilization.gpu,memory.used","--format=csv,noheader,nounits"],text=True).strip()
        except OSError: gpu=None
        resources.append(dict(epoch=epoch+1,duration_s=duration,images_per_second=(len(seq)+va["images"])/duration,
                              gpu_util_percent_and_used_mib=gpu,peak_allocated=torch.cuda.max_memory_allocated(),
                              peak_reserved=torch.cuda.max_memory_reserved(),rss=psutil.Process().memory_info().rss))
        write("training_history.json",history);write("resource_usage.json",resources)
        print(epoch+1,"val",va["accuracy"],va["object_iou"],va["ratio_mae"],"s",duration,flush=True)
        if stale>=cfg["patience"]: break

