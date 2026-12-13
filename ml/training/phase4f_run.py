"""Manual Phase 4F training, reporting and epoch-level recovery."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

from ml.training.phase4f import (ROOT, TRAIN_CLASSES, CLASSES, SEMANTICS, REGISTRY_VERSION,
    HybridDataset, cache_index, initialize, loss, optimizer, macro_f1, MultiTaskModel)
from ml.training.checkpoint import atomic_save


def sampling_report(ds, sequence, batch_size):
    draws = Counter(i for i,v in sequence)
    cells = Counter(f"{ds.rows[i][0]}/{ds.rows[i][2]['category']}" for i,v in sequence)
    return dict(samples=len(sequence), batches=math.ceil(len(sequence)/batch_size),
                unique_objects=len(draws), max_object_draws=max(draws.values(),default=0),
                repeated_draws=len(sequence)-len(draws), distribution=dict(cells))


class Metrics:
    def __init__(self):
        self.conf = {d:torch.zeros((4,4),dtype=torch.int64) for d in ("real","synthetic")}
        self.sums = Counter()
        self.den = Counter()
        self.samples = self.batches = 0

    @torch.no_grad()
    def update(self, out, b, parts):
        self.samples += len(b["category"])
        self.batches += 1
        for key,value in parts.items():
            count = int(b["engineering"].sum()) if key=="engineering" else (
                int((b["object_weight"]>0).sum()) if key=="object" else len(b["category"]))
            self.sums[key] += float(value)*count
            self.den[key] += count
        pred = out["category"].argmax(1)
        for domain in self.conf:
            valid = b["real"] if domain=="real" else ~b["real"]
            ids = b["category"][valid]*4+pred[valid]
            self.conf[domain] += torch.bincount(ids,minlength=16).reshape(4,4).cpu()
        eng = b["engineering"]
        if eng.any():
            ids = torch.arange(len(pred),device=pred.device)[eng]
            cat = b["engineering_category"][eng]
            for name,mask_name in (("ratios","ratio_mask"),("counts","count_mask")):
                target = b[name][eng]
                mask = b[mask_name][eng]
                estimate = out[name][ids,cat].float()
                error = (estimate-target).abs() if name=="ratios" else (estimate.argmax(-1)==target).float()
                self.sums[name] += float((error*mask).sum())
                self.den[name] += int(mask.sum())
            logits = F.interpolate(out["object"][eng].float(),size=b["object_mask"].shape[-2:],mode="bilinear",align_corners=False)[:,0]>0
            truth = b["object_mask"][eng]>0
            iou = (logits & truth).sum((1,2))/(logits | truth).sum((1,2)).clamp_min(1)
            self.sums["iou"] += float(iou.sum())
            self.den["iou"] += len(iou)

    def result(self):
        result = dict(samples=self.samples,batches=self.batches)
        components = {k:self.sums[k]/self.den[k] for k in ("category","engineering","object") if self.den[k]}
        result.update(loss=sum(components.values()),loss_components=components)
        for domain,c in self.conf.items():
            result[domain] = dict(samples=int(c.sum()),accuracy=float(c.diag().sum()/c.sum()) if c.sum() else None,
                macro_f1=macro_f1(c) if c.sum() else None,
                recall={name:float(c[i,i]/c[i].sum()) if c[i].sum() else None for i,name in enumerate(TRAIN_CLASSES)},
                confusion=c.tolist())
        result["engineering"] = {label:self.sums[k]/self.den[k] if self.den[k] else None
            for k,label in (("ratios","ratio_mae"),("counts","count_accuracy"),("iou","object_iou"))}
        result["engineering"]["target_counts"] = dict(self.den)
        return result


def safe_step(total, model, opt, scaler):
    if not torch.isfinite(total):
        raise FloatingPointError("Non-finite loss; optimizer step refused")
    scaler.scale(total).backward()
    scaler.unscale_(opt)
    norm = nn.utils.clip_grad_norm_(model.parameters(),5.)
    if not torch.isfinite(norm):
        opt.zero_grad(set_to_none=True)
        raise FloatingPointError("Non-finite gradient; optimizer step refused")
    scaler.step(opt)
    scaler.update()


def memory(dev):
    if dev.type!="cuda": return dict(allocated_mib=None,reserved_mib=None)
    return dict(allocated_mib=torch.cuda.max_memory_allocated(dev)/2**20,
                reserved_mib=torch.cuda.max_memory_reserved(dev)/2**20)


def metric_line(m):
    def fmt(v): return "n/a" if v is None else f"{v:.3f}"
    domains = " | ".join(f"{d} acc {fmt(m[d]['accuracy'])} F1 {fmt(m[d]['macro_f1'])} "
        +"recall "+"/".join(fmt(v) for v in m[d]["recall"].values()) for d in ("real","synthetic"))
    eng = " ".join(f"{k} {fmt(v)}" for k,v in m["engineering"].items() if k!="target_counts")
    return f"loss {m['loss']:.4f} | {domains} | {eng}"


def run_pass(model, dl, dev, amp, dtype, opt=None, scaler=None, description="", progress=True):
    model.train(opt is not None)
    metrics = Metrics()
    with tqdm(total=len(dl),desc=description,disable=not progress,unit="batch",dynamic_ncols=True) as bar:
        for raw in dl:
            b = {k:v.to(dev,non_blocking=dev.type=="cuda") for k,v in raw.items()}
            if opt is not None: opt.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(opt is not None),torch.autocast(dev.type,dtype=dtype,enabled=amp):
                out = model(b["full"],b["crop"],b["evidence"])
                total,parts = loss(out,b)
            if not torch.isfinite(total) or any(not torch.isfinite(v) for v in parts.values()):
                raise FloatingPointError("Non-finite loss; checkpoint publication refused")
            if opt is not None: safe_step(total,model,opt,scaler)
            metrics.update(out,b,parts)
            bar.update()
            bar.set_postfix(loss=f"{float(total.detach()):.4f}",samples=metrics.samples,
                            peak_MiB=str(memory(dev)))
    return metrics.result()


def rng_state():
    return dict(torch=torch.get_rng_state(),python=random.getstate(),numpy=np.random.get_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng(state):
    torch.set_rng_state(state["torch"])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    if state["cuda"] is not None and torch.cuda.is_available(): torch.cuda.set_rng_state_all(state["cuda"])


def release_hashes():
    # Existing frozen reader validates these four manifests; no test-set reads needed.
    return {f"{d}-{s}":hashlib.sha256((ROOT/f"ml/datasets/phase4d/{d}-{s}.jsonl").read_bytes()).hexdigest()
            for d in ("real","synthetic") for s in ("train","validation")}


def checkpoint(model,opt,scaler,cfg,state,hashes):
    return dict(format="phase4f.2",model=model.state_dict(),optimizer=opt.state_dict(),
        scaler=scaler.state_dict(),config=dict(cfg),classes=TRAIN_CLASSES,expert_classes=CLASSES,
        semantics=SEMANTICS,registry_version=REGISTRY_VERSION,rng=rng_state(),release_hashes=hashes,**state)


def restore(ck,cfg,dev,hashes):
    if (ck.get("format")!="phase4f.2" or tuple(ck["classes"])!=TRAIN_CLASSES
            or tuple(ck["expert_classes"])!=CLASSES or tuple(ck["semantics"])!=SEMANTICS
            or ck["registry_version"]!=REGISTRY_VERSION or ck["release_hashes"]!=hashes):
        raise ValueError("Resume checkpoint vocabulary/release mismatch")
    allowed = {"batch_size","workers","epochs"}
    if any(cfg.get(k)!=ck["config"].get(k) for k in set(cfg)|set(ck["config"]) if k not in allowed):
        raise ValueError("Resume configuration mismatch; only batch size, workers and total epochs may differ")
    model = MultiTaskModel(cfg)
    model.category = nn.Linear(model.category.in_features,4)
    model.load_state_dict(ck["model"],strict=True)
    model.to(dev)
    opt = optimizer(model,cfg)
    opt.load_state_dict(ck["optimizer"])
    scaler = make_scaler(cfg,dev)[2]
    scaler.load_state_dict(ck["scaler"])
    restore_rng(ck["rng"])
    return model,opt,scaler,{k:ck[k] for k in ("epoch","best","best_epoch","stale","history")}


def make_scaler(cfg,dev):
    amp = bool(cfg["mixed_precision"] and dev.type=="cuda")
    dtype = torch.bfloat16 if dev.type=="cuda" and torch.cuda.is_bf16_supported() else torch.float16
    return amp,dtype,torch.amp.GradScaler("cuda",enabled=amp and dtype==torch.float16)


def atomic_text(path,text):
    tmp = path.with_suffix(path.suffix+".partial")
    tmp.write_text(text,encoding="utf-8")
    tmp.replace(path)


def flatten(row,prefix=""):
    result = {}
    for key,value in row.items():
        name = prefix+key
        if isinstance(value,dict): result.update(flatten(value,name+"."))
        else: result[name] = json.dumps(value) if isinstance(value,list) else value
    return result


def write_metrics(dest,history):
    atomic_text(dest/"training_history.json",json.dumps(history,indent=2,allow_nan=False))
    rows = [flatten(r) for r in history]
    buf = io.StringIO()
    writer = csv.DictWriter(buf,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    writer.writeheader(); writer.writerows(rows)
    atomic_text(dest/"training_history.csv",buf.getvalue())


def publish(dest,saved,improved):
    # last.pt is authoritative; on resume it repairs derived files after interrupted publication.
    atomic_save(saved,dest/"last.pt")
    if improved: atomic_save(saved,dest/"best.pt")
    write_metrics(dest,saved["history"])


def advance(state,epoch,score):
    if not math.isfinite(score): raise FloatingPointError("Invalid real validation F1")
    improved = score>state["best"]
    state.update(epoch=epoch,best=score if improved else state["best"],
        best_epoch=epoch+1 if improved else state["best_epoch"],stale=0 if improved else state["stale"]+1)
    return improved


def repair_publication(dest,ck):
    if ck["best_epoch"]==ck["epoch"]+1 and ck["epoch"]>=0:
        atomic_save(ck,dest/"best.pt")
    write_metrics(dest,ck["history"])


def validation_sequence(ds):
    return [(i,v) for i,(domain,ci,row) in enumerate(ds.rows)
            for v in (range(8) if domain=="synthetic" else (0,))]


def loader(ds,seq,cfg,dev,epoch):
    return DataLoader(ds,batch_size=cfg["batch_size"],sampler=seq,num_workers=cfg["workers"],
        pin_memory=dev.type=="cuda",generator=torch.Generator().manual_seed(cfg["seed"]+epoch))


def summarize(dest):
    ck = torch.load(dest/"last.pt",map_location="cpu",weights_only=False)
    if ck.get("format")!="phase4f.2": raise ValueError("Expected Phase 4F.2 checkpoint")
    info = {k:ck[k] for k in ("epoch","best_epoch","best","stale")}
    info["completed_epochs"] = info.pop("epoch")+1
    info["latest"] = ck["history"][-1] if ck["history"] else None
    print(json.dumps(info,indent=2,allow_nan=False))
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",default="configs/training/phase4f.yaml")
    p.add_argument("--epochs",type=int,help="Total epoch limit, including completed epochs")
    p.add_argument("--batch-size",type=int,help="Override batch size, including on resume after OOM")
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--device",default="cuda")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--resume",action="store_true",help="Continue output-dir/last.pt from the completed epoch")
    mode.add_argument("--results",action="store_true",help="Read checkpoint metrics only; no dataset inference")
    args = p.parse_args()
    dest = args.output_dir.resolve()
    if args.results: return summarize(dest)
    cfg = yaml.safe_load(Path(args.config).read_text())
    for key in ("epochs","batch_size"):
        if getattr(args,key) is not None: cfg[key] = getattr(args,key)
    if not 1<=cfg["epochs"]<=40 or cfg["batch_size"]<1 or cfg["workers"]<0:
        p.error("Require total epochs 1..40, positive batch size and workers >=0")
    if any(dest.is_relative_to(ROOT/"ml/checkpoints"/name) for name in ("phase2","phase2b-lite","phase4b-hybrid")):
        p.error("Legacy checkpoint destinations are protected")
    dev = torch.device(args.device)
    if dev.type!="cuda" or not torch.cuda.is_available(): p.error("Manual training requires CUDA")
    torch.cuda.set_device(dev)
    torch.set_num_threads(2)
    from filelock import FileLock
    dest.mkdir(parents=True,exist_ok=True)
    with FileLock(dest/".training.lock",timeout=0):
        if not args.resume and any((dest/n).exists() for n in ("last.pt","best.pt")):
            p.error("Existing checkpoint: use --resume or a fresh directory")
        if args.resume and not (dest/"last.pt").exists(): p.error("No last.pt to resume")
        torch.manual_seed(cfg["seed"]); random.seed(cfg["seed"]); np.random.seed(cfg["seed"])
        cache = cache_index()
        train = HybridDataset(cfg=cfg,cache=cache)
        val = HybridDataset("validation",cfg,cache)
        hashes = release_hashes()
        amp,dtype,scaler = make_scaler(cfg,dev)
        if args.resume:
            ck = torch.load(dest/"last.pt",map_location="cpu",weights_only=False)
            model,opt,scaler,state = restore(ck,cfg,dev,hashes)
            repair_publication(dest,ck)
            del ck
        else:
            model = initialize(cfg).to(dev)
            opt = optimizer(model,cfg)
            state = dict(epoch=-1,best=-1.,best_epoch=0,stale=0,history=[])
            # A failure during the first epoch can still recover its valid initialization.
            publish(dest,checkpoint(model,opt,scaler,cfg,state,hashes),False)
        if state["epoch"]+1>=cfg["epochs"] or state["stale"]>=cfg["patience"]:
            print("Training already complete; no epochs run.",flush=True)
            return
        start = time.monotonic()
        done = 0
        try:
            for epoch in range(state["epoch"]+1,cfg["epochs"]):
                tick = time.monotonic()
                seq = train.sequence(epoch)
                sampling = sampling_report(train,seq,cfg["batch_size"])
                print(f"Epoch {epoch+1}/{cfg['epochs']} sampling: {json.dumps(sampling)}",flush=True)
                previous = state["history"]
                eta = (sum(r["duration_s"] for r in previous)/len(previous)*(cfg["epochs"]-epoch)/60) if previous else None
                print(f"Best epoch {state['best_epoch']} | early {state['stale']}/{cfg['patience']} | "
                      + (f"estimated remaining {eta:.1f} min" if eta is not None else "remaining: estimating"),flush=True)
                torch.cuda.reset_peak_memory_stats(dev)
                tr = run_pass(model,loader(train,seq,cfg,dev,epoch),dev,amp,dtype,opt,scaler,
                              f"Epoch {epoch+1}/{cfg['epochs']} train")
                print("Train "+metric_line(tr),flush=True)
                va = run_pass(model,loader(val,validation_sequence(val),cfg,dev,epoch),dev,amp,dtype,
                              description=f"Epoch {epoch+1}/{cfg['epochs']} validation")
                score = va["real"]["macro_f1"]
                if score is None or not math.isfinite(score): raise FloatingPointError("Invalid real validation F1")
                improved = advance(state,epoch,score)
                state["history"].append(dict(epoch=epoch+1,train=tr,validation=va,sampling=sampling,
                    duration_s=time.monotonic()-tick,peak_cuda=memory(dev),batch_size=cfg["batch_size"],
                    best_epoch=state["best_epoch"],early_stopping_counter=state["stale"],best_checkpoint=improved))
                publish(dest,checkpoint(model,opt,scaler,cfg,state,hashes),improved)
                done += 1
                eta = (time.monotonic()-start)/done*(cfg["epochs"]-epoch-1)
                print(f"Validation {metric_line(va)} | peak CUDA {memory(dev)} | best epoch {state['best_epoch']} "
                    f"early {state['stale']}/{cfg['patience']} | estimated remaining {eta/60:.1f} min",flush=True)
                if state["stale"]>=cfg["patience"]: break
        except (FloatingPointError,torch.cuda.OutOfMemoryError,KeyboardInterrupt) as exc:
            print(f"Stopped safely: {type(exc).__name__}: {exc}. Last committed checkpoint preserved at {dest/'last.pt'}. "
                  f"Peak CUDA {memory(dev)}. Resume restarts the incomplete epoch; for OOM add --batch-size 4.",flush=True)
            raise SystemExit(130 if isinstance(exc,KeyboardInterrupt) else 1)


if __name__=="__main__": main()
