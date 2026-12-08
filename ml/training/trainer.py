"""GPU training using rotating views of each training component."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import threading
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml
from ml.datasets.loader import CLASSES, SEMANTICS
from ml.models.parameter_registry import REGISTRY_VERSION, RATIO_NAMES, release_fingerprint
from ml.models.multitask import MultiTaskModel
from ml.models.losses import multitask_loss
from ml.training.checkpoint import atomic_save
ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "ml/checkpoints"
VALIDATION_BATCH_SIZE = 16


def write_history(dest, history):
    path = dest / "training_history.json"
    tmp = path.with_suffix(".json.partial")
    tmp.write_text(json.dumps(history, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)
    rows = []
    for entry in history:
        row = {key: value for key, value in entry.items() if key not in ("train", "validation")}
        for split in ("train", "validation"):
            row.update({f"{split}_{key}": value for key, value in entry[split].items()})
        rows.append(row)
    path = dest / "training_history.csv"
    tmp = path.with_suffix(".csv.partial")
    with tmp.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)

def indices(ds,epoch,views,seed):
    rng=random.Random(seed)
    seq=[]
    for i in range(len(ds)//8):
        perm=list(range(8))
        rng.shuffle(perm)
        seq.extend(i*8+perm[(epoch*views+j)%8] for j in range(views))
    random.Random(seed+epoch).shuffle(seq)
    return seq

def loader(ds, seq, batch, workers, dev, seed):
    return DataLoader(ds, batch_size=batch, sampler=seq, num_workers=workers,
                      pin_memory=dev.type == "cuda", persistent_workers=workers > 0,
                      generator=torch.Generator().manual_seed(seed))

def run_epoch(model, dl, dev, amp, opt=None, progress=None, stop=None, cfg=None):
    model.train(opt is not None)
    if opt is not None and not next(model.encoder.parameters()).requires_grad: model.encoder.eval()
    sums={}
    n=0
    scores=[]
    labels=[]
    correct = labeled = 0
    physical_error = physical_returned = physical_eligible = 0.
    task_views = {}
    balanced = bool(cfg and cfg.get("phase2b"))
    classes = len(SEMANTICS)
    confusion = np.zeros((classes,classes),dtype=np.int64) if balanced and opt is None else None
    dim_error = dim_count = counts_correct = counts_total = 0.
    for raw in dl:
        if stop is not None and stop():
            raise KeyboardInterrupt
        b={k:v.to(dev,non_blocking=dev.type=="cuda") for k,v in raw.items() if isinstance(v,torch.Tensor)}
        if dev.type == "cuda":
            for key in ("full", "crop"):
                b[key] = b[key].contiguous(memory_format=torch.channels_last)
        if opt is not None:
            opt.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(opt is not None),torch.autocast(dev.type,dtype=torch.bfloat16,enabled=amp):
            out=model(b["full"],b["crop"],b["evidence"])
            total,parts=multitask_loss(out,b,cfg.get("loss_weights") if cfg else None,balanced=balanced)
        if not torch.isfinite(total): raise ValueError(f"Nonfinite loss {parts}")
        if opt is not None:
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():
            prob=out["category"].float().softmax(1)
            if opt is None:
                scores.extend(prob.cpu().tolist())
                labels.extend(b["category"].cpu().tolist())
            predicted = prob.argmax(1)
            truth=b["object_mask"].reshape(len(prob),1,*b["object_mask"].shape[-2:]).float()
            pred=torch.nn.functional.interpolate(out["object"].float(),truth.shape[-2:],mode="bilinear",align_corners=False)>0
            truth=truth.bool()
            iou=((pred&truth).flatten(1).sum(1)/(pred|truth).flatten(1).sum(1).clamp_min(1)).mean()
            rows=torch.arange(len(prob),device=dev)
            err=(out["ratios"][rows,predicted].float()-b["ratios"]).abs()
            mask=b["ratio_mask"]
            mae=(err*mask).sum()/mask.sum().clamp_min(1)
            batch_metrics = dict(**parts, loss=total, object_iou=iou, ratio_mae=mae)
            if balanced:
                count_mask=b["count_mask"]
                matched=(out["counts"][rows,predicted].argmax(-1)==b["counts"])*(predicted==b["category"])[:,None]
                dim_error_batch,dim_count_batch,correct_batch,total_batch = torch.stack(
                    ((err*mask).sum(),mask.sum(),(matched*count_mask).sum(),count_mask.sum())).cpu().tolist()
                dim_error += dim_error_batch
                dim_count += dim_count_batch
                counts_correct += correct_batch
                counts_total += total_batch
            if cfg and cfg.get("phase4b"):
                valid_views = {"category": raw["category"]>=0, "subtype": raw["subtype"]>=0,
                               "semantic": (raw["semantic"]!=255).flatten(1).any(1)}
                for key in ("ratio_mask","count_mask","presence_mask","visibility_mask","keypoint_mask"):
                    valid_views[key] = raw[key].bool().any(1)
                for task, valid_views_for_task in valid_views.items():
                    task_views[task] = task_views.get(task, 0) + int(valid_views_for_task.sum())
                task_views["object"] = n + len(prob)
                ref = RATIO_NAMES.index("reference_chord_ratio")
                ratios = out["ratios"][rows,predicted].float()
                valid = mask.bool() & (b["chord_mm"]>0)[:,None] & mask[:,ref,None].bool()
                valid[:,ref] = False
                returned = valid & (predicted==b["category"])[:,None] & (ratios[:,ref,None]>.0001)
                scale = b["chord_mm"] / ratios[:,ref].clamp_min(.0001)
                error = (ratios*scale[:,None] - b["ratios"]*b["target_extent_mm"][:,None]).abs()
                physical_error += float(error[returned].sum())
                physical_returned += int(returned.sum())
                physical_eligible += int(valid.sum())
            if confusion is not None:
                semantic_pred = out["semantic"].argmax(1).to(torch.uint8).cpu().numpy()
                semantic_pred = semantic_pred.repeat(2,axis=1).repeat(2,axis=2)
                pairs = raw["semantic"].numpy()*classes+semantic_pred
                confusion += np.bincount(pairs.ravel(),minlength=classes**2).reshape(classes,classes)
            labeled += int((raw["category"] >= 0).sum())
            batch_correct = (predicted == b["category"]).sum()
            values = torch.stack((*batch_metrics.values(), batch_correct)).cpu().tolist()
            correct += int(values[-1])
            for key, value in zip(batch_metrics, values[:-1]):
                sums[key] = sums.get(key, 0.) + value * len(prob)
            n+=len(prob)
        if progress is not None:
            running = dict(loss=sums["loss"]/n, accuracy=correct/max(1,labeled),
                           object_iou=sums["object_iou"]/n, ratio_mae=sums["ratio_mae"]/n)
            if balanced:
                running.update(ratio_mae=dim_error/max(1,dim_count),count_accuracy=counts_correct/max(1,counts_total))
            if confusion is not None:
                running["semantic_miou"] = foreground_miou(confusion)
            progress(running,n)
        if stop is not None and stop():
            raise KeyboardInterrupt
    metrics={k:v/n for k,v in sums.items()}
    metrics.update(accuracy=correct/max(1,labeled),images=n)
    if balanced:
        metrics.update(ratio_mae=dim_error/max(1,dim_count),count_accuracy=counts_correct/max(1,counts_total))
    if confusion is not None:
        metrics["semantic_miou"] = foreground_miou(confusion)
    if task_views:
        metrics.update(supervised_views=task_views, manual_physical_slots=int(physical_eligible),
                       manual_physical_mae_mm=physical_error/physical_returned if physical_returned else None,
                       manual_physical_coverage=physical_returned/physical_eligible if physical_eligible else None)
    threshold=.5
    if opt is None:
        p=np.asarray(scores)
        y=np.asarray(labels)
        best=-1
        for t in np.linspace(.15,.95,33):
            reject=(p.argmax(1)==6)|(1-p[:,:6].max(1)>=t)
            f1=2*np.sum(reject&(y==6))/max(1,reject.sum()+(y==6).sum())
            if f1>=best: best,threshold=f1,float(t)
        if cfg and cfg.get("phase4b"):
            matrix=np.bincount(y*len(CLASSES)+p.argmax(1),minlength=len(CLASSES)**2).reshape(len(CLASSES),-1)
            present=matrix.sum(1)>0
            metrics.update(macro_f1=float((2*matrix.diagonal()/(matrix.sum(1)+matrix.sum(0)).clip(1))[present].mean()),
                           recall=dict(zip(CLASSES,(matrix.diagonal()/matrix.sum(1).clip(1)).tolist())),
                           unknown_rejection_f1=float(best))
    return metrics,threshold

def foreground_miou(confusion):
    diagonal=confusion.diagonal()[1:]
    union=confusion.sum(0)[1:]+confusion.sum(1)[1:]-diagonal
    present=union>0
    return float(np.mean(diagonal[present]/union[present])) if present.any() else 0.


def make_training(cfg, dev, ck=None, initial=None):
    model = MultiTaskModel(cfg, pretrained=ck is None and initial is None).to(dev)
    if dev.type == "cuda":
        model.to(memory_format=torch.channels_last)
    heads = [p for name, p in model.named_parameters() if not name.startswith("encoder.")]
    opt = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": cfg["backbone_lr"]},
        {"params": heads, "lr": cfg["head_lr"]},
    ], weight_decay=cfg["weight_decay"], fused=dev.type == "cuda")
    if initial is not None:
        model.load_state_dict(initial)
    if ck is not None:
        model.load_state_dict(ck["model"])
        # AdamW's fused step expects its per-parameter counters on the GPU.
        groups = [dict(saved, fused=group["fused"], foreach=group["foreach"])
                  for saved, group in zip(ck["optimizer"]["param_groups"], opt.param_groups, strict=True)]
        opt.load_state_dict(dict(ck["optimizer"], param_groups=groups))
        if dev.type == "cuda":
            for parameter, state in opt.state.items():
                if parameter.ndim == 4:
                    for key in ("exp_avg", "exp_avg_sq"):
                        state[key] = torch.empty_like(parameter).copy_(state[key])
    return model, opt


def benchmark(cfg, train, val, dev, amp, ck, batch_size, worker_count):
    epoch = ck["epoch"] + 1
    seq = [(epoch, idx) for idx in indices(train, epoch, cfg["views_per_epoch"], cfg["seed"])]
    confirmation = batch_size is not None and worker_count is not None
    # Warm up on 64 images, then time an identical view sequence for each pair.
    size = 576 if confirmation else 192
    val_seq = indices(val, 0, 2, cfg["seed"] + 7)
    for workers in (0, 2, 4, 8) if worker_count is None else (worker_count,):
        for batch in (16, 32, 64) if batch_size is None else (batch_size,):
            if 64 % batch:
                raise ValueError("Benchmark batch size must divide the 64-image warmup")
            dl = loader(train, seq[:size], batch, workers, dev, cfg["seed"])
            batches = model = opt = None
            try:
                model, opt = make_training(cfg, dev, ck)
                torch.set_rng_state(ck["rng"])
                torch.cuda.set_rng_state(ck["cuda_rng"], dev)
                torch.cuda.reset_peak_memory_stats(dev)
                batches = iter(dl)
                for _ in range(64 // batch):
                    run_epoch(model, [next(batches)], dev, amp, opt)
                torch.cuda.synchronize(dev)
                start = time.perf_counter()
                metrics, _ = run_epoch(model, batches, dev, amp, opt)
                torch.cuda.synchronize(dev)
                elapsed = time.perf_counter() - start
                print(f"batch={batch} workers={workers}: {metrics['images']/elapsed:.1f} img/s, "
                      f"{torch.cuda.max_memory_reserved(dev)/2**20:.0f} MiB peak reserved, "
                      f"loss={metrics['loss']:.3f}, acc={metrics['accuracy']:.3f}, "
                      f"IoU={metrics['object_iou']:.3f}, MAE={metrics['ratio_mae']:.3f}", flush=True)
                if confirmation:
                    val_dl = loader(val, val_seq, VALIDATION_BATCH_SIZE, 0, dev, cfg["seed"] + 7)
                    validation, _ = run_epoch(model, val_dl, dev, amp)
                    print(f"validation: {metric_line(validation)}, score={validation_score(validation):.5f}", flush=True)
            except (RuntimeError, ValueError, OSError) as exc:
                if confirmation:
                    raise
                print(f"batch={batch} workers={workers}: {exc}", flush=True)
            finally:
                del dl, batches, model, opt
                torch.cuda.empty_cache()



def restore_schedule(opt, target, ck=None):
    if ck is None:
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, target, eta_min=1e-6)
    if target == ck["config"]["epochs"]:
        state = ck["scheduler"]
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, state["T_max"], eta_min=state["eta_min"])
        scheduler.load_state_dict(state)
        return scheduler

    # Anchor a new cosine segment at the exact LR used for the next optimizer step.
    remaining = max(1, target - (ck["epoch"] + 1))
    for group in opt.param_groups:
        group["initial_lr"] = group["lr"]
    return torch.optim.lr_scheduler.CosineAnnealingLR(opt, remaining, eta_min=ck["scheduler"]["eta_min"])


def hybrid_schedule(opt, cfg, ck):
    warm = cfg["warmup_epochs"]
    def factor(epoch):
        if epoch < warm:
            return (epoch+1)/warm
        progress = (epoch-warm+1)/max(1,cfg["epochs"]-warm)
        return .1 + .45*(1+math.cos(math.pi*min(1,progress)))
    rates = [g["lr"] for g in opt.param_groups]
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    if ck:
        scheduler.load_state_dict(ck["scheduler"])
        for group,rate in zip(opt.param_groups,rates):
            group["lr"] = rate
    return scheduler


def validation_score(metrics):
    if "semantic_miou" in metrics:
        return (1.2*metrics["semantic_miou"] - 2*metrics["ratio_mae"] + .35*metrics["count_accuracy"]
                + .25*metrics["object_iou"] + .2*metrics["accuracy"] - .035*metrics["loss"])
    return (.5 * metrics["accuracy"] + metrics["object_iou"]
            - 2 * metrics["ratio_mae"] - .1 * metrics["loss"])


def find_checkpoint(dest, resume, digest, fallback=True):
    candidates = (dest / "last.pt", dest / "best.pt")
    has_local = any(path.exists() for path in candidates)
    if resume is False:
        if has_local:
            raise ValueError("This output directory already has checkpoints. Resume or choose a new directory.")
        return None, None
    if fallback and not has_local and dest != BASELINE:
        candidates = (BASELINE / "last.pt", BASELINE / "best.pt")
    failed = []
    for path in candidates:
        if not path.exists():
            continue
        try:
            ck = torch.load(path, map_location="cpu", weights_only=False)
            if not {"epoch", "model", "optimizer", "scheduler", "history"} <= ck.keys():
                raise ValueError("Incomplete training checkpoint")
            if (ck["release_fingerprint"] != digest or tuple(ck["classes"]) != CLASSES
                    or tuple(ck["semantics"]) != SEMANTICS or ck["registry_version"] != REGISTRY_VERSION):
                raise ValueError("Checkpoint release or vocabulary mismatch")
            return ck, path
        except Exception as exc:
            failed.append(f"{path}: {exc}")
    if resume or failed:
        raise ValueError("No valid training checkpoint. " + "; ".join(failed))
    return None, None


def keep_best(dest, source, ck, best_epoch):
    path = dest / "best.pt"
    if ck["epoch"] + 1 != best_epoch:
        options = dict.fromkeys((path, source.with_name("best.pt"), BASELINE / "best.pt"))
        for candidate in options:
            if candidate.exists():
                try:
                    best = torch.load(candidate, map_location="cpu", weights_only=False)
                    if best["epoch"] + 1 == best_epoch and best["release_fingerprint"] == ck["release_fingerprint"]:
                        ck = best
                        break
                except Exception:
                    continue
        else:
            raise ValueError(f"Missing best checkpoint from epoch {best_epoch}")
    atomic_save(ck, path)
    keys = ("config", "model", "classes", "semantics", "registry_version", "release_fingerprint",
            "threshold", "epoch", "global_step", "validation", "normalization")
    atomic_save({key: ck[key] for key in keys}, dest / "inference.pt")


class GpuMonitor:
    def __init__(self, dev):
        self.dev = dev
        self.sample = (None, None, None)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.poll, daemon=True)

    def poll(self):
        index = self.dev.index if self.dev.index is not None else torch.cuda.current_device()
        uuid = getattr(torch.cuda.get_device_properties(index), "uuid", None)
        device_id = f"GPU-{uuid}" if uuid else str(index)
        command = ["nvidia-smi", "-i", device_id,
                   "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"]
        while not self.stop.is_set():
            try:
                line = subprocess.check_output(command, text=True, timeout=2, stderr=subprocess.DEVNULL)
                self.sample = tuple(int(value) for value in line.strip().split(","))
            except (OSError, subprocess.SubprocessError, ValueError):
                self.sample = (None, None, None)
            self.stop.wait(2)

    def status(self):
        util, used, total = self.sample
        if used is not None:
            return f"GPU {util}% VRAM {used}/{total}MiB"
        if self.dev.type == "cuda":
            reserved = torch.cuda.memory_reserved(self.dev) // 2**20
            return f"GPU n/a VRAM {reserved}MiB reserved"
        return "CPU"

    def __enter__(self):
        if self.dev.type == "cuda":
            self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        if self.thread.is_alive():
            self.thread.join()


def metric_line(metrics):
    line = (f"loss {metrics['loss']:.3f} acc {metrics['accuracy']:.1%} "
            f"IoU {metrics['object_iou']:.3f} dim MAE {metrics['ratio_mae']:.4f}")
    if "semantic_miou" in metrics:
        line += f" sem mIoU {metrics['semantic_miou']:.3f}"
    return line


def train_run(args, cfg, dev, amp, train, val, dest, ck, source, digest, initial=None, hybrid=None):
    model, opt = make_training(cfg, dev, ck, initial)
    scheduler = hybrid_schedule(opt, cfg, ck) if hybrid else restore_schedule(opt, cfg["epochs"], ck)
    history = []
    step = start_epoch = best_epoch = stale = 0
    best = -math.inf
    if ck is not None:
        start_epoch, step, history = ck["epoch"] + 1, ck["global_step"], ck["history"]
        if "best_epoch" in ck:
            best, best_epoch, stale = ck["best"], ck["best_epoch"], ck["stale"]
        else:
            # The exported baseline's best epoch is also best under the new score.
            best_entry = max(history, key=lambda row: (validation_score(row["validation"]), -row["epoch"]))
            best = validation_score(best_entry["validation"])
            best_epoch = best_entry["epoch"]
            stale = start_epoch - best_epoch
        torch.set_rng_state(ck["rng"])
        random.setstate(ck["python_rng"])
        np.random.set_state(ck["numpy_rng"])
        if dev.type == "cuda":
            torch.cuda.set_rng_state(ck["cuda_rng"], dev)
        if not args.smoke_test:
            # Complete interrupted checkpoint/report publication from the committed latest state.
            keep_best(dest, source, ck, best_epoch)
            if source != dest / "last.pt":
                atomic_save(ck, dest / "last.pt")
            write_history(dest, history)
        print(f"Resuming from {source} after epoch {start_epoch}, step {step}. "
              f"Schedule target {cfg['epochs']}, BF16 {amp}, batch {cfg['batch_size']}, "
              f"workers {cfg['workers']}.", flush=True)
    del ck
    if start_epoch >= cfg["epochs"] or stale >= cfg["patience"]:
        print(f"Training complete at epoch {start_epoch}. Early stopping {stale}/{cfg['patience']}.", flush=True)
        return

    seed = cfg["seed"]
    train_seq = []
    validation_seq = indices(val, 0, 4 if cfg.get("phase2b") else 2, seed + 7)
    if args.smoke_test:
        validation_seq = validation_seq[:2 * VALIDATION_BATCH_SIZE]
    train_dl = loader(train, train_seq, cfg["batch_size"], cfg["workers"], dev, seed)
    # Keep the original validation batching for comparison with the saved history.
    val_dl = loader(val, validation_seq, VALIDATION_BATCH_SIZE, min(cfg["workers"], 2), dev, seed + 7)
    if args.validation_baseline:
        metrics, threshold = run_epoch(model,val_dl,dev,amp,cfg=cfg)
        target=args.validation_baseline
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open("x") as file:
            json.dump(dict(checkpoint=str(source), metrics=metrics, threshold=threshold,
                           validation_score=validation_score(metrics)),file,indent=2,allow_nan=False)
        return
    run_start = time.monotonic()
    interrupted = False
    deadline = run_start + args.time_limit if args.time_limit is not None else math.inf
    epoch_seconds = next((row["duration_s"] for row in reversed(history) if "validation_s" in row), None)

    def request_stop(*_):
        nonlocal interrupted
        interrupted = True

    def stop():
        return interrupted or time.monotonic() >= deadline

    previous_handler = signal.signal(signal.SIGINT, request_stop)
    try:
        with GpuMonitor(dev) as monitor:
            for epoch in range(start_epoch, start_epoch + 1 if args.smoke_test else cfg["epochs"]):
                if stop():
                    raise KeyboardInterrupt
                tick = time.monotonic()
                model.encoder.requires_grad_(epoch > 0 or cfg.get("phase2b",False))
                if hybrid:
                    sequence, distribution = hybrid.epoch(epoch,cfg)
                else:
                    sequence = indices(train, epoch, cfg["views_per_epoch"], seed)
                train_seq[:] = [(epoch, idx) for idx in sequence]
                if args.smoke_test:
                    del train_seq[2 * cfg["batch_size"]:]
                if dev.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(dev)
                lr = [group["lr"] for group in opt.param_groups]
                total = len(train_dl) + len(val_dl)
                caption = f"Epoch {epoch+1}/{cfg['epochs']}"
                last_refresh = 0.0
                last_phase = None
                with (
                    tqdm(total=total, desc=caption, position=0, dynamic_ncols=True,
                         bar_format="{desc} |{bar:12}| {n_fmt}/{total_fmt} batches{postfix}") as bar,
                    tqdm(position=1, leave=False, bar_format="{desc}") as details,
                    tqdm(position=2, leave=False, bar_format="{desc}") as status,
                ):
                    def show(phase, metrics, images, train_metrics=None):
                        nonlocal last_refresh, last_phase
                        bar.n += 1
                        elapsed = time.monotonic() - run_start
                        if phase == last_phase and bar.n < total and elapsed - last_refresh < .5:
                            return
                        last_refresh, last_phase = elapsed, phase
                        epoch_elapsed = time.monotonic() - tick
                        epoch_estimate = epoch_seconds or epoch_elapsed * total / bar.n
                        eta = max(0, epoch_estimate * (cfg["epochs"] - epoch) - epoch_elapsed)
                        phase_dl = val_dl if train_metrics else train_dl
                        batch_count = math.ceil(images / phase_dl.batch_size)
                        bar.set_description_str(f"{caption} {phase} {batch_count}/{len(phase_dl)}", refresh=False)
                        tr_loss = (train_metrics or metrics)["loss"]
                        val_loss = f"{metrics['loss']:.3f}" if train_metrics else "pending"
                        bar.set_postfix_str(f"train loss {tr_loss:.3f} | val loss {val_loss}")
                        details.set_description_str(f"{phase} {metric_line(metrics)} | {monitor.status()}")
                        status.set_description_str(
                            f"LR {lr[0]:.2g}/{lr[1]:.2g} | elapsed {tqdm.format_interval(elapsed)} "
                            f"ETA {tqdm.format_interval(eta)} | early {stale}/{cfg['patience']} | ckpt pending"
                        )
                    tr, _ = run_epoch(model, train_dl, dev, amp, opt,
                                      progress=lambda metrics, n: show("train", metrics, n), stop=stop,cfg=cfg)
                    train_seconds = time.monotonic() - tick
                    va, threshold = run_epoch(model, val_dl, dev, amp,
                                              progress=lambda metrics, n: show("val", metrics, n, tr),
                                              stop=stop,cfg=cfg)
                if stop():
                    raise KeyboardInterrupt

                step += len(train_dl)
                duration = time.monotonic() - tick
                epoch_seconds = duration if epoch_seconds is None else .75 * epoch_seconds + .25 * duration
                score = validation_score(va)
                improved = score > best
                if improved:
                    best, best_epoch, stale = score, epoch + 1, 0
                else:
                    stale += 1
                scheduler.step()
                gpu_util, vram_used, _ = monitor.sample
                history.append(dict(epoch=epoch+1, global_step=step, train=tr, validation=va,
                                    duration_s=duration, train_s=train_seconds, validation_s=duration-train_seconds,
                                    backbone_lr=lr[0], head_lr=lr[1], validation_score=score,
                                    early_stopping_counter=stale, best_checkpoint=improved,
                                    gpu_util_percent=gpu_util, vram_used_mib=vram_used,
                                    peak_allocated_mib=(torch.cuda.max_memory_allocated(dev)/2**20 if dev.type=="cuda" else None),
                                    peak_reserved_mib=(torch.cuda.max_memory_reserved(dev) // 2**20
                                                       if dev.type == "cuda" else None)))
                checkpoint_status = "smoke test (no files written)"
                if hybrid:
                    history[-1]["sampling"] = distribution
                if args.smoke_test and dev.type=="cuda":
                    print(f"Peak allocated {torch.cuda.max_memory_allocated(dev)/2**20:.1f} MiB, reserved {torch.cuda.max_memory_reserved(dev)/2**20:.1f} MiB")
                if not args.smoke_test or args.smoke_checkpoint:
                    saved = dict(smoke=args.smoke_test,config=cfg, model=model.state_dict(), classes=CLASSES, semantics=SEMANTICS,
                                 registry_version=REGISTRY_VERSION, release_fingerprint=digest, threshold=threshold,
                                 epoch=epoch, global_step=step, validation=va,
                                 normalization="ImageNet RGB, Phase 1 dimensionless ratios",
                                 optimizer=opt.state_dict(), scheduler=scheduler.state_dict(), scaler=None,
                                 history=history, rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(dev) if dev.type=="cuda" else None,
                                 numpy_rng=np.random.get_state(), python_rng=random.getstate(), best=best,
                                 best_epoch=best_epoch, stale=stale)
                    atomic_save(saved, dest / "last.pt")
                    if improved:
                        keep_best(dest, dest / "last.pt", saved, best_epoch)
                    write_history(dest, history)
                    checkpoint_status = f"latest saved, best {'saved' if improved else f'epoch {best_epoch}'}"
                print(f"{caption} | train {metric_line(tr)} | val {metric_line(va)} | {monitor.status()} "
                      f"| LR {lr[0]:.2g}/{lr[1]:.2g} | {tqdm.format_interval(duration)} "
                      f"| early {stale}/{cfg['patience']} | {checkpoint_status}", flush=True)
                if stop():
                    raise KeyboardInterrupt
                if stale >= cfg["patience"]:
                    print(f"Early stopping at epoch {epoch + 1}. Best epoch {best_epoch}.", flush=True)
                    break
    except (KeyboardInterrupt, RuntimeError) as exc:
        if isinstance(exc, RuntimeError) and not interrupted:
            raise
        reason = "Time limit reached" if not interrupted and time.monotonic() >= deadline else "Interrupted"
        print(f"{reason}. Resume from the latest completed checkpoint.", flush=True)
        if reason == "Interrupted":
            raise SystemExit(130)
    finally:
        signal.signal(signal.SIGINT, previous_handler)


def main():
    from filelock import FileLock
    from ml.datasets.torch_adapter import TorchComponentDataset

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/training/baseline.yaml")
    parser.add_argument("--time-limit", type=float, help="Optional wall-clock limit in seconds")
    parser.add_argument("--output-dir",type=Path)
    parser.add_argument("--init-checkpoint",type=Path,help="Optional weight source for a new Phase 2B run")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=None)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke-test", action="store_true", help="Run two train and two validation batches; save nothing")
    modes.add_argument("--validation-baseline",type=Path,help="Record the initialization checkpoint on the fixed validation views")
    parser.add_argument("--smoke-checkpoint",action="store_true",help="Save a smoke epoch to an explicit isolated output directory")
    modes.add_argument("--benchmark", action="store_true", help="Time short training batches from the baseline checkpoint")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mixed-precision", action=argparse.BooleanOptionalAction, default=None)
    for key in ("batch-size", "epochs", "workers", "seed", "views-per-epoch", "patience"):
        parser.add_argument("--" + key, type=int)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    phase2b=cfg.get("phase2b",False)
    for key in ("batch_size", "epochs", "workers", "seed", "mixed_precision", "views_per_epoch", "patience"):
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value
    if min(cfg["batch_size"], cfg["epochs"], cfg["patience"], cfg["views_per_epoch"]) < 1 or cfg["workers"] < 0:
        parser.error("Batch size, epochs, patience and views must be positive, and workers must be nonnegative.")
    if cfg["views_per_epoch"] > 8:
        parser.error("At most eight views per component are available.")
    if phase2b and (cfg["epochs"]>100 or (cfg["resolution"],cfg["crop_resolution"])!=(384,256) or args.benchmark):
        parser.error("Phase 2B requires 384/256 image sizes, at most 100 epochs and the smoke-test mode for short checks.")
    hybrid_mode = cfg.get("phase4b",False)
    if hybrid_mode and (cfg["epochs"]>50 or not phase2b):
        parser.error("Phase 4B requires Phase 2B heads and at most 50 epochs")
    if args.validation_baseline and (not hybrid_mode or args.resume):
        parser.error("Validation baseline requires fresh Phase 4B initialization")
    if args.smoke_checkpoint and (not args.smoke_test or not args.output_dir or args.output_dir.resolve().is_relative_to(BASELINE)):
        parser.error("Smoke checkpoints require --smoke-test and a separate --output-dir outside ml/checkpoints")
    if args.init_checkpoint and not phase2b:
        parser.error("--init-checkpoint is for Phase 2B.")
    if args.time_limit is not None and not 0 < args.time_limit < math.inf:
        parser.error("Time limit must be finite and positive.")
    dev = torch.device(args.device)
    if dev.type != "cuda" and not args.smoke_test:
        parser.error("Training and benchmarking require CUDA.")
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        torch.cuda.set_device(dev.index if dev.index is not None else torch.cuda.current_device())
    amp = bool(cfg["mixed_precision"] and dev.type == "cuda" and torch.cuda.is_bf16_supported())
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    from ml.datasets.loader import PHASE2B_TRAIN
    prepared=(ROOT/"ml/datasets"/PHASE2B_TRAIN).is_file()
    if phase2b and not prepared and not args.smoke_test:
        parser.error("Prepare the Phase 2B dataset with scripts/prepare_dataset.py --phase2b-lite first.")
    overlay=phase2b and prepared
    crop=cfg["crop_resolution"] if phase2b else None
    train = TorchComponentDataset("train",resolution=cfg["resolution"],augment=True,seed=seed,
                                  crop_resolution=crop,phase2b=overlay,phase4a=hybrid_mode)
    val = TorchComponentDataset("validation",resolution=cfg["resolution"],crop_resolution=crop)
    digest = release_fingerprint(phase2b=overlay)
    hybrid = None
    if hybrid_mode:
        from ml.training.hybrid import HybridSampling
        hybrid=HybridSampling(train.base,digest)
        digest=hybrid.digest
    if args.benchmark:
        ck, _ = find_checkpoint(BASELINE, True, digest)
        benchmark(cfg, train, val, dev, amp, ck, args.batch_size, args.workers)
        return
    dest = (args.output_dir or BASELINE/("phase4b-hybrid" if hybrid else "phase2b-lite" if phase2b else "phase2")).resolve()
    def run_from_checkpoint():
        ck, source = (None,None) if args.validation_baseline else find_checkpoint(dest,args.resume,digest,fallback=not phase2b)
        if hybrid and ck and ck.get("smoke",False) != args.smoke_test and (not args.smoke_test or args.smoke_checkpoint):
            raise ValueError("Use separate destinations for smoke and full training")
        if hybrid and ck and any(cfg[k]!=ck["config"].get(k) for k in cfg if k!="workers"):
            raise ValueError("Hybrid resume requires matching training configuration")
        if ck is not None:
            for key in ("resolution", "crop_resolution", "seed", "views_per_epoch"):
                if cfg.get(key) != ck["config"].get(key):
                    raise ValueError(f"Resume requires the saved {key}")
        initial = None
        if phase2b and ck is None:
            source = args.init_checkpoint or BASELINE/("phase2b-lite" if hybrid else "phase2")/"best.pt"
            if not hybrid and not source.exists() and args.init_checkpoint is None:
                source = BASELINE/"best.pt"
            initial_ck = torch.load(source,map_location="cpu",weights_only=False)
            if (tuple(initial_ck["classes"])!=CLASSES or tuple(initial_ck["semantics"])!=SEMANTICS
                    or initial_ck["registry_version"]!=REGISTRY_VERSION
                    or initial_ck["release_fingerprint"]!=release_fingerprint(phase2b=bool(hybrid))):
                raise ValueError("Phase 2B initialization requires compatible base-release weights")
            initial = initial_ck["model"]
            print(f"Fine-tuning weights from {source}, BF16 {amp}, batch {cfg['batch_size']}, workers {cfg['workers']}.",flush=True)
        train_run(args, cfg, dev, amp, train, val, dest, ck, source, digest, initial, hybrid)

    if args.validation_baseline or (args.smoke_test and not args.smoke_checkpoint):
        run_from_checkpoint()
        return
    dest.mkdir(parents=True, exist_ok=True)
    with FileLock(dest / ".training.lock", timeout=0):
        run_from_checkpoint()
