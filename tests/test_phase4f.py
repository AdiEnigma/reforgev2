"""Focused Phase 4F.1 checks; no training epochs or dataset writes."""
from collections import Counter
import hashlib

import pytest
import torch
from torch.utils.data import DataLoader

from ml.training.phase4f import (HybridDataset, initialize, loss, optimizer,
    classification_weight, macro_f1, TRAIN_CLASSES, CLASSES, ROOT, manifest)


@pytest.fixture(scope="module")
def dataset():
    torch.set_num_threads(2)
    return HybridDataset()


def test_quality_policy():
    row = dict(category="flange",availability=dict(classification=True),verified=False)
    assert classification_weight(row)==.35
    assert classification_weight(dict(row,verified=True))==1
    for change in (dict(category=None),dict(category="-1"),dict(ambiguous=True),
                   dict(rejected=True),dict(availability={})):
        assert classification_weight({**row,**change})==0


def test_balancing_and_caps(dataset):
    seq = dataset.sequence(0)
    cells = Counter((dataset.rows[i][0],dataset.rows[i][2]["category"]) for i,v in seq)
    assert len(cells)==8 and len(set(cells.values()))==1
    assert max(Counter(i for i,v in seq).values())<=2
    assert len(set(seq))==len(seq)
    assert seq==dataset.sequence(0)
    assert seq!=dataset.sequence(1)


def test_mapping_and_masks(dataset):
    assert TRAIN_CLASSES==("spur_gear","flange","bearing","unknown")
    for cat in TRAIN_CLASSES:
        si = dataset.pools["synthetic",cat][0]
        s = dataset[si]
        assert s["category"]==TRAIN_CLASSES.index(cat)
        assert s["engineering"]==(cat!="unknown")
        ri = dataset.pools["real",cat][0]
        r = dataset[ri]
        assert r["category"]==TRAIN_CLASSES.index(cat)
        assert not r["engineering"]
        for name in ("ratio_mask","count_mask","presence_mask","visibility_mask","keypoint_mask",
                     "chord_mm","target_extent_mm"):
            assert r[name].count_nonzero()==0
    gear = dataset[dataset.pools["synthetic","spur_gear"][0]]
    assert gear["ratio_mask"].sum()>0 and gear["presence_mask"].sum()>0


def test_flagged_rgb_retained(dataset):
    i = next(i for i,(d,ci,r) in enumerate(dataset.rows) if d=="real" and dataset.cache[r["id"]][2]["flags"])
    b = dataset[i]
    assert b["class_weight"]>0 and b["object_weight"]==0
    assert torch.isfinite(b["full"]).all() and b["full"].std()>0
    i = next(i for i,(d,ci,r) in enumerate(dataset.rows) if d=="real" and not dataset.cache[r["id"]][2]["flags"])
    assert dataset[i]["object_weight"]==.25


def test_empty_mask_source_fallback(dataset):
    i = next(i for i,(d,ci,r) in enumerate(dataset.rows) if d=="real" and not dataset.cache[r["id"]][3])
    b = dataset[i]
    assert b["class_weight"]>0 and b["object_weight"]==0
    assert b["full"].shape==(3,384,384) and torch.isfinite(b["full"]).all()


def test_worker_loader(dataset):
    seq = dataset.sequence(0)[:8]
    batch = next(iter(DataLoader(dataset,batch_size=8,sampler=seq,num_workers=2)))
    assert batch["crop"].shape==(8,3,256,256)
    assert torch.isfinite(batch["full"]).all()


def test_frozen_splits(dataset):
    audit = __import__("json").loads((ROOT/"reports/phase4d/dataset_audit.json").read_text())
    for domain in ("real","synthetic"):
        for split in ("train","validation","test"):
            name = f"{domain}-{split}.jsonl"
            assert hashlib.sha256((ROOT/"ml/datasets/phase4d"/name).read_bytes()).hexdigest()==audit["release_sha256"][name]
    val = HybridDataset("validation",dataset.cfg,dataset.cache)
    assert len(val.pools["real","spur_gear"])==9
    assert sum(d=="real" for d,ci,r in val.rows)==77


@pytest.mark.parametrize("device",["cpu","cuda"])
def test_forward_backward(dataset,device):
    if device=="cuda" and not torch.cuda.is_available(): pytest.skip("CUDA unavailable")
    torch.manual_seed(42)
    model = initialize(dataset.cfg).to(device).train()
    original = torch.load(ROOT/dataset.cfg["init_checkpoint"],map_location="cpu",weights_only=False)
    assert torch.equal(model.experts[CLASSES.index("bearing")].weight.cpu(),
                       original["model"][f"experts.{CLASSES.index('bearing')}.weight"])
    assert torch.equal(model.encoder[0][0].weight.cpu(),original["model"]["encoder.0.0.weight"])
    assert model.category.out_features==4
    opt = optimizer(model,dataset.cfg)
    assert [g["lr"] for g in opt.param_groups]==[3e-5,3e-4]
    seq = [(dataset.pools[d,c][0],0) for d in ("real","synthetic") for c in TRAIN_CLASSES]
    b = next(iter(DataLoader(dataset,batch_size=8,sampler=seq)))
    b = {k:v.to(device) for k,v in b.items()}
    if device=="cuda": torch.cuda.reset_peak_memory_stats()
    with torch.autocast(device,dtype=torch.bfloat16,enabled=device=="cuda"):
        out = model(b["full"],b["crop"],b["evidence"])
        total,parts = loss(out,b)
    assert out["category"].shape==(8,4) and torch.isfinite(total)
    total.backward()
    assert model.category.weight.grad.abs().sum()>0
    assert model.experts[0].weight.grad.abs().sum()>0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    opt.step()
    if device=="cuda":
        print(f"CUDA measured allocated MiB={torch.cuda.max_memory_allocated()/2**20:.1f}; reserved MiB={torch.cuda.max_memory_reserved()/2**20:.1f}")
    # Unavailable real targets must have no influence on loss, including subtype/semantic.
    rb = {k:v[:4] for k,v in b.items()}
    ro = {k:v[:4].detach().requires_grad_() for k,v in out.items()}
    rb["object_weight"].zero_()
    value,_ = loss(ro,rb)
    value.backward()
    assert ro["ratios"].grad is None and ro["object"].grad.count_nonzero()==0


def test_selection_metric():
    assert macro_f1(torch.eye(4,dtype=torch.int64))==1
    assert macro_f1(torch.zeros(4,4,dtype=torch.int64))==0
