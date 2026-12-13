"""Phase 4F.2 recovery and reporting checks; no dataset epochs."""
import json
import random
import subprocess
import sys

import numpy as np
import pytest
import torch
import yaml

from ml.training.phase4f import ROOT, initialize, optimizer, TRAIN_CLASSES
from ml.training.phase4f_run import (Metrics, safe_step, checkpoint, restore, make_scaler,
    publish, summarize, sampling_report, validation_sequence, run_pass, advance, memory, repair_publication)


@pytest.fixture
def cfg():
    torch.set_num_threads(2)
    return yaml.safe_load((ROOT/"configs/training/phase4f.yaml").read_text())


def test_sampling_and_validation():
    class Dataset:
        rows = [(d,0,dict(category=c)) for d in ("real","synthetic") for c in TRAIN_CLASSES]
    ds = Dataset()
    seq = [(i,0) for i in range(8)]*2
    result = sampling_report(ds,seq,8)
    assert result["samples"]==16 and result["batches"]==2
    assert result["max_object_draws"]==2 and result["repeated_draws"]==8
    seq = validation_sequence(ds)
    assert len(seq)==36 and len(set(seq))==36


def test_metric_denominators():
    m = Metrics()
    for n,kind,category_loss in ((2,True,.5),(1,False,2.)):
        b = dict(category=torch.zeros(n,dtype=torch.long),real=torch.full((n,),kind),
            engineering=torch.zeros(n,dtype=torch.bool),object_weight=torch.zeros(n))
        out = dict(category=torch.tensor([[3.,0.,0.,0.]]).repeat(n,1))
        m.update(out,b,dict(category=torch.tensor(category_loss),object=torch.tensor(0.)))
    r = m.result()
    assert r["loss"]==1. and r["samples"]==3 and r["batches"]==2
    assert r["real"]["accuracy"]==1 and r["real"]["macro_f1"]==.25
    assert r["real"]["recall"]["bearing"] is None
    assert r["engineering"]["ratio_mae"] is None


def test_engineering_metrics():
    m = Metrics()
    b = dict(category=torch.tensor([0]),engineering_category=torch.tensor([0]),real=torch.tensor([False]),
        engineering=torch.tensor([True]),object_weight=torch.tensor([1.]),ratios=torch.tensor([[.2,999.]]),
        ratio_mask=torch.tensor([[1.,0.]]),counts=torch.tensor([[1]]),count_mask=torch.tensor([[1.]]),
        object_mask=torch.ones(1,2,2))
    out = dict(category=torch.tensor([[1.,0.,0.,0.]]),ratios=torch.tensor([[[.3,0.]]]),
        counts=torch.tensor([[[[0.,1.]]]]),object=torch.ones(1,1,1,1))
    m.update(out,b,dict(category=torch.tensor(1.),engineering=torch.tensor(2.),object=torch.tensor(3.)))
    r = m.result()
    assert r["loss"]==6
    assert r["engineering"]["ratio_mae"]==pytest.approx(.1)
    assert r["engineering"]["count_accuracy"]==r["engineering"]["object_iou"]==1


def test_resume_round_trip(cfg,tmp_path,capsys):
    model = initialize(cfg)
    opt = optimizer(model,cfg)
    scaler = make_scaler(cfg,torch.device("cpu"))[2]
    # Two tiny optimizer steps on the real classification layer exercise moments and dropout RNG recovery.
    def step(m,o,s):
        o.zero_grad(set_to_none=True)
        x = torch.nn.functional.dropout(torch.ones(2,256),p=.15,training=True)
        value = m.category(x).square().mean()
        safe_step(value,m,o,s)
        return value.detach()
    step(model,opt,scaler)
    state = dict(epoch=0,best=.25,best_epoch=1,stale=0,history=[dict(epoch=1,validation=dict(real=dict(macro_f1=.25)))])
    saved = checkpoint(model,opt,scaler,cfg,state,{"fixture":"hash"})
    publish(tmp_path,saved,True)
    assert (tmp_path/"best.pt").exists()
    assert json.loads((tmp_path/"training_history.json").read_text())==state["history"]
    assert "validation.real.macro_f1" in (tmp_path/"training_history.csv").read_text()
    expected = (random.random(),float(np.random.random()),float(torch.rand(())))
    value = step(model,opt,scaler)
    disk = torch.load(tmp_path/"last.pt",weights_only=False)
    resumed,ro,rs,recovered = restore(disk,cfg,torch.device("cpu"),{"fixture":"hash"})
    assert recovered==state
    assert (random.random(),float(np.random.random()),float(torch.rand(())))==expected
    assert torch.equal(value,step(resumed,ro,rs))
    assert torch.equal(model.category.weight,resumed.category.weight)
    assert torch.equal(opt.state[model.category.weight]["exp_avg"],ro.state[resumed.category.weight]["exp_avg"])
    smaller = dict(cfg,batch_size=4)
    restore(disk,smaller,torch.device("cpu"),{"fixture":"hash"})
    with pytest.raises(ValueError,match="configuration"):
        restore(disk,dict(cfg,head_lr=.1),torch.device("cpu"),{"fixture":"hash"})
    with pytest.raises(ValueError,match="mismatch"):
        restore(disk,cfg,torch.device("cpu"),{"fixture":"changed"})
    assert summarize(tmp_path)["completed_epochs"]==1
    command = [sys.executable,"-m","ml.training.phase4f","--output-dir",str(tmp_path),"--results"]
    cli = subprocess.run(command,cwd=ROOT,capture_output=True,text=True,check=True)
    assert json.loads(cli.stdout)["best_epoch"]==1


@pytest.mark.parametrize("bad_gradient",[False,True])
def test_nonfinite_preserves_checkpoint(tmp_path,bad_gradient):
    model = torch.nn.Linear(2,1)
    opt = torch.optim.AdamW(model.parameters())
    scaler = torch.amp.GradScaler("cuda",enabled=False)
    from ml.training.checkpoint import atomic_save
    atomic_save(dict(model=model.state_dict()),tmp_path/"last.pt")
    before = (tmp_path/"last.pt").read_bytes()
    weights = model.weight.detach().clone()
    value = model(torch.ones(2,2)).sum()
    if bad_gradient: model.weight.register_hook(lambda g:g*float("nan"))
    else: value = value*float("inf")
    with pytest.raises(FloatingPointError): safe_step(value,model,opt,scaler)
    assert torch.equal(weights,model.weight)
    assert (tmp_path/"last.pt").read_bytes()==before


def test_validation_pass_and_nonfinite(cfg,monkeypatch):
    # A single fixture batch verifies validation calls loss without backward or parameter updates.
    import ml.training.phase4f_run as runtime
    model = torch.nn.Linear(1,4)
    class Wrapper(torch.nn.Module):
        def forward(self,full,crop,evidence): return dict(category=model(full))
    wrapper = Wrapper()
    b = dict(full=torch.ones(2,1),crop=torch.ones(2,1),evidence=torch.ones(2,1),
        category=torch.zeros(2,dtype=torch.long),real=torch.tensor([True,False]),
        engineering=torch.zeros(2,dtype=torch.bool),object_weight=torch.zeros(2))
    def fake_loss(out,b):
        value = out["category"].square().mean()
        return value,dict(category=value)
    monkeypatch.setattr(runtime,"loss",fake_loss)
    result = run_pass(wrapper,[b],torch.device("cpu"),False,torch.float16,progress=False)
    assert result["samples"]==2 and result["real"]["samples"]==1
    assert all(p.grad is None for p in model.parameters())
    monkeypatch.setattr(runtime,"loss",lambda out,b:(torch.tensor(float("nan")),{}))
    with pytest.raises(FloatingPointError):
        run_pass(wrapper,[b],torch.device("cpu"),False,torch.float16,progress=False)


def test_early_stopping():
    state = dict(best=-1.,best_epoch=0,stale=0)
    assert advance(state,0,.5)
    for epoch in range(1,9):
        assert not advance(state,epoch,.5)
        assert state["stale"]==epoch
    assert state["stale"]==8 and state["best_epoch"]==1
    assert advance(state,9,.6) and state["stale"]==0
    with pytest.raises(FloatingPointError): advance(state,10,float("nan"))


def test_interrupted_publication_recovery(tmp_path,monkeypatch):
    import ml.training.phase4f_run as runtime
    real_save = runtime.atomic_save
    saved = dict(epoch=0,best_epoch=1,history=[dict(epoch=1)])
    def interrupt(data,path):
        if path.name=="best.pt": raise KeyboardInterrupt()
        real_save(data,path)
    monkeypatch.setattr(runtime,"atomic_save",interrupt)
    with pytest.raises(KeyboardInterrupt): publish(tmp_path,saved,True)
    committed = torch.load(tmp_path/"last.pt",weights_only=False)
    assert committed==saved
    monkeypatch.setattr(runtime,"atomic_save",real_save)
    repair_publication(tmp_path,committed)
    assert torch.load(tmp_path/"best.pt",weights_only=False)==saved
    assert json.loads((tmp_path/"training_history.json").read_text())==saved["history"]


def test_cuda_runtime_single_batch(cfg):
    if not torch.cuda.is_available(): pytest.skip("CUDA unavailable")
    from ml.training.phase4f import HybridDataset
    from torch.utils.data import DataLoader
    ds = HybridDataset(cfg=cfg)
    seq = [(ds.pools[d,c][0],0) for d in ("real","synthetic") for c in TRAIN_CLASSES]
    sample = next(iter(DataLoader(ds,batch_size=8,sampler=seq)))
    dev = torch.device("cuda")
    model = initialize(cfg).to(dev)
    opt = optimizer(model,cfg)
    amp,dtype,scaler = make_scaler(cfg,dev)
    torch.cuda.reset_peak_memory_stats()
    train = run_pass(model,[sample],dev,amp,dtype,opt,scaler,progress=False)
    validation = run_pass(model,[sample],dev,amp,dtype,progress=False)
    assert train["samples"]==validation["samples"]==8
    assert train["real"]["samples"]==train["synthetic"]["samples"]==4
    assert train["engineering"]["count_accuracy"] is not None
    assert train["engineering"]["ratio_mae"] is not None
    assert np.isfinite(train["loss"]) and np.isfinite(validation["loss"])
    assert memory(dev)["allocated_mib"]>0 and memory(dev)["reserved_mib"]>0
    print("Runtime CUDA smoke peak MiB:",memory(dev))
