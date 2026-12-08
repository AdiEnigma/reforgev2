"""Hybrid release, sampling, and gradients on an object-only annotation."""
from collections import Counter

import torch
import yaml

from ml.datasets.loader import ComponentDataset
from ml.datasets.torch_adapter import TorchComponentDataset
from ml.models.losses import multitask_loss
from ml.models.multitask import MultiTaskModel
from ml.models.parameter_registry import ROOT, release_fingerprint
from ml.training.hybrid import HybridSampling


def test_release_sampling_and_caps():
    ds = ComponentDataset(phase4a=True)
    sampling = HybridSampling(ds, release_fingerprint(phase2b=True))
    cfg = yaml.safe_load((ROOT/"configs/training/phase4b-hybrid.yaml").read_text())
    seq, report = sampling.epoch(0,cfg)
    assert report["component_draws"] == 3297 and report["overlay_draws"] == 297
    assert len(seq) == len(set(seq)) == 6594
    assert seq == sampling.epoch(0,cfg)[0]
    draws = Counter(view//8 for view in seq)
    assert all(draws[i] == 2 for i in range(3000))
    assert all(draws[i] == 2 for i in range(3000,3082) if ds.index[i]["category"] in ("spur_gear","flange"))
    assert len(draws) == 3082
    next_views = set(sampling.epoch(1,cfg)[0])
    assert all(view not in next_views for view in seq if view//8 < 3000)
    assert sampling.epoch(0, cfg | {"abc_fraction":0})[1]["overlay_draws"] == 0


def test_object_only_backward():
    ds = TorchComponentDataset(phase4a=True,resolution=64,crop_resolution=64)
    idx = next(i for i,r in enumerate(ds.base.index) if r["category"] is None)
    item = ds[8*idx]
    assert item["category"] == -1 and item["ratio_mask"].sum() == item["count_mask"].sum() == 0
    batch = torch.utils.data.default_collate([item])
    model = MultiTaskModel({"crop_resolution":64}).eval()
    out = model(batch["full"],batch["crop"],batch["evidence"])
    loss, parts = multitask_loss(out,batch,balanced=True)
    gradients = torch.autograd.grad(loss,tuple(out.values()))
    assert parts["object"] > 0
    for name, gradient in zip(out,gradients):
        assert torch.isfinite(gradient).all()
        assert bool(gradient.any()) == (name=="object")
