import numpy as np
import pytest
import torch
from ml.datasets.loader import CLASSES, SEMANTICS
from ml.datasets.torch_adapter import TorchComponentDataset
from ml.inference.predictor import Predictor
from ml.models.losses import multitask_loss
from ml.models.multitask import MultiTaskModel
from ml.models.parameter_registry import REGISTRY_VERSION
from ml.training.checkpoint import atomic_save,load_model
from ml.training.trainer import restore_schedule


def test_extended_cosine_uses_restored_lr_and_remaining_epochs():
    parameter = torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.AdamW([parameter], lr=1e-3)
    original = restore_schedule(optimizer, 24)
    for _ in range(19):
        optimizer.step()
        original.step()
    restored_lr = optimizer.param_groups[0]["lr"]
    checkpoint = dict(config={"epochs": 24}, epoch=18, scheduler=original.state_dict())
    extended = restore_schedule(optimizer, 100, checkpoint)
    assert extended.get_last_lr() == [restored_lr]
    assert extended.T_max == 81
    for _ in range(7):
        optimizer.step()
        extended.step()
    checkpoint = dict(config={"epochs": 100}, epoch=25, scheduler=extended.state_dict())
    resumed = restore_schedule(optimizer, 100, checkpoint)
    assert resumed.state_dict() == extended.state_dict()
    for _ in range(74):
        optimizer.step()
        resumed.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-6)

def test_masked_backward_and_resumed_optimizer(tmp_path):
    torch.set_num_threads(1)
    ds=TorchComponentDataset("train",resolution=64)
    rows=[ds[8*next(i for i,m in enumerate(ds.base.index) if m["category"]==cat)+6] for cat in ["unknown","flange"]]
    b=torch.utils.data.default_collate(rows)
    cfg={"resolution":64,"crop_resolution":64}
    model=MultiTaskModel(cfg).eval()
    model.encoder.requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    schedule=torch.optim.lr_scheduler.StepLR(opt,1,.9)
    def step(m,o,s):
        o.zero_grad(set_to_none=True)
        out=m(b["full"],b["crop"],b["evidence"])
        total,parts=multitask_loss(out,b)
        alternate=dict(b,ratios=torch.where(b["ratio_mask"].bool(),b["ratios"],b["ratios"]+23))
        assert torch.equal(parts["ratios"],multitask_loss(out,alternate)[1]["ratios"])
        total.backward()
        assert torch.isfinite(total) and m.category.weight.grad.abs().sum()>0
        o.step();s.step()
        return total.detach()
    step(model,opt,schedule)
    path=tmp_path/"resumed.pt"
    atomic_save(dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=schedule.state_dict(),global_step=1,
                     config=cfg,registry_version=REGISTRY_VERSION,classes=CLASSES,semantics=SEMANTICS),path)
    resumed,state=load_model(path)
    resumed.encoder.requires_grad_(False)
    restored=torch.optim.AdamW(resumed.parameters())
    sched=torch.optim.lr_scheduler.StepLR(restored,1,.9)
    restored.load_state_dict(state["optimizer"]);sched.load_state_dict(state["scheduler"])
    assert torch.equal(step(model,opt,schedule),step(resumed,restored,sched))
    assert torch.equal(resumed.category.weight,model.category.weight)
    assert sched.last_epoch==schedule.last_epoch==2
    assert path.exists() and not path.with_suffix(".partial").exists()

def test_original_frame_prediction_shapes():
    torch.set_num_threads(1)
    p=Predictor()
    p.model=MultiTaskModel({"crop_resolution":64}).eval()
    p.device="cpu";p.resolution=64
    im=np.full((57,91,3),90,np.uint8)
    v=p.predict_views([im])[0]
    assert v["object_mask"].shape==v["semantic_mask"].shape==im.shape[:2]
    assert np.all((v["keypoints"]>=[0,0])&(v["keypoints"]<=[90,56]))

