import numpy as np
import torch
from ml.datasets.torch_adapter import TorchComponentDataset
from ml.inference.preprocessing import preprocess_image
from ml.models.parameter_registry import SUBTYPES,RATIO_NAMES
from ml.datasets.loader import SEMANTICS

def test_calibration_frame_and_rgb_crop():
    rgb=np.full((80,140,3),90,np.uint8)
    rgb[25:55,35:65]=200
    points=[[35,25],[65,55]]
    e=dict(scenario="manual",endpoints_px=points,value=5,units="mm")
    a=preprocess_image(rgb,e,96)
    assert a["full"].shape==a["crop"].shape==(3,96,96)
    assert torch.allclose(a["evidence"][3:7],torch.tensor([35/139,25/79,65/139,55/79]))
    assert a["bbox"][2]-a["bbox"][0]<.5
    assert torch.equal(a["evidence"],preprocess_image(rgb,dict(e,value=500),96)["evidence"])

def test_all_classes_and_mask_shapes():
    ds=TorchComponentDataset("train",resolution=64,augment=True)
    samples=[]
    for cat in SUBTYPES:
        i=next(i for i,c in enumerate(ds.base.index) if c["category"]==cat)
        b=ds[i*8+6];samples.append(b)
        assert b["ratio_mask"].shape==(len(RATIO_NAMES),)
        assert b["presence_mask"].shape==(len(SEMANTICS),)
        assert b["semantic"].shape==b["object_mask"].shape==(64,64)
        assert torch.equal(b["semantic"]>0,b["object_mask"]>0)
        assert torch.isfinite(b["ratios"]).all()
        if cat=="unknown": assert not b["count_mask"].any() and not b["ratio_mask"].any()
    batch=torch.utils.data.default_collate(samples)
    assert batch["counts"].shape[0]==7 and batch["evidence"].shape==(7,12)

def test_hidden_bearing_targets():
    ds=TorchComponentDataset("train",resolution=64)
    i=next(i for i,c in enumerate(ds.base.index) if c["component_id"]=="bearing-00001")
    for v in range(8):
        b=ds[i*8+v]
        for k in ["pitch_diameter","rolling_element_diameter"]: assert not b["ratio_mask"][RATIO_NAMES.index(k)]

