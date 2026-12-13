import json
import cv2
import numpy as np
import pytest
import torch

from ml.vision4e.data import manifest,scenes
from ml.vision4e.features import analyze,relative,SEMANTICS
from ml.vision4e.models import Models,candidates,crop,bbox,iou
from ml.vision4e.pipeline import checkpoint,localized,measure,export,ROOT
from types import SimpleNamespace


def ring():
    mask=np.zeros((240,280),np.uint8)
    cv2.circle(mask,(120,120),96,1,-1)
    cv2.circle(mask,(120,120),23,0,-1)
    return mask


def image(m):
    return np.repeat((m*210)[:,:,None],3,axis=2)


def test_letterbox():
    m=ring()
    a,b,t=crop(image(m),m.astype(bool),384)
    assert a.shape==b.shape==(384,384,3)
    assert t[0,0]==t[1,1] and abs(193*t[0,0]/384-.85)<.01
    assert (b[192,192]==127).all() and not a[192,192].any()
    assert np.allclose(cv2.invertAffineTransform(t)@np.r_[t@[30,60,1],1],[30,60])


def test_candidates():
    a=ring().astype(bool)
    b=np.zeros_like(a)
    b[50:110,220:265]=1
    assert len(candidates([(m,.9,.9) for m in (a,a,b,np.ones_like(b))]))==2
    assert not candidates([(a,.5,.9)])
    assert iou(bbox(a),bbox(b))==0


def test_flange():
    m=ring()
    for angle in np.arange(6)*np.pi/3:
        cv2.circle(m,tuple(np.int32(120+65*np.array([np.cos(angle),np.sin(angle)]))),8,0,-1)
    f=analyze(image(m),m.astype(bool),"flange")
    assert f["counts"]["hole_count"]==6
    assert f["ratios"]["pitch_circle_diameter"]==pytest.approx(65/96,abs=.02)
    assert f["features"]["visible_width_cue"]["status"]=="unavailable"


def test_seal_and_flat_depth():
    m=ring()
    semantic=np.full_like(m,SEMANTICS.index("shield"))
    f=analyze(image(m),m.astype(bool),"bearing",np.ones_like(m),semantic)
    assert f["features"]["shield"]["value"]
    assert f["features"]["visible_ball_count"]["status"]=="unavailable"
    assert "flat_depth" in f["flags"]
    assert not analyze(image(m),m.astype(bool),"unknown")["features"]


def test_gear():
    a=np.arange(7200)*np.pi/3600
    r=94+5*np.cos(24*a)
    m=cv2.fillPoly(np.zeros((240,240),np.uint8),[np.int32(120+np.c_[r*np.cos(a),.79*r*np.sin(a)])],1)
    assert analyze(image(m),m.astype(bool),"spur_gear")["counts"]["tooth_count"]==24
    assert not analyze(image(ring()),ring().astype(bool),"spur_gear")["counts"]


def test_oom():
    m=Models()
    def fail_once():
        if m.device=="cuda": raise torch.cuda.OutOfMemoryError()
        return m.device
    assert m.run(fail_once)=="cpu"


def test_frozen():
    assert [len(manifest(f"{d}-{s}")) for d in ("real","synthetic") for s in ("train","validation","test")]==[3735,77,75,2997,103,112]


@pytest.mark.skipif(not torch.cuda.is_available() or not (ROOT/"ml/pretrained/phase4e/depth/model.safetensors").exists(),reason="Local GPU integration")
def test_photos(tmp_path):
    engine=Models()
    model=checkpoint("phase4b-hybrid","cuda")
    args=SimpleNamespace(resolution=384,occupancy=.85)
    seen=set()
    for rgb,rows in scenes(["validation"]):
        cat=rows[0]["category"]
        if cat in seen or cat=="unknown": continue
        seen.add(cat)
        regions=engine.run(engine.segment,rgb)
        assert regions and all(r["mask"].shape==rgb.shape[:2] for r in regions)
        z=engine.run(engine.depth,rgb)
        assert z.shape==rgb.shape[:2] and np.isfinite(z).all() and z.std()>0
        predictions=measure(rgb,localized(model,rgb,regions,args,"B"),z)
        export(tmp_path/cat,rgb,predictions,z,args,{})
        assert json.loads((tmp_path/cat/"predictions.json").read_bytes())["objects"]
    assert len(seen)==3

def test_scoring_miss_and_unmatched():
    from ml.vision4e.metrics import Metrics
    m=Metrics()
    truth=[dict(category="unknown",box=[0,0,20,20]),dict(category="flange",box=[30,30,50,50])]
    pred=[dict(truth[1],winner="flange"),dict(category="bearing",winner="bearing",box=[80,80,95,95])]
    assert m.add(truth,pred,.4,1)=={1:0}
    scores=m.output()
    assert scores["accuracy"]==.5 and scores["conditional_accuracy"]==1
    assert scores["false_positives"]==scores["missed"]==1
    assert scores["unknown_recall"]==0
    m.add(truth,[],.2,1)
    assert m.output()["accuracy"]==.25


def test_flat_depth_has_no_geometry_effect():
    m=ring()
    a=analyze(image(m),m.astype(bool),"flange")
    b=analyze(image(m),m.astype(bool),"flange",np.ones(m.shape,np.float32))
    assert a["ratios"]==b["ratios"] and a["counts"]==b["counts"]
