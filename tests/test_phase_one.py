import copy
import gzip
import hashlib
import json
from pathlib import Path

import cadquery as cq
import numpy as np
import pytest
from jsonschema import Draft202012Validator
from cad.generators.components import CATEGORIES,build,sample
from ml.datasets.loader import ComponentDataset
from ml.preprocessing import pipeline
from ml.preprocessing.acquisition.screen import classify
from ml.preprocessing.geometry.inspect_shape import inspect,triangulate
from ml.preprocessing.rendering.views import camera,metric_depth,project,raster,render
from ml.preprocessing.validation.audit import near_family

SUBTYPES=[(c,i) for c,n in zip(CATEGORIES,[4,3,5,4,2,5]) for i in range(n)]

@pytest.mark.parametrize("cat,index",SUBTYPES)
def test_step_and_measurements(tmp_path,cat,index):
    r=sample(cat,index,42)
    obj=build(r)
    path=tmp_path/"part with spaces.step"
    cq.exporters.export(obj,str(path))
    back=cq.importers.importStep(str(path)).val()
    dims,geo=inspect(back,r)
    assert geo["valid"] and geo["surface_area_mm2"]>0
    assert geo["volume_mm3"]==pytest.approx(obj.Volume(),rel=2e-6)
    assert all(v>0 for v in dims["bounding_dimensions"])
    if cat=="bearing": assert geo["solids"]==2+r["parameters"]["rolling_element_count"]+2*int(r["parameters"]["shield_present"])
    if cat=="spur_gear":
        assert dims["pitch_diameter"]==pytest.approx(dims["module"]*dims["tooth_count"])
        assert dims["pressure_angle"]==pytest.approx(20,abs=.08)
    if cat=="flange":
        p=r["parameters"]
        for x,y in dims["hole_centers"]:
            radius=np.hypot(x,y)
            assert radius-p["hole_diameter"]/2>p["bore_diameter"]/2
            assert radius+p["hole_diameter"]/2<p["outer_diameter"]/2
    if cat=="stepped_shaft": assert sum(dims["stage_lengths"])==pytest.approx(dims["total_length"],abs=.001)
    if r["subtype"]=="slotted": assert dims["slot_length"]>dims["slot_width"]

@pytest.mark.parametrize("backend",["vtk","cpu"])
@pytest.mark.parametrize("view",[0,2,6,7])
def test_camera_render_and_visibility(backend,view):
    r=sample("flange",1,55)
    mesh=triangulate(build(r),r)
    rgb,obj,feat,depth,paper,im=render(mesh,r,8991,view,128,backend)
    assert rgb.shape==(128,128,3)
    assert np.array_equal(obj>0,feat>0)
    assert np.array_equal(depth>0,(obj>0)|(paper>0))
    assert im["quality"]["renderer"]==backend
    if backend=="vtk": assert im["quality"]["framebuffer_alignment"]>.98
    cam=im["camera"]
    for obs in im["features"]:
        projected=project(np.array([obs["keypoint_world_mm"]]),cam)[0]
        assert np.allclose(projected[:2],obs["keypoint_px"])
        assert np.count_nonzero(feat==obs["index"])==obs["visible_pixels"]
        if obs["projected_pixels"]: assert obs["visibility_fraction"]==pytest.approx(obs["visible_pixels"]/obs["projected_pixels"])
    e=im["calibration"]
    if e["scenario"]=="a4":
        corners=np.array(e["corners_world_mm"])
        assert np.allclose(np.linalg.norm(corners-np.roll(corners,-1,axis=0),axis=1),[210,297,210,297])
        assert np.allclose(project(corners,cam)[:,:2],e["corners_px"])
    if e["scenario"]=="manual":
        ends=np.array(e["endpoints_world_mm"])
        assert e["value"]==pytest.approx(np.linalg.norm(ends[1]-ends[0]))
        assert np.allclose(project(ends,cam)[:,:2],e["endpoints_px"])

@pytest.mark.parametrize("projection",["orthographic","perspective"])
def test_framebuffer_depth_inverse(projection):
    near,far=1.1,200.
    expected=np.array([near,5,72,199.])
    z=(expected-near)/(far-near) if projection=="orthographic" else (far-near*far/expected)/(far-near)
    assert np.allclose(metric_depth(z,dict(clipping=[near,far],projection=projection)),expected)
    assert metric_depth(np.array([1.]),dict(clipping=[near,far],projection=projection))[0]==0

def test_missing_labels_and_privileged_inputs():
    ds=ComponentDataset("all")
    assert len(ds)>0
    idx=next(i for i,m in enumerate(ds.index) if m["component_id"]=="bearing-00001")
    group=ds[idx]
    assert len(group)==8
    for sample_row in group:
        inp=sample_row["inputs"]
        assert set(inp)=={"rgb","calibration"}
        assert not sample_row["targets"]["regression_valid"]["rolling_element_count"]
        if inp["calibration"]["scenario"]=="uncalibrated":
            assert inp["calibration"]=={"scenario":"uncalibrated"}
            assert not sample_row["targets"]["calibrated_parameters"]
        assert "plane_z_mm" not in inp["calibration"]
        assert "endpoints_world_mm" not in inp["calibration"]

def test_scaled_copy_fingerprint():
    r=sample("flange",0,4)
    measured,_=inspect(build(r),r)
    copy_r=copy.deepcopy(r)
    for k,v in copy_r["parameters"].items():
        if k=="hole_count": continue
        copy_r["parameters"][k]=(np.array(v)*1.75).tolist()
    dims={"bounding_dimensions":(np.array(measured["bounding_dimensions"])*1.75).tolist()}
    def record(recipe,m):return dict(category="flange",subtype="plain",descriptor=pipeline.descriptor(recipe,m))
    assert near_family(record(r,measured),record(copy_r,dims))

def test_budget_and_recovery(tmp_path,monkeypatch):
    monkeypatch.setattr(pipeline,"DATA",tmp_path)
    batch=[("part",{"raw/test.step":b"verified"})]
    assert not pipeline.publish(batch,32)
    assert not (tmp_path/"raw/test.step").exists()
    assert pipeline.publish(batch,3_000_000)
    assert (tmp_path/"raw/test.step").read_bytes()==b"verified"
    txn=tmp_path/".work/transaction"
    (txn/"files/raw").mkdir(parents=True)
    (txn/"files/raw/next").write_bytes(b"new")
    (txn/"prepared.json").write_text(json.dumps(["raw/test.step","raw/next"]))
    pipeline.recover(tmp_path)
    assert (tmp_path/"raw/next").read_bytes()==b"new"
    assert not txn.exists()

def test_all_contracts():
    for p in (pipeline.ROOT/"configs/schemas").glob("*.json"):
        Draft202012Validator.check_schema(json.loads(p.read_bytes()))
    estimate=json.loads((pipeline.ROOT/"configs/schemas/ParameterEstimate.json").read_bytes())
    v=Draft202012Validator(estimate)
    item=dict(version="1",parameter="module",origin="unknown",value=None,units="mm",confidence=0,uncertainty=None,provenance="occluded")
    assert v.is_valid(item)
    item["value"]=2
    assert not v.is_valid(item)

def test_abc_orientation_and_ambiguity():
    recipe=sample("stepped_shaft",0,42)
    recipe["parameters"].update(stage_lengths=[42,51],total_length=93)
    shape=build(recipe).rotate((0,0,0),(1,2,0),53).translate((11,-23,5))
    aligned,found=classify(shape)
    assert found["category"]=="stepped_shaft"
    assert aligned.Volume()==pytest.approx(shape.Volume(),rel=1e-6)
    with pytest.raises(ValueError): classify(cq.Workplane("XY").circle(8).extrude(3).val())

def test_published_splits():
    ids=set()
    families={}
    for split in ("train","validation","test"):
        ds=ComponentDataset(split)
        for i,m in enumerate(ds.index):
            assert m["component_id"] not in ids
            ids.add(m["component_id"])
            r=ds.record(i)
            c=r["component"]
            assert c["split"]==split
            assert families.setdefault(c["family"],split)==split
            assert all(im["component_id"]==m["component_id"] for im in r["images"])
    assert len(ComponentDataset("all"))==len(ids)

