"""Independent checks against saved files, including imported and damaged shapes."""
import gzip
import json
from pathlib import Path
import cadquery as cq
import numpy as np
import pytest
from ml.preprocessing.pipeline import DATA
from ml.preprocessing.geometry.inspect_shape import inspect
from ml.preprocessing.acquisition.screen import classify

@pytest.mark.parametrize("cid",["spur_gear-00003","flange-00011","plate_with_holes-00011","plate_with_holes-00012",
                               "bearing-00001","bracket-00002","stepped_shaft-00004"])
def test_saved_step(cid,tmp_path):
    record=json.loads((DATA/f"processed/annotations/{cid}.json").read_bytes())
    c=record["component"]
    step=tmp_path/"round trip geometry.step"
    step.write_bytes(gzip.decompress((DATA/c["step"]).read_bytes()))
    obj=cq.importers.importStep(str(step)).val()
    r=c["recipe"] or c["feature_model"]
    measurements,physical=inspect(obj,r)
    assert physical["volume_mm3"]==pytest.approx(c["geometry"]["volume_mm3"],rel=2e-6)
    for key,val in measurements.items():
        assert np.allclose(val,c["verified_parameters"][key],rtol=2e-6,atol=.0003)
    if c["source"]=="abc":
        _,recognized=classify(obj)
        assert recognized["category"]==c["category"]
        assert c["nominal_parameters"]=={} and c["recipe"] is None

def test_damage_family_geometry(tmp_path):
    for path in sorted((DATA/"damage").glob("*/damage.json")):
        d=json.loads(path.read_bytes())
        c=json.loads((DATA/f"processed/annotations/{d['base_component']}.json").read_bytes())["component"]
        assert c["family"]==d["family"] and c["split"]==d["split"]
        step=tmp_path/"damage.step"
        step.write_bytes(gzip.decompress((DATA/d["damaged_step"]).read_bytes()))
        obj=cq.importers.importStep(str(step)).val()
        assert obj.isValid() and len(obj.Solids())==1
        assert c["geometry"]["volume_mm3"]-obj.Volume()==pytest.approx(d["volume_loss_mm3"],abs=.001)
        assert any(im["visible_damage_pixels"]>0 for im in d["images"])

