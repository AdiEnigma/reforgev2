import numpy as np
import pytest
from ml.inference.calibration import normalize_evidence,scale_evidence
from ml.inference.predictor import Predictor
from ml.inference.recipe_adapter import recipe_from_parameters
from ml.models.parameter_registry import RATIO_NAMES,DISCRETE_NAMES,SUBTYPES
from ml.datasets.loader import SEMANTICS

def test_paper_plane_does_not_grant_global_scale():
    e=normalize_evidence(dict(scenario="a4",corners_px=[[0,0],[210,0],[210,297],[0,297]]),(320,240))
    assert scale_evidence(e,{})["scale_mm"] is None
    e["coplanar_reference"]=dict(feature_id="length",endpoints_px=[[5,5],[105,5]],confirmed_on_reference_plane=True)
    assert scale_evidence(e,{"length":.5})["scale_mm"]==pytest.approx(200)

def test_named_reference_scale():
    e=normalize_evidence(dict(scenario="manual",feature_id="outer_diameter",value=5,units="cm"),(200,200))
    assert scale_evidence(e,{"outer_diameter":.5})["scale_mm"]==100
    with pytest.raises(ValueError): normalize_evidence(dict(scenario="manual",feature_id="surface_chord",value=40),(200,200))

def test_fused_unknown_has_no_dimensions():
    m=Predictor()
    m.threshold=.5
    m.identifier="test-only"
    v=dict(category=np.array([.02]*6+[.88]),subtype=np.zeros((7,7)),presence=np.ones(len(SEMANTICS)),visibility=np.ones(len(SEMANTICS)),
           ratios=np.zeros((7,len(RATIO_NAMES))),counts=np.zeros((7,len(DISCRETE_NAMES),39)),evidence={"scenario":"uncalibrated"})
    out=m.fuse([v,v])
    assert out["unknown_rejected"] and out["recipe"] is None and not out["physical_parameters"]

