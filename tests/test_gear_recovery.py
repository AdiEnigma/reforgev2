"""General geometry fixtures for image-derived component and opening recovery."""
import cv2
import numpy as np
import pytest

from ml.vision4e.features import analyze
from ml.vision4e.gear_recovery import geometric_components, recover_nested
from ml.vision4e.improvements import refine_gear_geometry


def fixture(holes, background):
    angles = np.arange(7200)*np.pi/3600
    radius = 130+5*np.cos(24*angles)
    mask = cv2.fillPoly(np.zeros((400,400),np.uint8),
                      [np.int32(200+np.c_[radius*np.cos(angles),radius*np.sin(angles)])],1)
    rgb = np.full((400,400,3),background,np.uint8)
    rgb[mask>0] = 100 if background[0]>100 else 180
    cv2.circle(rgb,(200,200),45,(165,165,165),-1)
    cv2.circle(rgb,(200,200),18,background,-1)
    cv2.rectangle(rgb,(194,176),(206,185),background,-1)
    for angle in np.arange(holes)*2*np.pi/holes:
        point = tuple(np.rint(200+75*np.array([np.cos(angle),np.sin(angle)])).astype(int))
        cv2.circle(rgb,point,15,background,-1)
    return rgb,mask.astype(bool)


@pytest.mark.parametrize("holes",[3,4,7])
@pytest.mark.parametrize("background",[(235,235,225),(30,55,70)])
def test_filled_segmentation_does_not_conflate_bore_and_web_holes(holes,background):
    rgb,mask = fixture(holes,background)
    baseline = analyze(rgb,mask,"spur_gear")
    observed = analyze(rgb,mask,"spur_gear",observe_openings=True)
    assert baseline["counts"]["tooth_count"] == observed["counts"]["tooth_count"] == 24
    assert "hole_count" not in baseline["counts"]
    assert observed["counts"]["hole_count"] == holes
    assert observed["features"]["bore"]["value"] is not None
    assert observed["features"]["hub"]["value"] > observed["features"]["bore"]["value"]
    assert observed["features"]["keyway"]["value"] is not None
    assert "raised_face" not in observed["features"]
    assert len(observed["features"]["web_holes"]["xy"]) == holes


def test_refinement_preserves_successful_tooth_measurement():
    rgb,mask = fixture(5,(235,235,225))
    baseline = analyze(rgb,mask,"spur_gear")
    row = dict(mask=mask,semantic=np.zeros(mask.shape,np.uint8),source="fixture",geometry=baseline)
    refined = refine_gear_geometry(rgb,row)
    assert refined["features"]["tooth_count"] == baseline["features"]["tooth_count"]
    assert refined["counts"]["tooth_count"] == baseline["counts"]["tooth_count"]
    assert refined["counts"]["hole_count"] == 5
    assert refined["features"]["hole_count"]["manual_confirmation_required"]


@pytest.mark.parametrize("background",[(235,235,225),(30,55,70)])
def test_component_proposals_depend_on_structure_not_paper_color(background):
    rgb,mask = fixture(6,background)
    components = geometric_components(rgb)
    assert components
    assert any(item["periodic_teeth"] or item["repeated_openings"] for item in components)
    for item in components:
        x,y,u,v = item["box"]
        assert x>0 and y>0 and u<rgb.shape[1] and v<rgb.shape[0]


def test_known_components_do_not_trigger_nested_recovery():
    rgb,mask = fixture(4,(235,235,225))
    rows = [dict(category="spur_gear",mask=mask,box=[65,65,336,336])]
    assert recover_nested(rgb,rows,None,None,None,None) is rows


def test_plain_sheet_does_not_generate_mechanical_component():
    rgb = np.full((400,400,3),80,np.uint8)
    cv2.rectangle(rgb,(40,50),(350,360),(235,235,235),-1)
    assert geometric_components(rgb) == []
