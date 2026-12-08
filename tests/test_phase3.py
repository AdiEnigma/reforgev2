import cv2
import numpy as np
import pytest

from ml.inference.analytical import extract
from ml.inference.calibration import affine_diameter, phase3_evidence, normalize_evidence, scale_evidence
from ml.inference.cad_export import export_prediction, export_verified
from ml.inference.recipe_adapter import InsufficientEvidence, recipe_estimates, recipe_from_parameters


def image(mask):
    noise=np.random.default_rng(6).normal(0,3,mask.shape)
    gray=np.uint8(np.clip(np.where(mask,185,36)+noise,0,255))
    return np.repeat(gray[:,:,None],3,axis=2)


@pytest.mark.parametrize("n,tilt",[(20,.93),(29,.81),(37,.72)])
def test_periodic_gear_and_occlusion(n,tilt):
    a=np.linspace(0,2*np.pi,7200)
    r=132+5*np.cos(n*a+.7)
    xy=np.column_stack([r*np.cos(a),r*np.sin(a)*tilt])
    xy=xy@cv2.getRotationMatrix2D((0,0),19,1)[:,:2]+160
    mask=cv2.fillPoly(np.zeros((320,320),np.uint8),[np.int32(xy)],1)
    obs=extract(image(mask),mask.astype(bool),"spur_gear","standard",{})
    assert obs["counts"]["tooth_count"]==n
    mask[:135,:120]=0
    assert "tooth_count" not in extract(image(mask),mask.astype(bool),"spur_gear","standard",{})["counts"]


def test_rotated_bolt_pattern():
    mask=np.zeros((240,240),np.uint8)
    cv2.circle(mask,(120,120),96,1,-1)
    cv2.circle(mask,(120,120),23,0,-1)
    for a in np.arange(6)*np.pi/3+.4:
        cv2.circle(mask,tuple(np.int32(120+65*np.array([np.cos(a),np.sin(a)]))),8,0,-1)
    obs=extract(image(mask),mask.astype(bool),"flange","plain",{})
    assert obs["counts"]["hole_count"]==6
    assert obs["ratios"]["pitch_circle_diameter"]==pytest.approx(65/96,abs=.02)


def test_a4_height_compensation():
    k=np.array([[900.,0,300],[0,900,300],[0,0,1]])
    rot=np.array([.3,.12,.08])
    t=np.array([-100.,-150.,800.])
    def project(xyz):
        return cv2.projectPoints(np.array(xyz,float),rot,t,k,None)[0][:,0].tolist()
    raw=dict(scenario="a4",corners_px=project([[0,0,0],[210,0,0],[210,297,0],[0,297,0]]),
             intrinsics=k.tolist(),elevated_reference=dict(feature_id="length",height_above_paper_mm=30,
                 endpoints_px=project([[55,45,-30],[135,45,-30]])))
    rgb=np.zeros((600,600,3),np.uint8)
    prepared=phase3_evidence(raw,rgb)
    e=normalize_evidence(prepared,rgb.shape)
    e["pose_reference"]=prepared["_pose_reference"]
    assert scale_evidence(e,{"length":1})["scale_mm"]==pytest.approx(80,abs=.01)
    assert affine_diameter(e,dict(anchor="outer_diameter",pixels=80,details={"face_aspect":1})) is None


def test_exterior_step(tmp_path):
    recipe=dict(category="bearing",subtype="exterior_only",parameters=dict(inner_diameter=20,outer_diameter=50,width=10))
    shape=export_verified(recipe,tmp_path/"exterior.step")
    assert len(shape.Solids())==1
    assert shape.Volume()==pytest.approx(np.pi*(25**2-10**2)*10)


def test_grooved_shaft_profile():
    mask=np.zeros((140,280),np.uint8)
    mask[48:92,20:108]=1
    mask[48:53,40:53]=0
    mask[87:92,40:53]=0
    mask[35:105,108:188]=1
    mask[44:96,188:260]=1
    obs=extract(image(mask),mask.astype(bool),"stepped_shaft","grooved",{})
    assert obs["counts"]["stage_count"]==3
    assert obs["ratios"]["groove_depth"]==pytest.approx(5/240,abs=.005)
    assert obs["details"]["first_stage_identified"]


def test_outlier_and_shaft_constraint():
    from ml.inference.solver import consensus,optimize
    assert consensus([(.21,.9),(.20,.8),(.9,.9)])==[(.21,.9),(.20,.8)]
    prior={"total_length":1.,"stage_lengths[0]":.49,"stage_lengths[1]":.56}
    fitted=optimize(prior,{"stage_lengths[0]":[(.4,.95)]},"total_length",{"stage_count":2},"stepped_shaft",{})
    assert abs(fitted["stage_lengths[0]"]/fitted["total_length"]-.4)<.025
    assert abs(fitted["stage_lengths[0]"]+fitted["stage_lengths[1]"]-fitted["total_length"])<.01


def test_perspective_plate_on_confirmed_plane():
    mask=np.zeros((297,210),np.uint8)
    cv2.rectangle(mask,(25,96),(185,180),1,-1)
    for x in (60,150):
        for y in (117,159): cv2.circle(mask,(x,y),7,0,-1)
    dst=np.float32([[24,30],[210,10],[247,270],[12,300]])
    transform=cv2.getPerspectiveTransform(np.float32([[0,0],[210,0],[210,297],[0,297]]),dst)
    warped=cv2.warpPerspective(image(mask),transform,(270,320))
    proposal=cv2.warpPerspective(mask,transform,(270,320)).astype(bool)
    obs=extract(warped,proposal,"plate_with_holes","rectangular",dict(corners_px=dst,face_on_paper_plane=True))
    assert obs["counts"]["hole_count"]==4
    assert obs["details"]["planar_length_mm"]==pytest.approx(160,abs=2)


@pytest.mark.parametrize("angle,expected",[(20.,"complete"),(None,"approximate")])
def test_gear_step_profile_provenance(tmp_path,angle,expected):
    dims=dict(outer_diameter=52.,bore_diameter=12.,face_width=7.)
    recipe,assumptions=recipe_from_parameters("spur_gear","standard",dims,{"tooth_count":24},
                                             {"pressure_angle":angle},approximate_gear=angle is None)
    result=dict(recipe=recipe,recipe_assumptions=assumptions,complete_eligible=True,reconstruction_status="approximate")
    assert len(export_prediction(result,tmp_path/"gear.step").Solids())==1
    assert result["export_metadata"]["reconstruction_status"]==expected
    provenance=recipe_estimates(recipe,assumptions,angle)
    assert next(e["origin"] for e in provenance if e["parameter"]=="pressure_angle")==(
        "assumed" if angle is None else "user_provided")


def test_missing_keyway_is_preserved_as_an_explicit_approximation(tmp_path):
    dims=dict(outer_diameter=52.,bore_diameter=12.,face_width=7.,keyway_depth=1.3)
    counts={"tooth_count":24}
    with pytest.raises(InsufficientEvidence,match="keyway_width"):
        recipe_from_parameters("spur_gear","keyway",dims,counts,{"pressure_angle":20.})
    recipe,assumptions=recipe_from_parameters("spur_gear","keyway",dims,counts,approximate_gear=True)
    assert "keyway_width" not in dims and recipe["parameters"]["keyway_depth"]==1.3
    assert any(s.startswith("keyway_width assumed") for s in assumptions)
    assert len(export_verified(recipe,tmp_path/"keyway.step").Solids())==1


def test_rectangular_keyway_from_deviations_in_bore():
    a=np.linspace(0,2*np.pi,7200)
    r=143+5*np.cos(24*a+.7)
    xy=np.column_stack([r*np.cos(a),r*np.sin(a)])+170
    mask=cv2.fillPoly(np.zeros((340,340),np.uint8),[np.int32(xy)],1)
    cv2.circle(mask,(170,170),39,0,-1)
    cv2.rectangle(mask,(159,160),(181,121),0,-1)
    obs=extract(image(mask),mask.astype(bool),"spur_gear","standard",{})
    assert obs["details"]["keyway_observed"]
    assert obs["ratios"]["keyway_width"]==pytest.approx(22/296,abs=.016)
    assert obs["ratios"]["keyway_depth"]==pytest.approx(10/296,abs=.010)


def test_optimizer_rejects_degraded_observation_and_invalid_gear():
    from ml.inference.solver import check_refinement
    prior=dict(outer_diameter=1.,bore_diameter=.25,face_width=.15)
    obs={"bore_diameter":[(.25,.93),(.253,.92)]}
    with pytest.raises(ValueError,match="worsens reliable bore_diameter"):
        check_refinement(prior,dict(prior,bore_diameter=.29),obs,"outer_diameter","spur_gear","standard",
                         {"tooth_count":24},None,False)
    with pytest.raises(ValueError,match="Bore consumes gear root"):
        check_refinement(prior,dict(prior,bore_diameter=.98),{},"outer_diameter","spur_gear","standard",
                         {"tooth_count":24},None,False)


def test_shaft_profile_balances_stage_lengths_and_rejects_off_axis():
    mask=np.zeros((170,320),np.uint8)
    mask[60:110,30:100]=1
    mask[48:122,100:204]=1
    mask[64:106,204:292]=1
    rotated=cv2.warpAffine(mask,cv2.getRotationMatrix2D((160,85),11,1),(320,170),flags=cv2.INTER_NEAREST)
    obs=extract(image(rotated),rotated.astype(bool),"stepped_shaft","three_stage",{})
    profile=obs["details"]["stage_profile"]
    assert sum(s[0] for s in profile)==pytest.approx(1.)
    assert sorted(s[0] for s in profile)==pytest.approx(sorted(np.array([70,104,88])/262),abs=.02)
    assert sorted(s[1] for s in profile)==pytest.approx(sorted(np.array([50,74,42])/262),abs=.02)
    mask[:,100:204]=0
    mask[48:104,100:204]=1
    assert "stage_profile" not in extract(image(mask),mask.astype(bool),"stepped_shaft","three_stage",{})["details"]


def test_a4_detects_rotated_paper_and_preserves_unresolved_elevation():
    rgb=np.zeros((400,430,3),np.uint8)
    paper=cv2.boxPoints(((215,200),(176,249),47))
    cv2.fillConvexPoly(rgb,np.rint(paper).astype(np.int32),(230,230,230))
    prepared=phase3_evidence({"scenario":"a4"},rgb)
    evidence=normalize_evidence(prepared,rgb.shape)
    p=np.asarray(evidence["corners_px"])
    assert np.linalg.norm(p[1]-p[0])<np.linalg.norm(p[2]-p[1])
    assert scale_evidence(evidence,{"length":1.})["scale_mm"] is None
    with pytest.raises(ValueError,match="passes the camera"):
        phase3_evidence(dict(prepared,intrinsics=[[900,0,215],[0,900,200],[0,0,1]],
            elevated_reference=dict(feature_id="length",height_above_paper_mm=1600,endpoints_px=[[210,200],[230,200]])),rgb)


def test_scale_fusion_prefers_confirmed_reference_and_rejects_conflicts():
    from ml.inference.solver import fuse_scale
    manual=dict(scale_mm=52.,method="manual_named_dimension")
    affine=dict(scale_mm=63.,method="a4_oblique_affine")
    assert fuse_scale([manual,affine])==(52.,None)
    assert manual["used_for_scale"] and not affine["used_for_scale"]
    assert fuse_scale([manual,dict(manual,scale_mm=95.)])[0] is None


def test_export_diagnostics_include_empty_exceptions(tmp_path,monkeypatch):
    import ml.inference.cad_export as cad
    destination=tmp_path/"gear.step"
    with pytest.raises(ValueError,match="Supply views"):
        export_prediction({},destination)
    def fail(*args):
        raise RuntimeError()
    monkeypatch.setattr(cad,"export_verified",fail)
    result=dict(recipe={"primary":True},fallback_recipe={"fallback":True},reconstruction_status="approximate")
    with pytest.raises(ValueError,match="RuntimeError.*Analytical fallback"):
        export_prediction(result,destination)
    assert len(result["reconstruction_diagnostics"])==2 and not destination.exists()
