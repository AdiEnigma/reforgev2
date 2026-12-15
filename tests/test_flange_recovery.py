from ml.vision4e.flange_recovery import recover_flanges
from tests.test_phase5a_engine import _draw_bearing_image, _draw_flange_image, _draw_gear_mask


def test_bolt_circle_recovery_clears_wrong_expert_outputs():
    rgb, mask = _draw_flange_image()
    row = dict(category="bearing", mask=mask, neural=dict(counts={"rolling_element_count": 8}, ratios={}))
    recover_flanges(rgb, [row])
    assert row["category"] == "flange"
    assert row["neural"] == dict(counts={}, ratios={})
    assert row["flange_evidence"]["previous_category"] == "bearing"


def test_rings_and_teeth_do_not_trigger_flange_recovery():
    for make_image in (_draw_bearing_image, _draw_gear_mask):
        rgb, mask = make_image()
        row = dict(category="unknown", mask=mask, neural=dict(counts={}, ratios={}))
        recover_flanges(rgb, [row])
        assert row["category"] == "unknown"
