import json

import numpy as np
import pytest

from ml.vision4e.independent import ROOT, Scores, count_capability, freeze, localization_evidence, read_annotations
from ml.vision4e.models import candidates


def test_empty_manifest(tmp_path):
    path=tmp_path/"annotations.json"
    path.write_text('{"images":[]}')
    assert read_annotations(path)==[]


def test_digest_refusal(tmp_path):
    benchmark=ROOT/"reports/phase4f/benchmark.json"
    fake=tmp_path/"weights"
    fake.write_bytes(b"fixture")
    with pytest.raises(ValueError,match="checkpoint digest"): freeze(benchmark,fake)
    data=json.loads(benchmark.read_bytes())
    data["policy"]["grid"]+=1
    modified=tmp_path/"policy.json"
    modified.write_text(json.dumps(data))
    with pytest.raises(ValueError,match="policy digest"): freeze(modified,fake)


def test_trace_does_not_change_selection():
    masks=np.zeros((3,80,80),bool)
    masks[0,20:40,20:40]=True
    masks[1]=masks[0]
    masks[2,0,0]=True
    raw=[(mask,.9,.9) for mask in masks]
    events=[]
    a=candidates(raw)
    b=candidates(raw,trace=lambda m,r,**kw:events.append(r))
    assert [p["box"] for p in a]==[p["box"] for p in b]
    assert a[0]["rank"]==b[0]["rank"]
    assert np.array_equal(a[0]["mask"],b[0]["mask"])
    assert set(events)=={"mask_quality","overlap_suppression","proposed"}


def test_empty_partial_and_multiple_objects(tmp_path):
    s=Scores()
    r=dict(category="flange",box=[0,0,8,8],neural={"counts":{"hole_count":0}},
           geometry={"features":{"hole_count":{"value":0}},"ratios":{}},fused_counts={"hole_count":0})
    s.scene(dict(objects=[],exhaustive=True),[r],[],[],tmp_path)
    s.scene(dict(objects=[],exhaustive=False),[r],[],[],tmp_path)
    gt=[dict(component_id="a",category="flange",box=r["box"],visible_counts={"hole_count":0}),
        dict(component_id="b",category="unknown",box=[10,10,20,20])]
    details=s.scene(dict(objects=gt,exhaustive=True),[r],[{"category":"flange"},{"category":"unknown"}],[],tmp_path)
    result=s.result()
    assert result["false_positives_per_exhaustive_image"]==.5
    assert result["unmatched_in_partial_scenes"]==1
    assert result["automatic_accuracy"]==result["localization_recall"]==.5
    assert result["accuracy_given_match"]==1
    assert details[1]["failures"]==["no suitable proposal"]
    assert result["feature_counts"]["flange/hole_count/fused"]==dict(eligible=1,returned=1,correct=1)
    assert result["ratio_errors"]=={} and result["absolute_mm_mae"] is None
    assert result["automatic_exhaustive"]["macro_f1_four_class"] is None


def test_localization_evidence_does_not_certify_mask_or_cause():
    reference = dict(box=[0, 0, 10, 10])
    trace = [dict(reason="decoder_quality", box=reference["box"], mask="rejected.png", score=.4),
             dict(reason="decoder_quality", box=[0, 0, 8, 8], mask="other.png"),
             dict(reason="candidate_limit", box=reference["box"], mask="capped.png", rank=.8),
             dict(reason="rank_cutoff", box=[20, 20, 30, 30], mask="distant.png")]
    evidence = localization_evidence(reference, [dict(box=[0, 0, 4, 4])], trace)
    assert [event["stage"] for event in evidence["matching_rejected_stages"]] == ["decoder_quality", "candidate_limit"]
    assert evidence["matching_rejected_stages"][0]["count"] == 2
    assert evidence["matching_rejected_stages"][0]["example"]["mask"] == "rejected.png"
    assert evidence["best_selected_box_iou"] == .16
    assert evidence["cause_confirmed"] is evidence["mask_correctness_verified"] is False


@pytest.mark.parametrize("method", ["neural", "analytical", "fused"])
def test_zero_holes_outside_current_output_capabilities(method):
    assert not count_capability("spur_gear", "hole_count", 0, method)
    assert count_capability("flange", "hole_count", 4, method)


def test_visible_balls_are_distinct_from_total_rolling_elements():
    assert not count_capability("bearing", "visible_ball_count", 7, "neural")
    assert count_capability("bearing", "rolling_element_count", 7, "neural")
    assert count_capability("bearing", "visible_ball_count", 7, "analytical")
    assert not count_capability("bearing", "visible_ball_count", 0, "fused")


def test_engineering_diagnostics_keep_upstream_and_capability_separate(tmp_path):
    scores = Scores()
    references = [dict(component_id="open", category="bearing", box=[0, 0, 8, 8],
                       visible_counts={"visible_ball_count": 7}),
                  dict(component_id="missed", category="flange", box=[20, 20, 28, 28],
                       visible_counts={"hole_count": 4})]
    row = dict(category="bearing", box=references[0]["box"], neural={"counts":{"rolling_element_count": 7}},
               geometry={"features":{}, "ratios":{}}, fused_counts={"rolling_element_count": 7})
    details = scores.scene(dict(objects=references, exhaustive=False), [row], references, [], tmp_path)
    engineering = details[0]["engineering_evidence"]
    assert engineering["visible_ball_count/neural"]["status"] == "unsupported_target"
    assert engineering["visible_ball_count/analytical"]["status"] == "unavailable"
    assert engineering["visible_ball_count/fused"]["upstream"] == "ready"
    assert details[1]["engineering_evidence"]["hole_count/fused"]["status"] == "missed_localization"
    assert scores.result()["feature_counts"]["bearing/visible_ball_count/neural"] == dict(eligible=1, returned=0, correct=0)


def test_classification_framing_evidence_requires_a_matched_error(tmp_path):
    scores = Scores()
    references = [dict(component_id="gear", category="spur_gear", box=[0, 0, 8, 8]),
                  dict(component_id="flange", category="flange", box=[20, 20, 28, 28])]
    rows = [dict(category="bearing", box=reference["box"]) for reference in references]
    crops = [dict(category="spur_gear"), dict(category="bearing")]
    details = scores.scene(dict(objects=references, exhaustive=True), rows, crops, [], tmp_path)
    assert details[0]["classification_evidence"] == "prediction_changes_with_framing"
    assert details[1]["classification_evidence"] == "reference_crop_also_incorrect"
    assert scores.result()["automatic_accuracy"] == 0


@pytest.mark.parametrize("estimate,status", [(4, "correct"), (3, "incorrect"), (None, "unavailable")])
def test_supported_count_outcomes(tmp_path, estimate, status):
    reference = dict(component_id="flange", category="flange", box=[0, 0, 8, 8],
                     visible_counts={"hole_count": 4})
    counts = {} if estimate is None else {"hole_count": estimate}
    features = {} if estimate is None else {"hole_count": {"value": estimate}}
    row = dict(category="flange", box=reference["box"], neural={"counts": counts},
               geometry={"features": features, "ratios": {}}, fused_counts=counts)
    scores = Scores()
    details = scores.scene(dict(objects=[reference], exhaustive=True), [row], [reference], [], tmp_path)
    for method in ("neural", "analytical", "fused"):
        evidence = details[0]["engineering_evidence"][f"hole_count/{method}"]
        assert evidence["supported"] and evidence["status"] == status


def test_report_generator_refuses_to_overwrite_original(tmp_path, monkeypatch):
    from scripts import report_phase4g_external
    report = tmp_path / "evaluation.md"
    report.write_bytes(b"original benchmark")
    monkeypatch.setattr(report_phase4g_external, "OUT", tmp_path)
    monkeypatch.setattr("sys.argv", ["report_phase4g_external"])
    with pytest.raises(SystemExit) as error:
        report_phase4g_external.main()
    assert error.value.code == 2
    assert report.read_bytes() == b"original benchmark"
