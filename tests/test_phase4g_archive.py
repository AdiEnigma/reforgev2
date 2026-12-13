import json
import pytest
from ml.vision4e.archive_holdout import exclusions, lock_data, verify_lock
from ml.vision4e.independent import Scores


def test_alias_and_duplicate_exclusions():
    row=dict(archive="first",member="a.jpg",also_in=[["second","b.jpg"]],pixel_hash="hash",group="g")
    reasons=exclusions(row,{"g"},{"hash"},{("second","b.jpg")},{"b"})
    assert len(reasons)==4


def test_frozen_manifest(tmp_path):
    path=tmp_path/"annotations.json"
    lock=tmp_path/"cohort.lock.json"
    path.write_text('{"images":[]}')
    lock.write_text(json.dumps(lock_data(path)))
    verify_lock(path,lock)
    path.write_text('{"images":[]}\n')
    with pytest.raises(ValueError,match="digest"): verify_lock(path,lock)


def test_target_scoring(tmp_path):
    scores=Scores(three_targets=True)
    boxes=[[0,0,8,8],[10,10,18,18],[22,22,30,30]]
    refs=[dict(category=c,box=b,component_id=c) for c,b in zip(("bearing","spur_gear","flange"),boxes)]
    refs[0]["visible_counts"]={"visible_ball_count":0}
    rows=[dict(category="unknown",box=boxes[0]),dict(category="flange",box=boxes[2]),
          dict(category="unknown",box=[32,32,40,40]),dict(category="bearing",box=[50,50,60,60])]
    scores.scene(dict(objects=refs,exhaustive=True),rows,refs,[],tmp_path)
    r=scores.result()
    assert r["unknown_predictions_on_targets"]==r["missed"]==1
    assert r["unknown_unmatched_exhaustive"]==1 and r["false_positives_per_exhaustive_image"]==1
    assert r["automatic_accuracy"]==r["automatic_exhaustive"]["macro_f1_three_target"]==1/3
    assert r["feature_counts"]["bearing/visible_ball_count/fused"]==dict(correct=0,eligible=1,returned=0)
    assert r["ratio_errors"]=={}
