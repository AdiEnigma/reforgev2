import numpy as np
from PIL import Image

from ml.evaluation.custom_metrics import comparisons, error_summary, segmentation
from scripts.evaluate_custom_images import discover


def test_component_boundaries_and_reference_masks(tmp_path):
    for component in ("one","two"):
        folder = tmp_path/"flange"/component
        (folder/"masks").mkdir(parents=True)
        (folder/"front.JPG").touch()
        (folder/"masks/front.JPG.object.png").touch()
    assert [([p.name for p in photos],folder.name) for folder,photos in discover(tmp_path)] == [
        (["front.JPG"],"one"),(["front.JPG"],"two")]


def test_partial_references_and_zero_denominators(tmp_path):
    image = tmp_path/"part.jpg"
    (tmp_path/"masks").mkdir()
    target = np.array([[0,2],[255,2]],np.uint8)
    Image.fromarray(target).save(tmp_path/"masks/part.jpg.semantic.png")
    view = dict(semantic_mask=np.array([[0,2],[5,0]],np.uint8),object_mask=np.zeros((2,2),bool))
    scores = segmentation([image],[view])
    assert scores["object_iou"] is None and scores["semantic_miou"] == .5
    assert scores["reference_views"] == {"object":0, "semantic":1}


def test_dimension_denominators_exclude_calibration_and_zero_percentages():
    rows = comparisons({"width":20,"x":0,"height":10,"unseen":3},{"width":20,"x":2,"height":9},{"width"})
    scores = error_summary(rows)
    assert scores["matched"]==2 and scores["references"]==4 and scores["mape_n"]==1
    assert scores["mae"]==1.5 and scores["mape"]==10
