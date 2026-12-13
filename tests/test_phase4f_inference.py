"""Phase 4F inference compatibility and crop routing."""
import numpy as np
import torch
from ml.datasets.loader import CLASSES
from ml.scope import TRAIN_CLASSES
from ml.vision4e.pipeline import checkpoint, classify_image
from ml.vision4e.four_class import probabilities, fused


def test_probability_mapping():
    p=probabilities([.1,.1,.25,.1,.15,.2,.1],1.)
    np.testing.assert_allclose(p,[.1,.1,.15,.65])
    assert probabilities(p,.5).argmax()==3


def test_four_class_checkpoint_and_heads():
    from ml.models.parameter_registry import CATEGORY_COUNTS, DISCRETE_NAMES
    model=checkpoint("phase4f","cpu")
    torch.set_num_threads(2)
    model.temperature=1.
    image=np.full((128,128,3),128,np.uint8)
    pred,view=classify_image(model,image)
    assert tuple(pred["probabilities"])==TRAIN_CLASSES
    assert view["counts"].shape[0]==len(CLASSES)
    idx=CLASSES.index(pred["category"])
    assert all(pred["neural"]["counts"][k]==view["counts"][idx,DISCRETE_NAMES.index(k)].argmax()
               for k in CATEGORY_COUNTS[pred["category"]])
    assert view["semantic_mask"].shape==image.shape[:2]


def test_visible_count_fusion():
    row=dict(neural=dict(counts=dict(rolling_element_count=8)),geometry=dict(features=dict(
        visible_ball_count=dict(value=3,confidence=.62))))
    assert fused(row,.7)=={"rolling_element_count":8}
    assert fused(row,.5)=={"rolling_element_count":8,"visible_ball_count":3}
