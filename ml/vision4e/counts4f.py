"""Reproduce the selected checkpoint's validation count metric by target."""
import json
from collections import defaultdict
import torch
from torch.utils.data import DataLoader
from ml.training.phase4f import HybridDataset, ROOT
from ml.training.phase4f_run import validation_sequence
from ml.models.parameter_registry import DISCRETE_NAMES
from ml.datasets.loader import CLASSES
from .four_class import load


@torch.inference_mode()
def breakdown():
    ck = torch.load(ROOT/"ml/checkpoints/phase4f/best.pt",map_location="cpu",weights_only=False)
    cfg = ck["config"]
    ds = HybridDataset("validation",cfg)
    model = load(ROOT/"ml/checkpoints/phase4f/best.pt","cuda").model
    tally = defaultdict(lambda:[0,0])
    for b in DataLoader(ds,batch_size=cfg["batch_size"],sampler=validation_sequence(ds),num_workers=2):
        with torch.autocast("cuda",dtype=torch.bfloat16):
            out=model(*(b[k].cuda() for k in ("full","crop","evidence")))
        pred=out["counts"].argmax(-1).cpu()
        for i,j in (b["count_mask"].bool() & b["engineering"][:,None]).nonzero().tolist():
            cat=int(b["engineering_category"][i])
            values=tally[CLASSES[cat]+"/"+DISCRETE_NAMES[j]]
            values[0]+=int(pred[i,cat,j]==b["counts"][i,j])
            values[1]+=1
    return dict(tally)


if __name__=="__main__": print(json.dumps(breakdown()))
