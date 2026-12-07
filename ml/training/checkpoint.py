import os
from pathlib import Path
import torch
from ml.models.multitask import MultiTaskModel
from ml.models.parameter_registry import REGISTRY_VERSION
from ml.datasets.loader import CLASSES,SEMANTICS

def atomic_save(data,path):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".partial")
    torch.save(data,tmp)
    os.replace(tmp,path)

def load_model(path,device="cpu"):
    ck=torch.load(path,map_location="cpu",weights_only=False)
    if tuple(ck["classes"])!=CLASSES or tuple(ck["semantics"])!=SEMANTICS or ck["registry_version"]!=REGISTRY_VERSION:
        raise ValueError("Checkpoint vocabulary mismatch")
    model=MultiTaskModel(ck["config"])
    model.load_state_dict(ck["model"])
    return model.to(device).eval(),ck

