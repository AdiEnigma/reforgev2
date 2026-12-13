"""Four-class preparation and opt-in training over the frozen 4D/4E release."""
from collections import Counter, defaultdict
import io
import json
import random
import zipfile

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
import yaml

from ml.datasets.loader import CLASSES, SEMANTICS
from ml.datasets.torch_adapter import TorchComponentDataset
from ml.datasets.phase4d import sample
from ml.inference.preprocessing import preprocess_image
from ml.models.multitask import MultiTaskModel
from ml.models.losses import multitask_loss
from ml.models.parameter_registry import REGISTRY_VERSION
from ml.scope import TRAIN_CLASSES
from ml.training.checkpoint import atomic_save
from ml.vision4e.data import DATA, CACHE, manifest

ROOT = DATA.parents[1]


def classification_weight(row, provisional=.35):
    if (row.get("category") not in TRAIN_CLASSES
            or not row.get("availability", {}).get("classification", False)
            or row.get("ambiguous", False) or row.get("rejected", False)):
        return 0.
    return 1. if row.get("verified", False) else provisional


def cache_index():
    result = {}
    for path in sorted(CACHE.glob("*.zip")):
        with zipfile.ZipFile(path) as z:
            meta = json.loads(z.read("metadata.json"))
            if meta["model"][0] != "facebook/sam2.1-hiera-small" or "depth" in meta:
                continue
            names = set(z.namelist())
            for j, item in enumerate(meta["objects"]):
                if item["id"] in result:
                    raise ValueError("Duplicate default cache object")
                result[item["id"]] = (path, j, item, f"{j}-crop.jpg" in names)
    return result


class HybridDataset(Dataset):
    def __init__(self, split="train", cfg=None, cache=None):
        self.cfg = cfg or yaml.safe_load((ROOT/"configs/training/phase4f.yaml").read_text())
        self.split = split
        self.epoch = 0
        self.cache = cache if cache is not None else cache_index()
        self.excluded = Counter()
        self.synthetic = TorchComponentDataset(split, resolution=self.cfg["resolution"],
            crop_resolution=self.cfg["crop_resolution"], augment=split=="train", seed=self.cfg["seed"])
        rows = manifest("synthetic-"+split)
        self.synthetic.base.index = rows
        self.rows = []
        self.pools = defaultdict(list)
        for domain in ("synthetic", "real"):
            for ci, row in enumerate(rows if domain=="synthetic" else manifest("real-"+split)):
                if not classification_weight(row, self.cfg["provisional_weight"]):
                    self.excluded[domain] += 1
                    continue
                if domain=="real" and row["id"] not in self.cache:
                    raise ValueError("Missing Phase 4E cache; preparation never regenerates it")
                i = len(self.rows)
                self.rows.append((domain, ci, row))
                self.pools[domain, row["category"]].append(i)
        # Target shapes come from the existing engineering adapter, never model inputs.
        self.template = self.synthetic[0]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        i, view = key if isinstance(key, tuple) else (key, 0)
        domain, ci, row = self.rows[i]
        if domain=="synthetic":
            b = self.synthetic[(self.epoch, ci*8+view)]
            engineering = row["category"] != "unknown"
            b["engineering_category"] = b["category"].clone()
            b["engineering"] = torch.tensor(engineering)
            b["object_weight"] = torch.tensor(1.)
        else:
            b = {k: torch.zeros_like(v) for k,v in self.template.items()}
            path, j, item, has_crop = self.cache[row["id"]]
            with zipfile.ZipFile(path) as z:
                if has_crop:
                    rgb = np.array(Image.open(io.BytesIO(z.read(f"{j}-crop.jpg"))).convert("RGB"))
                else:
                    rgb = sample(DATA, row)["inputs"]["rgb"]
                good_mask = has_crop and not item["flags"] and "transform" in item
                mask = np.zeros(rgb.shape[:2], np.float32)
                if good_mask:
                    original = cv2.imdecode(np.frombuffer(z.read(f"{j}.png"), np.uint8), 0)
                    mask = cv2.warpAffine((original>0).astype(np.float32), np.array(item["transform"]),
                                          (rgb.shape[1],rgb.shape[0]), flags=cv2.INTER_NEAREST)
            if self.split=="train":
                rng = np.random.default_rng([self.cfg["seed"], self.epoch, i, view])
                if rng.random()<.5:
                    rgb = rgb[:,::-1].copy(); mask = mask[:,::-1].copy()
                rgb = np.uint8(np.clip(rgb.astype(np.float32)*rng.uniform(.85,1.15)
                                      +rng.uniform(-8,8)+rng.normal(0,1,rgb.shape),0,255))
                if rng.random()<.15:
                    rgb = cv2.GaussianBlur(rgb,(3,3),.5)
            inputs = preprocess_image(rgb, resolution=self.cfg["resolution"],
                                      crop_resolution=self.cfg["crop_resolution"])
            # Cached object crop is already localized; avoid a second RGB proposal.
            inputs["crop"] = F.interpolate(inputs["full"][None],
                size=(self.cfg["crop_resolution"],)*2, mode="bilinear", align_corners=False)[0]
            b.update(inputs)
            b["object_mask"] = torch.from_numpy(cv2.resize(mask,(self.cfg["resolution"],)*2,interpolation=cv2.INTER_NEAREST))
            b["semantic"].fill_(255)
            b["subtype"].fill_(-1)
            b["engineering_category"] = torch.tensor(CLASSES.index(row["category"]))
            b["engineering"] = torch.tensor(False)
            b["object_weight"] = torch.tensor(self.cfg["mask_weight"] if good_mask else 0.)
        b["category"] = torch.tensor(TRAIN_CLASSES.index(row["category"]))
        b["class_weight"] = torch.tensor(classification_weight(row,self.cfg["provisional_weight"]))
        b["real"] = torch.tensor(domain=="real")
        return b

    def sequence(self, epoch):
        """Equal domain/class cells; at most two draws per object/component per epoch."""
        self.epoch = epoch
        rng = random.Random(self.cfg["seed"]+epoch)
        cells = [(d,c) for d in ("real","synthetic") for c in TRAIN_CLASSES]
        cap = self.cfg["max_repeats"]
        if not 1 <= cap <= 8 or any(not self.pools[k] for k in cells):
            raise ValueError("All eight sampling cells and a repetition cap in [1,8] required")
        quota = min(len(self.pools[k])*cap for k in cells)
        seq = []
        for k in cells:
            pool = self.pools[k].copy()
            rng.shuffle(pool)
            views = {i:rng.sample(range(8),cap) for i in pool}
            for n in range(quota):
                i = pool[n%len(pool)]
                seq.append((i,views[i][n//len(pool)]))
        rng.shuffle(seq)
        return seq


def initialize(cfg, checkpoint=None):
    ck = torch.load(checkpoint or ROOT/cfg["init_checkpoint"], map_location="cpu", weights_only=False)
    if (tuple(ck["classes"])!=CLASSES or tuple(ck["semantics"])!=SEMANTICS
            or ck["registry_version"]!=REGISTRY_VERSION):
        raise ValueError("Incompatible legacy checkpoint")
    model = MultiTaskModel(cfg)
    model.load_state_dict(ck["model"], strict=True)
    model.category = nn.Linear(model.category.in_features,len(TRAIN_CLASSES))
    return model


def loss(out, b):
    ce = F.cross_entropy(out["category"].float(),b["category"],reduction="none")
    parts = {"category": (ce*b["class_weight"]).sum()/(b["class_weight"]>0).sum().clamp_min(1)}
    # Keep the legacy expert order intact; only classification uses the four-class map.
    eng = b["engineering"]
    if eng.any():
        eo = {k:v[eng] for k,v in out.items()}
        eb = {k:v[eng] for k,v in b.items()}
        eb["category"] = eb["engineering_category"]
        eo["category"] = eo["category"].new_zeros((int(eng.sum()),len(CLASSES)))
        value, _ = multitask_loss(eo,eb,weights={"category":0.,"object":0.},balanced=True)
        parts["engineering"] = value
    logits = out["object"].float()
    target = F.interpolate(b["object_mask"][:,None].float(),size=logits.shape[-2:],mode="area")
    prob = logits.sigmoid()
    dice = 1-(2*(prob*target).sum((1,2,3))+1)/((prob+target).sum((1,2,3))+1)
    per = F.binary_cross_entropy_with_logits(logits,target,reduction="none").mean((1,2,3))+dice
    # Divide by available examples, so provisional mask confidence reduces its contribution.
    parts["object"] = (per*b["object_weight"]).sum()/(b["object_weight"]>0).sum().clamp_min(1)
    return sum(parts.values()), parts


def optimizer(model,cfg):
    head = list(model.category.parameters())
    ids = {id(p) for p in head}
    return torch.optim.AdamW([
        {"params":[p for p in model.parameters() if id(p) not in ids],"lr":cfg["backbone_lr"]},
        {"params":head,"lr":cfg["head_lr"]}],weight_decay=cfg["weight_decay"])


def macro_f1(confusion):
    c = confusion.float()
    return float((2*c.diag()/(c.sum(0)+c.sum(1)).clamp_min(1)).mean())


def main():
    from ml.training.phase4f_run import main as run_main
    return run_main()
if __name__=="__main__":
    main()
