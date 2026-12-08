"""Phase 2 v1 output vocabulary. Values are decoded in the category's CAD frame."""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

from ml.datasets.loader import CLASSES, SEMANTICS

ROOT = Path(__file__).resolve().parents[2]
REGISTRY_VERSION = "2.0.0"

SUBTYPES = {
    "spur_gear": ("standard", "hubbed", "keyway", "webbed"),
    "flange": ("plain", "raised_face", "hubbed"),
    "stepped_shaft": ("two_stage", "three_stage", "multi_stage", "grooved", "keyway"),
    "bracket": ("L", "U", "gusseted", "slotted"),
    "bearing": ("open", "shielded"),
    "plate_with_holes": ("rectangular", "circular", "rounded", "irregular", "slotted"),
    "unknown": ("hex_nut", "cup", "knob", "bolt", "pulley", "spring", "housing"),
}

# XY positions use canonical polar order. Padding does not denote an actual hole.
def hole_slots(n):
    return tuple(f"hole_centers[{i}].{axis}" for i in range(n) for axis in ("x", "y"))

def stage_slots(name):
    return tuple(f"{name}[{i}]" for i in range(8))

CATEGORY_RATIOS = {
    "spur_gear": ("outer_diameter","bore_diameter","face_width","hub_diameter","hub_length",
                 "keyway_width","keyway_depth","hole_diameter","web_pitch_circle_diameter"),
    "flange": ("outer_diameter","bore_diameter","thickness","hole_diameter","pitch_circle_diameter",
               "hub_diameter","hub_height","raised_face_diameter","raised_face_height"),
    "stepped_shaft": ("total_length", *stage_slots("stage_diameters"), *stage_slots("stage_lengths"),
                      "groove_z","groove_depth","groove_width","keyway_z","keyway_depth","keyway_length","keyway_width"),
    "bracket": ("length","width","height","thickness","hole_diameter",*hole_slots(2),"slot_width","slot_length",
                "rib_length","rib_width","rib_height"),
    "bearing": ("outer_diameter","inner_diameter","width","inner_ring_od","outer_ring_id","rolling_element_diameter","pitch_diameter"),
    "plate_with_holes": ("length","width","outer_diameter","thickness","hole_diameter",*hole_slots(4),"corner_radius","slot_width","slot_length"),
    "unknown": (),
}
CATEGORY_RATIOS = {k: (*v,"reference_chord_ratio") if v else () for k,v in CATEGORY_RATIOS.items()}
RATIO_NAMES = tuple(dict.fromkeys(name for cat in CLASSES for name in CATEGORY_RATIOS[cat]))
COUNT_RANGES = {"tooth_count": (20,38), "hole_count": (1,12), "stage_count": (2,8), "rolling_element_count": (7,12)}
DISCRETE_NAMES = tuple(COUNT_RANGES)
CATEGORY_COUNTS = {
    "spur_gear": ("tooth_count","hole_count"), "flange": ("hole_count",), "stepped_shaft": ("stage_count",),
    "bracket": ("hole_count",), "bearing": ("rolling_element_count",), "plate_with_holes": ("hole_count",), "unknown": (),
}
FEATURES = {
    "spur_gear": ("teeth","gear_face","bore","hub","keyway","hole"),
    "flange": ("flange_face","rim","bore","hole","raised_face","hub"),
    "stepped_shaft": ("stage","groove","keyway"), "bracket": ("base","upright","hole","slot","gusset"),
    "bearing": ("inner_ring","outer_ring","ball","shield"), "plate_with_holes": ("plate_surface","hole","slot"),
    "unknown": ("body",),
}
DEPENDENCY = {
    "bore_diameter":"bore","hub_diameter":"hub","hub_length":"hub","hub_height":"hub","raised_face_diameter":"raised_face",
    "raised_face_height":"raised_face","inner_diameter":"inner_ring","inner_ring_od":"inner_ring","outer_ring_id":"outer_ring",
    "pitch_circle_diameter":"hole","web_pitch_circle_diameter":"hole","hole_diameter":"hole","hole_count":"hole",
    "rolling_element_count":"ball","rolling_element_diameter":"ball","pitch_diameter":"ball","tooth_count":"teeth",
    "corner_radius":"plate_surface","stage_count":"stage",
}
for prefix, feature in (("groove_", "groove"),("keyway_", "keyway"),("rib_", "gusset"),("slot_", "slot"),
                        ("stage_", "stage"),("hole_centers", "hole")):
    DEPENDENCY.update({k:feature for k in RATIO_NAMES if k.startswith(prefix)})

def registry_document():
    return dict(version=REGISTRY_VERSION,classes=CLASSES,semantics=SEMANTICS,subtypes=SUBTYPES,ratio_names=RATIO_NAMES,
                discrete_names=DISCRETE_NAMES,category_ratios=CATEGORY_RATIOS,category_counts=CATEGORY_COUNTS,
                ratio_specs={n:dict(units="1",value_range=([-1,1] if n.startswith("hole_centers") else [0,1.75]),
                                    normalize="physical value in mm / largest measured XYZ bounding dimension",
                                    shape=[],feature_dependency=DEPENDENCY.get(n)) for n in RATIO_NAMES},
                count_specs={k:dict(units="1",value_range=v,normalize="integer",shape=[],feature_dependency=DEPENDENCY[k])
                             for k,v in COUNT_RANGES.items()},
                reference_chord_ratio="3D physical surface chord divided by largest dimension; supervised only for manual surface-chord views",
                hole_order="ascending atan2(y,x), then radius in the CAD XY plane; off-axis regular bolt patterns use count and pitch circle diameter",
                sequences="shaft stages in ascending CAD +Z order; padded slots always masked",
                feature_keypoints="one visible CAD surface keypoint for each semantic class, selecting the lexicographically first visible feature instance",
                derived_gear_parameters="For standard unshifted gears derive module, pitch diameter and root diameter from outer diameter and tooth count. Pressure angle lacks variation and is not a learned target.",
                regression_normalizer="identity after division by largest bounding dimension; no validation or test statistics")

def manifest_digest(root):
    root=Path(root)
    h=hashlib.sha256()
    for p in (root/"manifests/all.jsonl",*(root/"splits"/(s+".jsonl") for s in ("train","validation","test"))):
        h.update(p.relative_to(root).as_posix().encode())
        h.update(p.read_bytes())
    return h

@lru_cache(maxsize=2)
def release_fingerprint(root=None, phase2b=False):
    """Hash the actual split manifests and component records, including asset checksums."""
    data=Path(root) if root else ROOT/"ml/datasets"
    h=manifest_digest(data)
    for line in (data/"manifests/all.jsonl").read_bytes().splitlines():
        rel=json.loads(line)["annotation"]
        h.update(rel.encode())
        h.update(hashlib.sha256((data/rel).read_bytes()).digest())
    if phase2b:
        from ml.datasets.loader import PHASE2B_BASE, PHASE2B_TRAIN
        if (data/PHASE2B_BASE).read_text()!=h.hexdigest():
            raise ValueError("Phase 2B was prepared for a different base release")
        overlay = (data/PHASE2B_TRAIN).read_bytes()
        h.update(overlay)
        for line in overlay.splitlines():
            rel=json.loads(line)["annotation"]
            h.update(hashlib.sha256((data/rel).read_bytes()).digest())
    return h.hexdigest()

