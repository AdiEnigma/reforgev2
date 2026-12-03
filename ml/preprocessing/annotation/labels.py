"""Explicit availability masks for the supported parameter and semantic vocabularies."""
from functools import lru_cache
from cad.generators.components import sample

FEATURES={
    "spur_gear":("gear_face","teeth","bore","hub","keyway","hole"),
    "flange":("flange_face","rim","bore","hole","raised_face","hub"),
    "stepped_shaft":("stage","groove","keyway"),
    "bracket":("base","upright","hole","slot","gusset"),
    "bearing":("inner_ring","outer_ring","ball","shield"),
    "plate_with_holes":("plate_surface","hole","slot"),
    "unknown":("body",)
}
OPTIONAL={"hub_diameter":"hub","hub_length":"hub","hub_height":"hub","raised_face_diameter":"raised_face",
          "raised_face_height":"raised_face","keyway_width":"keyway","keyway_length":"keyway","keyway_z":"keyway",
          "keyway_depth":"keyway","slot_length":"slot","slot_width":"slot","groove_width":"groove",
          "groove_depth":"groove","groove_z":"groove","rib_height":"gusset","rib_length":"gusset","rib_width":"gusset"}

@lru_cache(maxsize=7)
def parameters(category):
    if category=="unknown": return ()
    return tuple(sorted({k for i in range(5) for k in sample(category,i,42)["parameters"]}))

def enrich(c):
    cat=c["category"]
    present={f["id"].split("/")[0] for f in c["features"]}
    c["feature_presence"]={f:f in present for f in FEATURES[cat]}
    valid=c["label_valid"]
    status={}
    for k in parameters(cat):
        valid[k]=k in c["verified_parameters"]
        if valid[k]: state="verified"
        elif k in OPTIONAL and OPTIONAL[k] not in present: state="absent"
        elif k=="corner_radius" and c["subtype"]!="rounded": state="absent"
        elif k in c["nominal_parameters"]: state="nominal_only"
        else: state="unavailable"
        status[k]=state
    c["parameter_status"]=status
    return c

