"""Routed dimensions and counts with separate eligible and returned denominators."""
from collections import defaultdict
import re
import numpy as np
from scipy.optimize import linear_sum_assignment

from ml.evaluation.classification import fraction

SLOT = re.compile(r"^([a-z_]+)\[(\d+)\](?:\.(x|y))?$")


def unpack(parameters, key):
    if not parameters:
        return None
    direct = parameters.get(key)
    if direct is not None and np.isscalar(direct):
        return float(direct) if np.isfinite(direct) else None
    match = SLOT.fullmatch(key)
    if not match or parameters.get(match[1]) is None:
        return None
    try:
        val = parameters[match[1]][int(match[2])]
        if match[3]:
            val = val[0 if match[3] == "x" else 1]
        return float(val) if val is not None and np.isfinite(val) else None
    except (IndexError, KeyError, TypeError):
        return None


def match_holes(truth, prediction):
    """Canonical mechanical XY point matching, independent of annotation order."""
    truth_keys = sorted({int(m[2]) for name in truth if (m := SLOT.fullmatch(name)) and m[1] == "hole_centers"})
    target = []
    for i in truth_keys:
        pair = [truth.get(f"hole_centers[{i}].{axis}") for axis in ("x", "y")]
        if all(v is not None for v in pair):
            target.append((i, pair))
    found = []
    for i in range(32):
        pair = [unpack(prediction, f"hole_centers[{i}].{axis}") for axis in ("x","y")]
        if all(v is not None for v in pair):
            found.append(pair)
    mapped = {name: value for name,value in prediction.items() if not name.startswith("hole_centers")}
    if not target or not found: return mapped
    a, b = np.array([v for _,v in target]), np.array(found)
    ri, ci = linear_sum_assignment(np.linalg.norm(a[:,None,:]-b[None,:,:], axis=-1))
    for row,col in zip(ri,ci):
        for axis,val in zip("xy",b[col]):
            mapped[f"hole_centers[{target[row][0]}].{axis}"]=float(val)
    return mapped


class Errors:
    def __init__(self):
        self.eligible = 0
        self.pred = []
        self.true = []

    def add(self, target, pred):
        self.eligible += 1
        if pred is not None and np.isfinite(pred):
            self.true.append(float(target))
            self.pred.append(float(pred))

    def summary(self, kind):
        t, p = np.array(self.true), np.array(self.pred)
        absolute = np.abs(p-t)
        relmask = np.abs(t)>1e-6
        relative = absolute[relmask]/np.abs(t[relmask])
        result=dict(eligible=self.eligible, scored=len(t), coverage=fraction(len(t), self.eligible),
                    missing_rate=fraction(self.eligible - len(t), self.eligible),
                    mae=float(absolute.mean()) if len(t) else None)
        if kind=="counts":
            hits=int((p==t).sum())
            return dict(result, end_to_end_exact=fraction(hits,self.eligible), conditional_exact=fraction(hits,len(t)),
                        max_ae=float(absolute.max()) if len(t) else None)
        smape_denom = np.abs(p) + np.abs(t)
        smape_mask = smape_denom > 1e-6
        smape = float((2.0 * absolute[smape_mask] / smape_denom[smape_mask]).mean() * 100) if smape_mask.any() else None
        result.update(rmse=float(np.sqrt(np.mean(absolute**2))) if len(t) else None,
                      median_ae=float(np.median(absolute)) if len(t) else None,
                      std_ae=float(np.std(absolute)) if len(t) else None,
                      max_ae=float(absolute.max()) if len(t) else None,
                      p95_ae=float(np.percentile(absolute, 95)) if len(t) else None,
                      relative_targets=len(relative),
                      mape_percent=float(relative.mean()*100) if len(relative) else None,
                      smape_percent=smape)
        if kind=="physical_mm":
            result.update(within_mm={str(x):fraction((absolute<=x).sum(),len(t)) for x in (1,2,5)},
                          within_relative={str(x):fraction((relative<=x/100).sum(),len(relative)) for x in (5,10,20)})
        return result


class ParameterMetrics:
    def __init__(self):
        self.total = defaultdict(Errors)
        self.category = defaultdict(lambda:defaultdict(Errors))
        self.parameter = defaultdict(lambda:defaultdict(Errors))

    def add(self, cat, gt, pred, allow_physical=True):
        correct = pred["predicted_category"] == cat and not pred["unknown_rejected"]
        groupings = [("ratios","ratio_parameters"),("counts","discrete_parameters")]
        if allow_physical: groupings.append(("physical_mm","physical_parameters"))
        for kind,key in groupings:
            predictions = pred.get(key,{}) if correct else {}
            if any(k.startswith("hole_centers[") for k in gt[kind]):
                predictions = match_holes(gt[kind],predictions)
            for name,val in gt[kind].items():
                value=unpack(predictions,name)
                for bucket in (self.total[kind],self.category[cat][kind],self.parameter[cat+"/"+name][kind]):
                    bucket.add(val,value)

    def summary(self,detailed=False):
        def summarize(data):
            return {k:v.summary(k) for k,v in data.items()}
        result=summarize(self.total)
        result["per_category"]={c:summarize(group) for c,group in self.category.items()}
        if detailed: result["per_parameter"]={p:summarize(group) for p,group in self.parameter.items()}
        return result


def merge_truth(views):
    combined={k:{} for k in ("ratios","counts","physical_mm")}
    for view in views:
        for k in combined:
            combined[k].update(view[k])
    return combined


def truth_from_tensor(item, component):
    from ml.models.parameter_registry import DISCRETE_NAMES, RATIO_NAMES
    def vector(array):
        return np.asarray(array)
    ratios={name:float(value) for name,value,ok in zip(RATIO_NAMES,vector(item["ratios"]),vector(item["ratio_mask"])) if ok and name!="reference_chord_ratio"}
    counts={name:int(value) for name,value,ok in zip(DISCRETE_NAMES,vector(item["counts"]),vector(item["count_mask"])) if ok}
    dims=component["verified_parameters"].get("bounding_dimensions")
    physical={key:val*max(dims) for key,val in ratios.items()} if dims else {}
    return dict(ratios=ratios,counts=counts,physical_mm=physical)

