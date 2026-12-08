import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ml.evaluation.evaluator import evaluate


def compare(args):
    root=Path("benchmarks/results/phase3b").resolve()
    folder=(args.output_dir or root/args.split).resolve()
    if not folder.is_relative_to(root):
        raise ValueError("Use a comparison output directory under benchmarks/results/phase3b")
    modes=("neural","analytical","optimized")
    records={}
    parameters={}
    runtime={}
    reports={}
    for mode in modes:
        target=folder/mode
        start=time.perf_counter()
        reports[mode]=evaluate(args.checkpoint,args.split,args.device,args.max_components,target,mode,args.cad_per_category,
                               True,args.standard_gear_angle,args.strict_reconstruction,args.smoke_per_category)
        runtime[mode]=time.perf_counter()-start
        records[mode]={(r["component_id"],r["mode"]):r for r in json.loads((target/"reconstruction_metrics.json").read_bytes())["records"]}
        parameters[mode]=json.loads((target/"matched_parameter_errors.json").read_bytes())
    baseline=Path("benchmarks/results/phase3")/("test-expanded" if args.cad_per_category==10 else "test")
    baseline_modes={}
    if args.split=="test":
        for mode in modes:
            target=baseline/mode
            old=json.loads((target/"test_metrics.json").read_bytes())
            if old["checkpoint_id"]!=reports[mode]["checkpoint_id"]:
                continue
            label="phase3a_"+mode
            baseline_modes[mode]=label
            records[label]={(r["component_id"],r["mode"]):r for r in json.loads((target/"reconstruction_metrics.json").read_bytes())["records"]}
            parameters[label]=json.loads((target/"matched_parameter_errors.json").read_bytes())
    result={"evaluation_wall_seconds":runtime,"matched_cad":{},"matched_parameters":{},"phase3a_regression":{}}
    for calibration in ("calibrated_multi","uncalibrated_multi"):
        for units in ("normalized","metric_mm"):
            ids=[k for k in records["neural"] if k[1]==calibration and all(units in records[m][k] for m in modes)]
            result["matched_cad"][calibration+"/"+units]=dict(component_ids=[k[0] for k in ids],
                means={m:{name:float(np.mean([records[m][k][units][name] for k in ids]))
                          for name in records[m][ids[0]][units]} if ids else {} for m in modes})
    for kind in ("physical_mm","counts","ratios"):
        slots=[(cid,k) for cid,row in parameters["neural"].items() for k in row.get(kind,{})
               if all(k in parameters[m][cid].get(kind,{}) for m in modes)]
        result["matched_parameters"][kind]=dict(components=len({cid for cid,_ in slots}),n=len(slots),
            mae={m:float(np.mean([parameters[m][cid][kind][k] for cid,k in slots])) if slots else None for m in modes})
    for mode,previous in baseline_modes.items():
        status=lambda r: "approximate" if r["step_exported"] and r["reconstruction_status"]=="candidate" else (
            r["reconstruction_status"] if r["step_exported"] else "insufficient_evidence")
        result["phase3a_regression"][mode]=regression(records[previous],records[mode],parameters[previous],parameters[mode],status)
    (folder/"comparison.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")


def regression(old,new,old_params,new_params,status,labels=("phase3a","phase3b")):
    from collections import Counter
    comparison={}
    for calibration in ("calibrated_multi","uncalibrated_multi"):
        ids=sorted(k for k in old.keys() & new.keys() if k[1]==calibration)
        pairs=tuple(zip(labels,(old,new)))
        group=dict(attempted_in_both=len(ids),component_ids=[k[0] for k in ids])
        group["statuses"]={name:dict(Counter(status(records[k]) for k in ids)) for name,records in pairs}
        for units in ("normalized","metric_mm"):
            matched=[k for k in ids if all(r[k].get(units,{}).get("volumetric_iou") is not None for r in (old,new))]
            group[units]=dict(n=len(matched),matched_iou={name:float(np.mean([records[k][units]["volumetric_iou"] for k in matched]))
                              if matched else None for name,records in pairs},
                              iou_across_attempts={name:sum(records[k].get(units,{}).get("volumetric_iou",0.) or 0. for k in ids)/len(ids)
                                                   if ids else None for name,records in pairs})
        comparison[calibration]=group
    for kind in ("physical_mm","counts","ratios"):
        slots=[(cid,k) for cid,row in new_params.items() for k in row.get(kind,{})
               if k in old_params.get(cid,{}).get(kind,{})]
        comparison[kind]=dict(n=len(slots),mae={name:float(np.mean([params[cid][kind][k] for cid,k in slots])) if slots else None
                                for name,params in zip(labels,(old_params,new_params))})
        if kind=="counts":
            comparison[kind]["exact"]={name:float(np.mean([params[cid][kind][k]==0 for cid,k in slots])) if slots else None
                                       for name,params in zip(labels,(old_params,new_params))}
    return comparison


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--split",choices=["test","validation"],default="test")
    p.add_argument("--device",default="cuda")
    p.add_argument("--max-components",type=int)
    p.add_argument("--output-dir",type=Path)
    p.add_argument("--compare-phase3b","--compare-phase3",dest="compare_phase3",action="store_true")
    p.add_argument("--solver",choices=("neural","analytical","optimized"),default="analytical")
    p.add_argument("--standard-gear-angle",type=float)
    p.add_argument("--strict-reconstruction",action="store_true")
    p.add_argument("--cad-per-category",type=int,default=2)
    p.add_argument("--smoke-per-category",type=int,help="Limit inference to a deterministic sample per supported category.")
    args=p.parse_args()
    if args.smoke_per_category is not None and args.smoke_per_category<1:
        p.error("--smoke-per-category must be positive")
    if args.compare_phase3:
        compare(args)
    else:
        evaluate(args.checkpoint,args.split,args.device,args.max_components,args.output_dir or Path("benchmarks/results/phase3b")/args.split/args.solver,
                 args.solver,args.cad_per_category,True,args.standard_gear_angle,args.strict_reconstruction,args.smoke_per_category)
