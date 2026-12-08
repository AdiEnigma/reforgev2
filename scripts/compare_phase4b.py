"""Compare two completed analytical evaluations without running inference again."""
import argparse
import json
from pathlib import Path
from evaluate_model import regression


def read(folder, name):
    return json.loads((folder / (name+".json")).read_bytes())


def compare(base, hybrid, split):
    records, parameters, reports = [], [], []
    for folder in (base, hybrid):
        reports.append(read(folder, split+"_metrics"))
        rows = read(folder, "reconstruction_metrics")["records"]
        records.append({(r["component_id"],r["mode"]):r for r in rows})
        parameters.append(read(folder, "matched_parameter_errors"))
    if records[0].keys()!=records[1].keys() or parameters[0].keys()!=parameters[1].keys():
        raise ValueError("Evaluation cohorts differ")
    def status(row):
        if row["status"]=="failed":
            return "failed"
        return row["reconstruction_status"] if row["step_exported"] else "insufficient_evidence"
    result = regression(*records,*parameters,status,labels=("phase2b","phase4b"))
    result["checkpoints"] = [r["checkpoint_id"] for r in reports]
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("base",type=Path)
    parser.add_argument("hybrid",type=Path)
    parser.add_argument("--split",choices=["test","validation"],required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    result=compare(args.base,args.hybrid,args.split)
    with args.output.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
