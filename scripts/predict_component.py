import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ml.inference.predictor import Predictor

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--image",nargs="+",action="extend",required=True)
    p.add_argument("--device",default="cpu")
    p.add_argument("--calibration-json",type=Path)
    p.add_argument("--reference-feature")
    p.add_argument("--reference-value",type=float)
    p.add_argument("--reference-unit",default="mm")
    p.add_argument("--output-dir",type=Path)
    p.add_argument("--solver",choices=("neural","analytical","optimized"),default="analytical")
    p.add_argument("--strict-reconstruction",action="store_true",help="Require confirmed gear profile and observed keyway dimensions.")
    p.add_argument("--standard-gear-angle",type=float,help="Confirm standard unshifted full-depth involute gear geometry and pressure angle in degrees.")
    p.add_argument("--step",type=Path)
    a=p.parse_args()
    e=None
    if a.calibration_json:
        e=json.loads(a.calibration_json.read_text(encoding="utf8"))
        if isinstance(e,dict): e=[e]
    if a.reference_feature or a.reference_value is not None:
        if e or not(a.reference_feature and a.reference_value): p.error("Supply a complete manual reference or calibration JSON.")
        e=[dict(scenario="manual",feature_id=a.reference_feature,value=a.reference_value,units=a.reference_unit)]+[{}]*(len(a.image)-1)
    model=Predictor.from_checkpoint(a.checkpoint,a.device)
    model.solver_mode=a.solver
    model.standard_gear_angle=a.standard_gear_angle
    model.strict_reconstruction=a.strict_reconstruction
    result=model.predict(a.image,e,a.output_dir)
    if a.step:
        from ml.inference.cad_export import export_prediction
        result["step_exported"]=False
        try: shape=export_prediction(result,a.step)
        except ValueError as exc: result["warnings"].append(f"STEP export failed: {exc}")
        else: result.update(step_exported=True,step_path=str(a.step),solid_count=len(shape.Solids()))
    body=json.dumps(result,indent=2,allow_nan=False)
    if a.output_dir: (a.output_dir/"prediction.json").write_text(body,encoding="utf8")
    print(body)
    if a.step and not result["step_exported"]: raise SystemExit(2)

if __name__=="__main__":main()

