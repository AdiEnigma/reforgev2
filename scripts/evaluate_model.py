import argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ml.evaluation.evaluator import evaluate

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--split",choices=["test","validation"],default="test")
    p.add_argument("--device",default="cuda")
    p.add_argument("--max-components",type=int)
    p.add_argument("--output-dir",type=Path,default=Path("benchmarks/results/phase2"))
    evaluate(**vars(p.parse_args()))

