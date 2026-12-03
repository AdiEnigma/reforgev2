"""On-demand higher-resolution RGB, feature or camera depth diagnostics."""
import argparse
import gzip
import json
from pathlib import Path
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"python-engine")]
import cadquery as cq
from PIL import Image
from ml.preprocessing.pipeline import DATA
from ml.preprocessing.geometry.inspect_shape import triangulate
from ml.preprocessing.rendering.views import render

def main():
    p=argparse.ArgumentParser()
    p.add_argument("component")
    p.add_argument("--view",type=int,default=6)
    p.add_argument("--resolution",type=int,default=768)
    p.add_argument("--layer",choices=["rgb","object","feature","depth","a4"],default="rgb")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if Path(a.component).name!=a.component or not 32<=a.resolution<=2048: p.error("Invalid component or resolution")
    r=json.loads((DATA/"processed/annotations"/(a.component+".json")).read_bytes())
    c=r["component"]
    with tempfile.TemporaryDirectory() as tmp:
        step=Path(tmp)/"part.step"
        step.write_bytes(gzip.decompress((DATA/c["step"]).read_bytes()))
        rec=c["recipe"] or c["feature_model"]
        mesh=triangulate(cq.importers.importStep(str(step)).val(),rec)
    im=r["images"][a.view]
    outputs=render(mesh,rec,im["rendering_seed"],a.view,a.resolution,r["settings"]["renderer"])
    Image.fromarray(outputs[["rgb","object","feature","depth","a4"].index(a.layer)]).save(a.output)

if __name__=="__main__": main()

