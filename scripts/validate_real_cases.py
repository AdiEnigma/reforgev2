import json
from pathlib import Path
from jsonschema import validate
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]

def check(folder):
    schema=json.loads((ROOT/"configs/schemas/RealWorldCase.json").read_bytes())
    cases=list(folder.glob("*/case.json"))
    for case in cases:
        data=json.loads(case.read_bytes())
        validate(data,schema)
        for photo in data["photos"]:
            path=(case.parent/photo["original"]).resolve()
            if not path.is_relative_to(case.parent.resolve()): raise ValueError("Photo outside case")
            with Image.open(path) as image: image.verify()
        if data.get("reference_step"):
            path=(case.parent/data["reference_step"]).resolve()
            if not path.is_relative_to(case.parent.resolve()) or not path.is_file(): raise ValueError("Missing reference STEP")
    return len(cases)

if __name__=="__main__":
    print(check(ROOT/"benchmarks/real_world"),"photographic benchmark cases")

