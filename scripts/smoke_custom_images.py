"""Exercise the custom CLI against copies of a saved synthetic component."""
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml.datasets.loader import ComponentDataset


def main():
    source = ROOT/"ml/datasets"
    data = ComponentDataset("test",source)
    index = next(i for i, row in enumerate(data.index) if row["component_id"]=="flange-00009")
    record = data.record(index)
    component = record["component"]
    results = ROOT/"test_results"/"phase4c_smoke"
    results.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="phase4c-") as temp:
        base = Path(temp)
        folder = base/"inputs/flange/specimen"
        (folder/"masks").mkdir(parents=True)
        calibration, cameras = {}, {}
        for i in (0,1,2,5):
            view = record["images"][i]
            name = f"view{i}.webp"
            shutil.copyfile(source/view["rgb"],folder/name)
            sample = data.view(index,i)
            calibration[name] = sample["inputs"]["calibration"]
            cameras[name] = view["camera"]
            for kind in ("semantic","object"):
                mask = sample["targets"][kind+"_mask"].astype(np.uint8)
                Image.fromarray(mask).save(folder/"masks"/f"{name}.{kind}.png")
        params = component["verified_parameters"]
        gt = dict(category="flange", dimensions_mm={k:params[k] for k in ("outer_diameter","bore_diameter","thickness","hole_diameter","pitch_circle_diameter")},
                  feature_counts={"hole_count":params["hole_count"]})
        for name, value in (("ground_truth",gt),("calibration",{"views":calibration}),("cameras",cameras)):
            (folder/(name+".json")).write_text(json.dumps(value))
        (folder/"reference.step").write_bytes(gzip.decompress((source/component["step"]).read_bytes()))

        def run(name, path, category):
            dest = results/name
            subprocess.run([sys.executable,str(ROOT/"scripts/evaluate_custom_images.py"),"--input",str(path),
                            "--output-dir",str(dest)],check=True)
            return dest/category/"specimen"

        single = run("single",folder/"view1.webp","flange")
        multi = run("multi",base/"inputs","flange")
        for p in (folder/"ground_truth.json",folder/"reference.step"):
            p.unlink()
        shutil.rmtree(folder/"masks")
        no_truth = run("without_truth",folder.parent,"flange")
        other = base/"inputs/bearing/specimen"
        other.parent.mkdir()
        folder.rename(other)
        relabeled = run("relabeled",other,"bearing")
        def fingerprints(path):
            files = [path/"predictions.json",*sorted(path.glob("*_mask.png"))]
            return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        assert fingerprints(multi)==fingerprints(no_truth)==fingerprints(relabeled)
        m = json.loads((multi/"metrics.json").read_bytes())
        s = json.loads((single/"metrics.json").read_bytes())
        assert s["view_count"]==1 and s["scale"]=="relative" and m["view_count"]==4
        assert m["reconstruction"]["step_reimport_valid"] and m["reconstruction"]["stl_exported"]
        assert m["geometry"]["physical_mm"] and m["segmentation"]["reference_views"]["semantic"]==4
        print("Verified single and multi-view CLI, identical predictions and masks after reference removal and relabeling, and STEP round-trip.")


if __name__=="__main__":
    main()
