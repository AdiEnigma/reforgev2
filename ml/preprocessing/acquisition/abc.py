"""Bounded acquisition of the official single STEP example, for geometric review."""
import hashlib
import json
import urllib.request
from pathlib import Path
import cadquery as cq

BASE = "https://deep-geometry.github.io/abc-dataset/data/"
MODEL = "00000050_80d90bfdd2e74e709956122a_step_000"

def acquire(root, budget):
    folder = root / "raw" / "abc"
    folder.mkdir(parents=True, exist_ok=True)
    filename = folder / (MODEL + ".step")
    url = BASE + filename.name
    if not filename.exists():
        with urllib.request.urlopen(url, timeout=18) as response:
            data = response.read(min(4_000_000, budget) + 1)
        if len(data) > min(4_000_000, budget):
            raise ValueError("Individual STEP exceeds acquisition allowance")
        filename.write_bytes(data)
    shape = cq.importers.importStep(str(filename)).val()
    faces = shape.Faces()
    from collections import Counter
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    cylinders = []
    for f in faces:
        if f.geomType() == "CYLINDER":
            cyl = BRepAdaptor_Surface(f.wrapped).Cylinder()
            axis = cyl.Axis()
            cylinders.append(dict(radius=cyl.Radius(), origin=axis.Location().Coord(),
                                  direction=axis.Direction().Coord()))
    report = dict(model=MODEL, source_url=url, sha256=hashlib.sha256(filename.read_bytes()).hexdigest(),
                  license="Creator retains copyright. ABC refers to Onshape terms 1.g.ii.",
                  valid=shape.isValid(), solids=len(shape.Solids()), cylinders=cylinders,
                  surfaces=Counter(f.geomType() for f in faces),
                  edges=Counter(e.geomType() for e in shape.Edges()), assignment=None,
                  reason="No independently verified supported-category assignment for this example.")
    (folder / "inspection.json").write_text(json.dumps(report, indent=2))
    return report

if __name__ == "__main__":
    print(acquire(Path("ml/datasets"), 4_000_000)["reason"])

