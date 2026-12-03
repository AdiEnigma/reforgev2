import copy
import json
from pathlib import Path
import sys
import time

import pytest
from ml.preprocessing import pipeline
from ml.preprocessing.validation.audit import audit_record,schema_validators
from ml.preprocessing.validation.families import cluster
from scripts import prepare_dataset as cli

def test_isolated_pinned_environment():
    from importlib.metadata import distributions
    root=pipeline.ROOT
    assert Path(sys.prefix).resolve()==(root/".venv").resolve()
    assert sys.version_info[:2]==(3,11)
    installed={d.metadata["Name"].lower():d.version for d in distributions()}
    for line in (root/"requirements.txt").read_text().splitlines():
        name,version=line.split("==")
        assert installed[name.lower()]==version
    import cadquery,cv2,numpy,vtk,numba,jsonschema
    for mod in (cadquery,cv2,numpy,vtk,numba,jsonschema):
        assert Path(mod.__file__).resolve().is_relative_to(root/".venv")

def test_resume_preserves_verified_component(tmp_path,monkeypatch):
    monkeypatch.setattr(cli,"DATA",tmp_path)
    monkeypatch.setattr(pipeline,"DATA",tmp_path)
    monkeypatch.setattr(cli,"RESULTS",tmp_path/"reports")
    tmp_path.joinpath(".work").mkdir()
    args=cli.parser().parse_args(["--tier","pilot","--samples-per-category","0","--unknown-count","1",
                                  "--workers","1","--views-per-model","1","--resolution","64","--renderer","cpu"])
    # Execute synchronously to use a real in-memory isolated dataset root.
    class SerialPool:
        def __init__(self,*args): pass
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def map(self,f,jobs): return map(f,jobs)
    monkeypatch.setattr(cli.concurrent.futures,"ProcessPoolExecutor",SerialPool)
    def finalize(**kwargs): return 0
    assert cli.generate(args,time.monotonic(),0,1,finalize)==0
    file=tmp_path/"processed/annotations/unknown-00000.json"
    timestamp=file.stat().st_mtime_ns
    args.resume=True
    assert cli.generate(args,time.monotonic(),0,1,finalize)==0
    assert file.stat().st_mtime_ns==timestamp
    row=json.loads(file.read_bytes())
    rgb=tmp_path/row["images"][0]["rgb"]
    original=rgb.read_bytes()
    rgb.write_bytes(b"corrupt")
    assert cli.generate(args,time.monotonic(),0,1,finalize)==0
    assert rgb.read_bytes()==original

def test_near_duplicate_grouping_across_splits():
    from ml.preprocessing.pipeline import DATA
    row=json.loads((DATA/"processed/annotations/flange-00001.json").read_bytes())
    a=row["component"]
    b=copy.deepcopy(a)
    b.update(component_id="z-copy",family="new",split="test")
    b["verified_parameters"]["thickness"]+=.01
    assignments,pairs=cluster([a,b])
    assert len(pairs)==1
    assert assignments[a["component_id"]]==assignments[b["component_id"]]

def test_corrupt_mask_rejected():
    row=json.loads((pipeline.DATA/"processed/annotations/bracket-00000.json").read_bytes())
    im=row["images"][0]
    with pytest.raises(ValueError,match="integrity"):
        audit_record(row,schema_validators(),{im["object_mask"]:b"corrupted"})

def test_ambiguous_abc_example_has_no_training_assignment():
    folder=pipeline.DATA/"raw/abc"
    evidence=json.loads((folder/"inspection.json").read_bytes())
    assert evidence["assignment"] is None and evidence["reason"]
    selected=json.loads((pipeline.DATA/"processed/annotations/flange-00011.json").read_bytes())["component"]
    if selected["source"]=="abc":
        assert selected["recipe"] is None and selected["nominal_parameters"]=={}
        assert selected["provenance"]["source_sha256"] and selected["verified_parameters"]["hole_count"]>=3

