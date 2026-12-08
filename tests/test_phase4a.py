"""Regression checks for imported analytic geometry and genuinely absent targets."""
import cadquery as cq
import numpy as np
import pytest
import torch
from torch.utils.data import default_collate
from cad.generators.components import build,sample
from ml.preprocessing.acquisition.brep import describe,recognize
from ml.datasets.torch_adapter import TorchComponentDataset
from ml.models.multitask import MultiTaskModel
from ml.models.losses import multitask_loss


@pytest.mark.parametrize("category",["spur_gear","bearing","bracket","flange","plate_with_holes","stepped_shaft"])
def test_analytic_category(category):
    shape=build(sample(category,0,42))
    q,cat,sub,parameters,faces=recognize(shape,category.replace("_"," "))
    assert cat==category
    assert len(faces)==len(q.Faces()) and parameters


def test_blind_and_through():
    part=cq.Workplane("XY").box(50,30,8).faces(">Z").workplane().pushPoints([(-10,0)]).hole(4)
    part=part.faces(">Z").workplane().pushPoints([(10,0)]).hole(6,3)
    holes=describe(part.val())["holes"]
    assert sorted((h["kind"],round(h["depth"])) for h in holes)==[("blind",3),("through",8)]


def test_mixed_hole_diameters():
    part=cq.Workplane("XY").box(50,30,4).faces(">Z").workplane().pushPoints([(-10,0)]).hole(4)
    part=part.faces(">Z").workplane().pushPoints([(10,0)]).hole(6)
    _,cat,_,p,faces=recognize(part.val(),"")
    assert cat=="plate_with_holes" and p["hole_count"]==2 and "hole_diameter" not in p
    assert len([f for f in faces if f.startswith("hole/")])==2


def test_saved_partial_batch():
    from ml.preprocessing.phase4a import DATA,PHASE4A_TRAIN
    if not (DATA/PHASE4A_TRAIN).exists(): pytest.skip("requires generated ABC overlay")
    data=TorchComponentDataset(phase4a=True,resolution=64,crop_resolution=64)
    partial=next((i*8 for i,r in enumerate(data.base.index) if r["category"] is None),None)
    if partial is None: pytest.skip("requires unclassified pilot record")
    item=data[partial]
    assert item["category"]==-1 and item["subtype"]==-1 and (item["semantic"]==255).all()
    torch.set_num_threads(2)
    model=MultiTaskModel({"crop_resolution":64}).eval()
    with torch.no_grad():
        for samples in ([item],[data[0],item]):
            batch=default_collate(samples)
            out=model(batch["full"],batch["crop"],batch["evidence"])
            for balanced in (False,True):
                total,losses=multitask_loss(out,batch,balanced=balanced)
                assert torch.isfinite(total)
                if len(samples)==1:
                    assert losses["object"]>0
                    assert all(v==0 for k,v in losses.items() if k!="object")


@pytest.mark.parametrize("cat,index,title,parameter",[
    ("stepped_shaft",3,"shaft","groove_z"),
    ("stepped_shaft",4,"shaft","keyway_z"),
    ("plate_with_holes",4,"plate","slot_length"),
    ("flange",1,"raised face flange","raised_face_height"),
    ("spur_gear",1,"spur gear","hub_diameter"),
    ("spur_gear",2,"spur gear","keyway_depth"),
    ("bracket",2,"bracket","rib_height"),
])
def test_specific_feature(cat,index,title,parameter):
    recipe=sample(cat,index,42)
    _,found,_,p,_=recognize(build(recipe),title)
    assert found==cat
    assert p[parameter]==pytest.approx(recipe["parameters"][parameter],abs=.001)


def test_paired_archive_selection(tmp_path):
    import io
    import tarfile
    import time
    from ml.preprocessing.acquisition.phase4a_chunks import selected
    from ml.preprocessing.acquisition.abc import MODEL
    model=MODEL.split("_")
    archives={}
    for kind in ("meta","step"):
        archive=tmp_path/(kind+".tar")
        if kind=="meta":
            data=f"id: {model[1]}\nname: plate\ncreatedBy: {{name: fixture}}\n".encode()
            name=MODEL.replace("step","metadata")+".yml"
        else:
            data=b"fixture"
            name=MODEL+".step"
        with tarfile.open(archive,"w") as dst:
            item=tarfile.TarInfo(model[0]+"/"+name)
            item.size=len(data)
            dst.addfile(item,io.BytesIO(data))
        archives[kind]=(archive,"fixture","fixture")
    stream=selected(archives,tmp_path,set(),1,time.monotonic()+10)
    path,attr=next(stream)
    assert path.read_bytes()==b"fixture" and attr["creator"]=="fixture"
    assert list(stream)==[] and not path.exists()


def test_http_range_resume(tmp_path,monkeypatch):
    import hashlib
    import io
    import time
    import yaml
    from ml.preprocessing.acquisition import phase4a_chunks as acquisition
    data={kind:kind.encode()*32 for kind in ("step","meta")}
    names={kind:f"abc_0027_{kind}_v00.7z" for kind in data}
    for kind,name in names.items():
        (tmp_path/(kind+"_v00.txt")).write_text(f"https://fixture/{kind} {name}")
    (tmp_path/"size.yml").write_text(yaml.safe_dump({names[k]:len(v) for k,v in data.items()}))
    (tmp_path/"md5.yml").write_text(yaml.safe_dump({names[k]:hashlib.md5(v).hexdigest() for k,v in data.items()}))
    (tmp_path/names["step"]).with_suffix(".partial").write_bytes(data["step"][:16])
    def response(url,deadline,headers):
        kind=url.split("/")[-1]
        offset=16 if kind=="step" else 0
        assert headers==({"Range":"bytes=16-"} if offset else {})
        r=io.BytesIO(data[kind][offset:])
        r.status=206 if offset else 200
        r.headers={"Content-Range":f"bytes {offset}-{len(data[kind])-1}/{len(data[kind])}"}
        return r
    monkeypatch.setattr(acquisition,"request",response)
    stats={"download_bytes":0}
    files=acquisition.chunks(tmp_path,27,1000,8_000_000,time.monotonic()+5,stats)
    assert all(files[k][0].read_bytes()==v for k,v in data.items())
    assert stats["download_bytes"]==sum(map(len,data.values()))-16


def test_absent_metric_evidence(tmp_path):
    from ml.preprocessing.acquisition.brep import read_step
    from ml.preprocessing.phase4a import CACHE,MODEL
    path=tmp_path/"unitless.step"
    # Keep the STEP syntactically valid but remove length from the assigned context.
    data=(CACHE/(MODEL+".step")).read_bytes().replace(b"( #72, #73, #74 )",b"( #73, #74 )")
    path.write_bytes(data)
    shape,_,metric=read_step(path)
    assert shape.isValid() and not metric


@pytest.mark.parametrize("failure",["incomplete","eof","reset","timeout"])
def test_archive_recovers_interrupted_body(tmp_path,monkeypatch,failure):
    from http.client import IncompleteRead
    import io
    from ml.preprocessing.acquisition import phase4a_chunks as acquisition

    data=b"verified archive fixture"
    calls=[]
    class Interrupted(io.BytesIO):
        def read(self,count):
            if failure=="incomplete":
                raise IncompleteRead(data[:4])
            if self.tell()==0:
                return super().read(4)
            if failure=="eof":
                return b""
            raise (ConnectionResetError if failure=="reset" else TimeoutError)("interrupted")
    def request(url,deadline,headers):
        calls.append(headers)
        if len(calls)==1:
            response=Interrupted(data)
            response.status=200
            response.headers={}
        else:
            response=io.BytesIO(data[4:])
            response.status=206
            response.headers={"Content-Range":f"bytes 4-{len(data)-1}/{len(data)}"}
        return response
    monkeypatch.setattr(acquisition,"request",request)
    path,stats=run_archive_fixture(tmp_path,monkeypatch,data,len(data))
    assert path.read_bytes()==data and stats["download_bytes"]==len(data)
    assert calls==[{},{"Range":"bytes=4-"}]


@pytest.mark.parametrize("reject",[200,416])
@pytest.mark.parametrize("budget_enough",[True,False])
def test_archive_range_rejection(tmp_path,monkeypatch,reject,budget_enough):
    import io
    from urllib.error import HTTPError
    from ml.preprocessing.acquisition import phase4a_chunks as acquisition

    data=b"verified archive fixture"
    partial=tmp_path/"fixture.partial"
    partial.write_bytes(data[:4])
    calls=[]
    def request(url,deadline,headers):
        calls.append(headers)
        if headers and reject==416:
            raise HTTPError(url,416,"Range rejected",{},None)
        response=io.BytesIO(data)
        response.status=200
        response.headers={"Content-Length":str(len(data))}
        return response
    monkeypatch.setattr(acquisition,"request",request)
    if budget_enough:
        path,stats=run_archive_fixture(tmp_path,monkeypatch,data,len(data))
        assert path.read_bytes()==data and not partial.exists()
        assert stats["download_bytes"]==len(data)
        assert calls==[{"Range":"bytes=4-"},{}]
    else:
        with pytest.raises(ValueError,match="budget cannot accommodate restart"):
            run_archive_fixture(tmp_path,monkeypatch,data,len(data)-4)
        assert partial.read_bytes()==data[:4]
        assert calls==[{"Range":"bytes=4-"}]


def run_archive_fixture(tmp_path,monkeypatch,data,budget):
    import hashlib
    import time
    from ml.preprocessing.acquisition import phase4a_chunks as acquisition
    monkeypatch.setattr(acquisition.time,"sleep",lambda seconds: None)
    path=tmp_path/"fixture.7z"
    stats={"download_bytes":0}
    acquisition.download_archive(path,"https://fixture/archive",len(data),hashlib.md5(data).hexdigest(),
                                 budget,1_000_000,time.monotonic()+20,stats)
    return path,stats


def test_archive_retry_limit(tmp_path,monkeypatch):
    from ml.preprocessing.acquisition import phase4a_chunks as acquisition
    calls=[]
    def request(*args):
        calls.append(args)
        raise ConnectionResetError("persistent reset")
    monkeypatch.setattr(acquisition,"request",request)
    with pytest.raises(OSError,match="retry limit reached"):
        run_archive_fixture(tmp_path,monkeypatch,b"fixture",100)
    assert len(calls)==5
    assert not (tmp_path/"fixture.7z").exists()


def test_screening_snapshot_recovers_from_windows_sharing(tmp_path,monkeypatch):
    import os
    from ml.preprocessing import pipeline
    from ml.preprocessing.screening_ledger import ScreeningLedger

    report=tmp_path/"screening.jsonl"
    journal=tmp_path/"journal.jsonl"
    report.write_bytes(b'{"model":"old","status":"unclassified quota","target":50}\n')
    original=report.read_bytes()
    real_replace=os.replace
    attempts=[]
    locked=True

    def replace(source,destination):
        if destination==report:
            attempts.append(source)
            # The staging handle must be closed before every rename attempt.
            assert source.read_bytes().endswith(b"\n")
            if locked:
                raise PermissionError(13,"Access is denied",str(source),5,str(destination))
        real_replace(source,destination)

    monkeypatch.setattr(pipeline.os,"replace",replace)
    monkeypatch.setattr(pipeline.time,"sleep",lambda _:None)
    ledger=ScreeningLedger(report,journal)
    ledger.append("new","unclassified quota",50)
    ledger.publish()
    assert ledger.deferred==1 and len(attempts)==5 and report.read_bytes()==original
    assert not list(tmp_path.glob("screening.jsonl.*.partial"))

    with journal.open("ab") as stream:
        stream.write(b'{"model":"torn')
    resumed=ScreeningLedger(report,journal)
    resumed.reconcile(["published"],50)
    resumed.append("later","unclassified quota",50)
    locked=False
    resumed.publish()
    assert set(resumed.current)=={"old","new","published","later"}
    assert resumed.current["published"]["status"]=="accepted"
    assert report.read_bytes()==journal.read_bytes()
    assert attempts[-1]!=attempts[0]


def test_screening_imports_legacy_staged_snapshot(tmp_path):
    from ml.preprocessing.screening_ledger import ScreeningLedger

    report=tmp_path/"screening.jsonl"
    report.write_bytes(b'{"model":"first","status":"accepted"}\n')
    report.with_suffix(".jsonl.partial").write_bytes(report.read_bytes()+
        b'{"model":"second","status":"unclassified quota","target":50}\n')
    ledger=ScreeningLedger(report,tmp_path/"journal.jsonl")
    ledger.reconcile(["first","committed_before_report"],50)
    assert ledger.current["second"]["status"]=="unclassified quota"
    assert ledger.current["committed_before_report"]["status"]=="accepted"


def test_dataset_transaction_replays_after_windows_rename_failure(tmp_path,monkeypatch):
    import json
    from ml.preprocessing import pipeline

    transaction=tmp_path/".work"/"transaction"
    staged=transaction/"files"/"splits"/"phase4a-train.jsonl"
    staged.parent.mkdir(parents=True)
    staged.write_bytes(b"new manifest")
    (transaction/"prepared.json").write_text(json.dumps(["splits/phase4a-train.jsonl"]))
    real_replace=pipeline.os.replace
    failures=[5,32]
    def replace(source,target):
        if failures:
            raise PermissionError(13,"Access is denied",str(source),failures.pop(0),str(target))
        real_replace(source,target)
    monkeypatch.setattr(pipeline.os,"replace",replace)
    monkeypatch.setattr(pipeline.time,"sleep",lambda _:None)
    pipeline.recover(tmp_path)
    assert not failures and not transaction.exists()
    assert (tmp_path/"splits"/"phase4a-train.jsonl").read_bytes()==b"new manifest"


@pytest.mark.skipif(__import__("os").name!="nt",reason="Windows delete sharing semantics")
def test_report_replacement_recovers_after_real_open_handle(tmp_path,monkeypatch):
    from ml.preprocessing import pipeline

    report=tmp_path/"screening.jsonl"
    report.write_bytes(b"prior")
    retries=[]
    with report.open("rb") as reader:
        def release_handle(delay):
            retries.append(delay)
            reader.close()
        monkeypatch.setattr(pipeline.time,"sleep",release_handle)
        pipeline.atomic(report,b"new")
    assert retries==[.05]
    assert report.read_bytes()==b"new"
