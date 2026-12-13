import io
import json
import zipfile
from collections import Counter

import numpy as np
import pytest
from PIL import Image

from ml.datasets.loader import CLASSES, SEMANTICS
from ml.datasets.phase4d import sample
from ml.inference.predictor import Predictor
from ml.models.parameter_registry import RATIO_NAMES, DISCRETE_NAMES
from ml.preprocessing.acquisition.phase4d import Budget
from ml.preprocessing.phase4d import label, valid_box, records, partition
from ml.preprocessing.release4d import publish
from ml.scope import TRAIN_CLASSES


@pytest.mark.parametrize("idx", [2,3,5,6])
def test_legacy_scope(idx):
    assert CLASSES == ("spur_gear","flange","stepped_shaft","bracket","bearing","plate_with_holes","unknown")
    assert TRAIN_CLASSES == ("spur_gear","flange","bearing","unknown")
    model = Predictor()
    model.threshold = .95
    model.identifier = "test"
    view = dict(category=np.eye(7)[idx],subtype=np.zeros((7,7)),
                presence=np.ones(len(SEMANTICS)),visibility=np.ones(len(SEMANTICS)),
                ratios=np.zeros((7,len(RATIO_NAMES))),counts=np.zeros((7,len(DISCRETE_NAMES),39)),
                evidence={"scenario":"uncalibrated"})
    out = model.fuse([view])
    assert out["predicted_category"]=="unknown" and out["unknown_rejected"]
    assert not out["recipe"] and not out["physical_parameters"]


def test_categories_and_boxes():
    assert label("gear") is None and label("Spur-gear")=="spur_gear"
    assert label("Washer")==label("circular plate")=="unknown"
    assert all(label(x+" gear")=="reject" for x in ("helical","worm","bevel"))
    for box in ([0,0,21,1],[-1,0,1,1],[0,0,0,1],[0,0,1,float("nan")],None):
        assert not valid_box(box,20,20)


def fixture_archive(path, names):
    images, annotations = [], []
    with zipfile.ZipFile(path,"w") as z:
        for i,(name,color) in enumerate(names):
            buf = io.BytesIO()
            Image.new("RGB",(20,20),(color,40,90)).save(buf,"PNG")
            z.writestr("train/"+name,buf.getvalue() if color else b"broken")
            images.append(dict(id=i,file_name=name,width=20,height=20))
            for k,box in enumerate(([1,2,5,6],[10,10,7,7],[0,0,50,50])):
                annotations.append(dict(id=3*i+k,image_id=i,category_id=k%2,bbox=box))
        z.writestr("train/_annotations.coco.json",json.dumps(dict(images=images,annotations=annotations,
            categories=[dict(id=0,name="gear"),dict(id=1,name="bearing")])))


def test_offline_multibox_and_duplicates(tmp_path):
    paths = [tmp_path/name for name in ("a.zip","b.zip")]
    fixture_archive(paths[0],[("a.png",10),("bad.png",0)])
    fixture_archive(paths[1],[("b.png",10),("c.png",11),("a_aug2.png",120)])
    stats, duplicates = {}, Counter()
    images = [r for p in paths for r in records(tmp_path,p,stats.setdefault(p,{}),{})]
    assert stats[paths[0]]["counts"]["corrupt_images"]==1
    assert stats[paths[0]]["counts"]["invalid_annotations"]==2
    rows = list(partition(images,tmp_path,duplicates))
    assert duplicates["exact"]==duplicates["near"]==1
    assert len(rows)==4 and len({r["group"] for r in rows})==1
    assert rows[0]["category"] is None and not rows[1]["verified"]
    assert rows[1]["bbox"]==[10,10,7,7]
    data = sample(tmp_path,rows[1])
    assert data["inputs"]["rgb"].shape==(7,7,3)
    assert set(data["inputs"])=={"rgb","calibration"}
    assert not any(data["targets"]["availability"][k] for k in ("features","dimensions","segmentation","depth"))
    approved = list(records(tmp_path,paths[0],{},{rows[0]["id"]:"spur_gear"}))
    assert approved[0]["objects"][0]["verified"]


def test_group_isolation(tmp_path):
    path = tmp_path/"a.zip"
    fixture_archive(path,[(f"item{i}_view{v}.png",20*i+v*6+1) for i in range(10) for v in range(2)])
    rows = list(partition(records(tmp_path,path,{},{}),tmp_path,Counter()))
    assert Counter(r["split"] for r in rows)==dict(train=32,validation=4,test=4)
    assert len({(r["group"],r["split"]) for r in rows})==10


def test_budget_and_freeze(tmp_path):
    budget = Budget(tmp_path,8192)
    path = tmp_path/"test.jsonl"
    publish(path,[{"a":1}],budget,False)
    publish(path,[{"a":1}],budget,True)
    with pytest.raises(ValueError,match="frozen"):
        publish(path,[{"a":2}],budget,False)
    with pytest.raises(ValueError,match="limit"):
        publish(tmp_path/"new",[{"x":"a"*8192}],budget,False)
    assert not (tmp_path/"new").exists()

def test_resume_official_export(tmp_path,monkeypatch):
    from ml.preprocessing.acquisition import phase4d as remote
    def response(path):
        if path.endswith("/coco"):
            assert path.endswith("/1/coco")
            return {"export":{"link":"https://example.invalid/export"}}
        return {"versions":[dict(id="p/2",augmentation={"flip":True}),dict(id="p/1")]}
    monkeypatch.setattr(remote,"api",response)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf,"w") as z:
        z.writestr("train/_annotations.coco.json","{}")
    content = buf.getvalue()
    partial = tmp_path/"mechanical-v1.zip.partial"
    partial.write_bytes(content[:20])
    def fetch(request,timeout):
        assert request.headers["Range"]=="bytes=20-"
        stream = io.BytesIO(content[20:])
        stream.status = 206
        stream.headers = {"Content-Range":f"bytes 20-{len(content)-1}/{len(content)}"}
        return stream
    monkeypatch.setattr(remote,"urlopen",fetch)
    result = remote.download(tmp_path,"mechanical",Budget(tmp_path,65536),resume=True)
    assert result.read_bytes()==content and not partial.exists()

def test_offline_release_and_freeze(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from ml.preprocessing import release4d as release
    root = tmp_path/"ml"/"datasets"
    folder = root/"incoming"
    folder.mkdir(parents=True)
    for j,name in enumerate(("mechanical","0428parts")):
        fixture_archive(folder/f"{name}-v1.zip",[(f"sample{j}{i}.png",10*i+100*j+1) for i in range(10)])
    monkeypatch.setattr(release,"synthetic",lambda root: [])
    args = SimpleNamespace(storage_limit=8000000,download=False,freeze_real=False,validate_only=False,baseline=False)
    release.run_phase4d(root,args)
    out = root/"phase4d"
    assert not (out/"real-test.jsonl").exists()
    rows = [json.loads(line) for line in (out/"review.jsonl").read_bytes().splitlines()]
    assert len(rows)==40
    approvals = {r["id"]:r["category"] for r in rows if r["category"]}
    (folder/"reviews.json").write_text(json.dumps(approvals))
    args.freeze_real=True
    release.run_phase4d(root,args)
    args.validate_only=True
    release.run_phase4d(root,args)
    test = out/"real-test.jsonl"
    assert len(test.read_bytes().splitlines())==2
    test.write_bytes(b"")
    with pytest.raises(ValueError,match="frozen"):
        release.run_phase4d(root,args)

def test_resized_exports_and_reviewed_aliases(tmp_path):
    folder = tmp_path/"incoming"
    folder.mkdir()
    paths = [folder/"mechanical-v1.zip",folder/"0428parts-v1.zip"]
    for path,size in zip(paths,(64,42)):
        with zipfile.ZipFile(path,"w") as z:
            images, annotations = [], []
            for i,name in enumerate(["part","renamed"]):
                member = f"{name}_jpg.rf.{size}.jpg"
                buf = io.BytesIO()
                Image.new("RGB",(size,size),(120+i*10,40,60)).save(buf,"JPEG")
                z.writestr(member,buf.getvalue())
                images.append(dict(id=i,width=size,height=size,file_name=member))
                annotations.append(dict(id=i,image_id=i,category_id=1,bbox=[0,0,size,size]))
            z.writestr("_annotations.coco.json",json.dumps(dict(images=images,annotations=annotations,
                categories=[dict(id=1,name="bearing")])))
    def read():
        return [r for p in paths for r in records(tmp_path,p,{}, {})]
    stats = Counter()
    kept = list(partition(read(),tmp_path,stats))
    assert stats["cross_archive"]==2 and len(kept)==2
    assert all(r["bbox"]==[0,0,64,64] for r in kept)
    (folder/"duplicates.json").write_text(json.dumps([[r["pixel_hash"] for r in kept]+[True]]))
    kept = list(partition(read(),tmp_path,Counter()))
    assert len(kept)==1 and len(kept[0]["also_in"])==3
