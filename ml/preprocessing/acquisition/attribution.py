"""Read creator credits from the matching, checksum-verified ABC metadata archive."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import urllib.request
import yaml

ROOT=Path(__file__).resolve().parents[3]
BASE="https://deep-geometry.github.io/abc-dataset/data/"

def main():
    name="abc_0027_meta_v00.7z"
    screening=ROOT/"ml/datasets/raw/abc/screening.jsonl"
    ids={r["source_model_id"].split("_")[0] for line in screening.read_bytes().splitlines() if (r:=json.loads(line))["category"]}
    md5=yaml.safe_load(urllib.request.urlopen(BASE+"md5.yml",timeout=12))[name]
    url="https://archive.nyu.edu/rest/bitstreams/88733/retrieve"
    data=urllib.request.urlopen(url,timeout=20).read(810814)
    if len(data)!=810813 or hashlib.md5(data).hexdigest()!=md5: raise ValueError("Metadata archive integrity")
    credit=[]
    with tempfile.TemporaryDirectory() as tmp:
        archive=Path(tmp)/name
        archive.write_bytes(data)
        for member in subprocess.check_output(["tar","-tf",str(archive)],text=True).splitlines():
            if member.split("/")[0] in ids and member.endswith(".yml"):
                info=yaml.safe_load(subprocess.check_output(["tar","-xOf",str(archive),member]))
                credit.append(dict(abc_id=member.split("/")[0],document=info["name"],creator=info["createdBy"]["name"],
                                   onshape_document_id=info["id"],metadata_member=member))
    report=dict(source=url,archive=name,md5=md5,bytes=len(data),models=credit)
    (ROOT/"docs/abc_attribution.json").write_text(json.dumps(report,indent=2),encoding="utf8")

if __name__=="__main__": main()

