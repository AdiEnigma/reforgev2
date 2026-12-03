"""Time- and byte-bounded acquisition from official ABC v00 indexes."""
import hashlib
import json
from pathlib import Path
import shutil
import time
import urllib.request
import yaml

BASE="https://deep-geometry.github.io/abc-dataset/data/"

def fetch_smallest(folder,budget,seconds):
    folder.mkdir(parents=True,exist_ok=True)
    def index(name):
        with urllib.request.urlopen(BASE+name,timeout=15) as stream:
            return stream.read(1_000_000).decode()
    sizes=yaml.safe_load(index("size.yml"))
    links={name:url for url,name in (line.split() for line in index("step_v00.txt").splitlines() if line.strip())}
    name=min(links,key=lambda k:sizes[k])
    path=folder/name
    md5=yaml.safe_load(index("md5.yml"))[name]
    report=dict(name=name,bytes=sizes[name],source_url=links[name],md5=md5)
    partial=path.with_suffix(".partial")
    started=time.monotonic()
    try:
        if sizes[name]>budget or sizes[name]+64_000_000>shutil.disk_usage(folder).free:
            raise ValueError("Insufficient dataset or free storage allowance")
        if path.exists() and hashlib.file_digest(path.open("rb"),"md5").hexdigest()==md5:
            report["status"]="cached"
        else:
            digest=hashlib.md5()
            with urllib.request.urlopen(links[name],timeout=min(20,seconds)) as inp,partial.open("wb") as out:
                while True:
                    if time.monotonic()-started>seconds: raise TimeoutError("Bounded ABC transfer time expired")
                    chunk=inp.read(256*1024)
                    if not chunk: break
                    if out.tell()+len(chunk)>sizes[name]: raise ValueError("Archive exceeded published length")
                    out.write(chunk)
                    digest.update(chunk)
            if digest.hexdigest()!=md5 or partial.stat().st_size!=sizes[name]: raise ValueError("Archive integrity mismatch")
            partial.replace(path)
            report["status"]="downloaded"
    except (OSError,ValueError) as exc:
        report.update(status="stopped",reason=str(exc),partial_bytes=partial.stat().st_size if partial.exists() else 0)
    finally:
        partial.unlink(missing_ok=True)
    report["seconds"]=time.monotonic()-started
    (folder/"chunk_status.json").write_text(json.dumps(report,indent=2))
    return report

if __name__=="__main__":
    root=Path("ml/datasets")
    used=sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    print(fetch_smallest(root/"raw/abc",4_000_000_000-used-8_000_000,90))

