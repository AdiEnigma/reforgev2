"""Bounded official ABC archive acquisition and selection."""
from pathlib import Path
from itertools import islice
import hashlib
from http.client import IncompleteRead
from urllib.error import HTTPError
import re
import shutil
import subprocess
import time
import urllib.request
import yaml
from ml.preprocessing.acquisition.abc import BASE
from ml.preprocessing.pipeline import atomic, replace_with_retry


def request(url, deadline, headers=None):
    left=deadline-time.monotonic()
    if left<=0: raise TimeoutError("acquisition deadline")
    return urllib.request.urlopen(urllib.request.Request(url,headers=headers or {}),timeout=min(20,left))


def archive_matches(path, size, checksum):
    if path.stat().st_size != size:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "md5").hexdigest() == checksum


def download_archive(path, url, size, checksum, allowance, free, deadline, stats):
    partial = path.with_suffix(".partial")
    initial_size = partial.stat().st_size if partial.exists() else 0
    start = initial_size
    restart = start > size
    can_resume = not restart
    attempts = 5
    for attempt in range(1, attempts + 1):
        if time.monotonic() >= deadline:
            raise TimeoutError(f"{path.name}: download deadline")
        if start == size and not restart:
            if archive_matches(partial, size, checksum):
                replace_with_retry(partial,path)
                return size - initial_size
            restart = True
        offset = 0 if restart else start
        remaining = size - offset
        if remaining > allowance - stats["download_bytes"]:
            action = "restart" if restart else "complete transfer"
            raise ValueError(f"{path.name}: remaining download budget cannot accommodate {action} ({remaining:,} bytes required)")
        if size - initial_size > free or size - start > shutil.disk_usage(path.parent).free - 32_000_000:
            raise ValueError(f"{path.name}: insufficient archive storage allowance")

        headers = {"Range": f"bytes={offset}-"} if offset else {}
        began = time.monotonic()
        last_report = began
        failure = None
        print(f"{path.name}: attempt {attempt}/{attempts}, {offset / size:.1%} ({offset:,}/{size:,} bytes)", flush=True)
        try:
            with request(url, deadline, headers) as response:
                expected_range = f"bytes {offset}-{size - 1}/{size}"
                if offset and (response.status != 206 or response.headers.get("Content-Range") != expected_range):
                    can_resume = False
                    restart = True
                    failure = "server declined resume, restarting from byte zero"
                else:
                    if not offset and response.status != 200:
                        raise OSError(f"unexpected HTTP status {response.status}")
                    length = response.headers.get("Content-Length")
                    if length is not None and length != str(remaining):
                        raise OSError(f"unexpected Content-Length {length}, expected {remaining}")
                    with partial.open("ab" if offset else "wb") as out:
                        start = offset
                        restart = False
                        while start < size:
                            if time.monotonic() >= deadline:
                                raise TimeoutError("download deadline")
                            try:
                                data = response.read(min(262144, size - start))
                            except IncompleteRead as exc:
                                data = exc.partial
                                failure = "incomplete HTTP read"
                            if not data and failure is None:
                                failure = "premature EOF"
                            if len(data) > size - start:
                                raise OSError("response exceeded expected archive size")
                            stats["download_bytes"] += len(data)
                            out.write(data)
                            start += len(data)
                            now = time.monotonic()
                            if now - last_report >= 1 or start == size or failure:
                                rate = (start - offset) / max(now - began, .001)
                                eta = f"{(size - start) / rate:.0f}s" if rate else "unknown"
                                print(f"{path.name}: {start / size:.1%} ({start:,}/{size:,} bytes), "
                                      f"{rate / 1_000_000:.2f} MB/s, ETA {eta}", flush=True)
                                last_report = now
                            if failure:
                                break
        except HTTPError as exc:
            exc.close()
            if offset and exc.code in (400, 405, 416, 501):
                can_resume = False
                restart = True
                failure = f"HTTP {exc.code} rejected Range, restarting from byte zero"
            elif exc.code in (408, 429, 500, 502, 503, 504):
                failure = str(exc)
            else:
                raise
        except (OSError, IncompleteRead) as exc:
            failure = str(exc) or type(exc).__name__

        if start == size and not restart:
            if archive_matches(partial, size, checksum):
                replace_with_retry(partial,path)
                return size - initial_size
            failure = "archive checksum mismatch"
            restart = True
        elif not can_resume:
            restart = True
        if attempt == attempts:
            raise OSError(f"{path.name}: retry limit reached ({failure})")
        delay = min(2 ** (attempt - 1), 8)
        print(f"{path.name}: {failure}. Retrying in {delay}s.", flush=True)
        if time.monotonic() + delay >= deadline:
            raise TimeoutError(f"{path.name}: download deadline after {failure}")
        time.sleep(delay)


def chunks(folder,index,allowance,free,deadline,stats):
    folder.mkdir(exist_ok=True,parents=True)
    def catalog(name):
        path=folder/name
        if not path.exists():
            remaining=allowance-stats["download_bytes"]
            if remaining<=0: raise ValueError("catalog exceeds download limit")
            with request(BASE+name,deadline) as r: data=r.read(min(1_000_001,remaining))
            if len(data)==remaining: raise ValueError("catalog exhausts download allowance")
            if len(data)>1_000_000: raise ValueError("oversized catalog")
            if stats["download_bytes"]+len(data)>allowance: raise ValueError("catalog exceeds download limit")
            stats["download_bytes"]+=len(data)
            atomic(path,data)
        return path.read_text()
    if free<4_000_000: raise ValueError("insufficient archive workspace allowance")
    free-=4_000_000
    sizes=yaml.safe_load(catalog("size.yml"))
    hashes=yaml.safe_load(catalog("md5.yml"))
    result={}
    for kind in ("meta","step"):
        name=f"abc_{index:04d}_{kind}_v00.7z"
        url={n:u for u,n in (line.split() for line in catalog(kind+"_v00.txt").splitlines() if line.strip())}[name]
        path=folder/name
        prior=folder.parent/name
        if prior.is_file() and not path.exists(): path=prior
        if not path.exists():
            free -= download_archive(path, url, sizes[name], hashes[name], allowance, free, deadline, stats)
        elif not archive_matches(path, sizes[name], hashes[name]):
            raise ValueError("cached archive size or checksum mismatch")
        result[kind]=(path,url,hashes[name])
    return result


def selected(archives,work,done,limit,deadline,*,skip=None,profile=None):
    profile = {} if profile is None else profile
    def tar(*args):
        if time.monotonic()>=deadline: raise TimeoutError("archive extraction deadline")
        started=time.perf_counter()
        try:
            return subprocess.check_output(["tar",*map(str,args)],timeout=max(.1,deadline-time.monotonic()))
        finally:
            key="archive_listing" if args[0]=="-tvf" else "step_extraction" if args[-1].name=="step.txt" else "metadata_extraction"
            profile[key]=profile.get(key,0)+time.perf_counter()-started
    def listing(kind,pattern,maximum):
        rows={}
        for line in tar("-tvf",archives[kind][0]).decode().splitlines():
            parts=line.split()
            if len(parts)>=9 and parts[0].startswith("-") and re.fullmatch(pattern,parts[-1]) and 0<int(parts[4])<=maximum:
                rows[parts[-1]]=int(parts[4])
        return rows
    stem=r'\d{8}/\d{8}_[a-fA-F0-9]{24}_'
    print("ABC: listing archive members and reading attribution metadata.",flush=True)
    meta=listing("meta",stem+r'metadata_\d+\.yml',64_000)
    steps=listing("step",stem+r'step_\d+\.step',1_000_000)
    def extract(kind,names):
        if not names: return
        table=work/(kind+".txt")
        table.write_text("\n".join(names)+"\n",encoding="ascii")
        tar("-xf",archives[kind][0],"-C",work,"-T",table)
    # Materialize bounded metadata once, then rank complete model pairs.
    if sum(meta.values())>64_000_000: raise ValueError("metadata selection exceeds workspace allowance")
    extract("meta",meta)
    candidates=[]
    metadata_loader=getattr(yaml,"CSafeLoader",yaml.SafeLoader)
    ranking_started=time.perf_counter()
    for member in steps:
        if time.monotonic()>=deadline: raise TimeoutError("metadata ranking deadline")
        model=Path(member).stem
        if model in done: continue
        name=member.replace("_step_","_metadata_").replace(".step",".yml")
        if name not in meta: continue
        doc=yaml.load((work/name).read_bytes(),Loader=metadata_loader)
        if doc.get("id")!=model.split("_")[1] or not (doc.get("createdBy") or {}).get("name"): continue
        title=doc.get("name") or ""
        hint=re.search(r'gear|flange|bearing|bracket|plate|shaft',title,re.I)
        candidates.append((not bool(hint),steps[member],member,dict(creator=doc["createdBy"]["name"],document=title,
            metadata_member=name,metadata_url=archives["meta"][1],metadata_archive_md5=archives["meta"][2],
            source_url=archives["step"][1],archive_md5=archives["step"][2],member=member)))
    candidates.sort()
    profile["metadata_ranking"]=time.perf_counter()-ranking_started
    print(f"ABC: {len(candidates):,} eligible unseen members, up to {limit:,} this run.",flush=True)
    remaining=iter(islice(candidates,limit))
    batch=[]
    total=0
    for candidate in remaining:
        if time.monotonic()>=deadline: break
        _,size,member,_=candidate
        if skip and skip(Path(member).stem): continue
        batch.append(candidate)
        total+=size
        # Keep the previous 32 MB STEP workspace bound while combining more
        # small members into the same pass over the archive.
        if len(batch)>=256 or total>=31_000_000:
            yield from extract_batch(batch,extract,work)
            batch=[]
            total=0
    if batch and time.monotonic()<deadline:
        yield from extract_batch(batch,extract,work)


def extract_batch(batch,extract,work):
    extract("step",[row[2] for row in batch])
    for _,_,member,attribution in batch:
        path=work/member
        yield path,attribution
        path.unlink()
