"""Official Roboflow exports. Never persist signed URLs or API responses."""
import json
import os
import time
import zipfile
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

from ml.preprocessing.utils.storage import footprint, allocation

PROJECTS = {
    "mechanical": "abdalrahmangamal/mechanical-parts-detection-rrbfx",
    "0428parts": "new-workspace-jdteu/0428parts",
}


class Budget:
    def __init__(self, root, limit):
        self.start = footprint(root)
        self.cluster = self.start["cluster_bytes"]
        self.used = self.peak = self.start["allocation_upper_bytes"]
        self.limit = min(limit, 8_000_000_000)
        self.reserve(0)

    def reserve(self, size):
        new = self.used + allocation(size, self.cluster)
        if new > self.limit:
            raise ValueError("Dataset storage limit exceeded")
        self.used = new
        self.peak = max(new, self.peak)


def api(path):
    query = urlencode({"api_key": os.environ.get("ROBOFLOW_API_KEY", "")})
    with urlopen("https://api.roboflow.com/" + path + "?" + query, timeout=45) as r:
        return json.load(r)


def discover(project):
    versions = api(project)["versions"]
    candidates = []
    for item in versions:
        if isinstance(item, str):
            item = api(item.strip("/"))["version"]
        number = int(str(item.get("id") or item["version"]).split("/")[-1])
        candidates.append((bool(item.get("augmentation")), "resize" in (item.get("preprocessing") or {}),
                           -number))
    return -min(candidates)[2]


def download(folder, name, budget, resume=False):
    project = PROJECTS[name]
    version = discover(project)
    path = folder / f"{name}-v{version}.zip"
    if path.exists():
        return path
    for _ in range(12):
        link = api(f"{project}/{version}/coco").get("export", {}).get("link")
        if link:
            break
        time.sleep(5)
    if not link or urlsplit(link).scheme != "https":
        raise ValueError("No COCO export")
    tmp = path.with_suffix(".zip.partial")
    if tmp.exists() and not resume:
        raise FileExistsError("Use --resume for partial downloads")
    offset = tmp.stat().st_size if tmp.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with urlopen(Request(link, headers=headers), timeout=90) as response:
        if offset and response.status == 206:
            if not response.headers["Content-Range"].startswith(f"bytes {offset}-"):
                raise ValueError("Invalid resume range")
            mode = "ab"
        elif response.status == 200:
            mode = "wb"
            budget.used -= allocation(offset, budget.cluster)
            offset = 0
        else:
            raise ValueError("Unexpected download status")
        with tmp.open(mode) as out:
            while chunk := response.read(1024 * 1024):
                budget.reserve(allocation(offset+len(chunk), budget.cluster)-allocation(offset, budget.cluster))
                out.write(chunk)
                offset += len(chunk)
    with zipfile.ZipFile(tmp) as archive:
        if not any(n.endswith("_annotations.coco.json") for n in archive.namelist()):
            raise ValueError("Missing COCO annotations")
    tmp.rename(path)
    return path
