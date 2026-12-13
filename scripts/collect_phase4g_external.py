"""Collect bounded Commons candidates for manual visual verification before scoring."""
import argparse
import hashlib
import json
import time
import sys
from pathlib import Path

import requests
from PIL import Image, ImageDraw
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "test_images/independent/external"
API = "https://commons.wikimedia.org/w/api.php"
CATEGORIES = {"spur_gear": ["Spur gears", "Gears"],
              "flange": ["Flanges"], "bearing": ["Ball bearings"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--category", choices=list(CATEGORIES))
    args = parser.parse_args()
    if (OUT / "cohort.lock.json").exists():
        parser.error("External cohort is frozen. Collection cannot alter its assets.")
    if not 1 <= args.limit <= 60:
        parser.error("limit must be between 1 and 60 per category")
    OUT.mkdir(parents=True, exist_ok=True)
    sys.stdout.reconfigure(errors="replace")
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=Retry(
        total=4, backoff_factor=3, status_forcelist=[429, 502, 503, 504],
        respect_retry_after_header=True)))
    session.headers["User-Agent"] = "ReForgeAI-Evaluation/1.0 (research cohort; local verification) python-requests"
    previous = json.loads((OUT / "candidates.json").read_bytes()) if (OUT / "candidates.json").exists() else []
    previous_titles = {r["image"]: r["title"] for r in previous}
    records = [r for r in previous if args.category and r["source_category"] != args.category]
    for category, sources in CATEGORIES.items():
        if args.category and category != args.category:
            continue
        titles = []
        for source in sources:
            response = session.get(API, params=dict(action="query", list="categorymembers",
                cmtitle="Category:" + source, cmtype="file", cmlimit=250, format="json"), timeout=45)
            response.raise_for_status()
            titles.extend(r["title"] for r in response.json()["query"]["categorymembers"])
        titles = list(dict.fromkeys(t for t in titles if t.lower().endswith((".jpg", ".jpeg"))))
        # Spread acquisition over filenames instead of taking only the first alphabetic series.
        titles.sort(key=lambda t: hashlib.sha256(t.encode()).hexdigest())
        folder = OUT / category
        folder.mkdir(exist_ok=True)
        accepted = 0
        details = {}
        for start in range(0, min(len(titles), args.limit + 10), 50):
            time.sleep(2)
            response = session.get(API, params=dict(action="query",
                titles="|".join(titles[start:start+50]), prop="imageinfo",
                iiprop="url|extmetadata|size|sha1", iiurlwidth=960, format="json"), timeout=45)
            response.raise_for_status()
            details.update({p["title"]: p["imageinfo"][0]
                            for p in response.json()["query"]["pages"].values() if "imageinfo" in p})
        for title in titles:
            if accepted >= args.limit:
                break
            if title not in details:
                continue
            info = details[title]
            meta = info.get("extmetadata", {})
            if not all(meta.get(k, {}).get("value") for k in ("Artist", "LicenseShortName")):
                continue
            relative = f"{category}/{accepted:03}.jpg"
            path = OUT / relative
            url = info.get("thumburl", info["url"])
            try:
                if not path.exists() or previous_titles.get(relative) != title:
                    download = requests.get(url, headers=dict(session.headers), timeout=30)
                    download.raise_for_status()
                    if len(download.content) > 12_000_000:
                        continue
                    path.write_bytes(download.content)
                with Image.open(path) as img:
                    size = img.size
                records.append(dict(image=relative, source_category=category, title=title,
                    source_url=info["descriptionurl"], original_url=info["url"], downloaded_url=url,
                    original_sha1=info["sha1"], sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    size=size, metadata=meta, verified=False))
                accepted += 1
                pending = OUT / "candidates.pending.json"
                pending.write_text(json.dumps(records, indent=2), encoding="utf-8")
                pending.replace(OUT / "candidates.json")
                print(category, accepted, title, flush=True)
            except requests.RequestException as error:
                print(title, str(error), flush=True)
            time.sleep(.2)
        for start in range(0, accepted, 20):
            sheet = Image.new("RGB", (1200, 5 * 220), "white")
            draw = ImageDraw.Draw(sheet)
            for index in range(start, min(start + 20, accepted)):
                with Image.open(folder / f"{index:03}.jpg") as img:
                    img.thumbnail((290, 190))
                    x, y = ((index-start) % 4)*300, ((index-start)//4)*220
                    sheet.paste(img, (x, y))
                    draw.text((x, y+194), f"{category}/{index:03}", fill="black")
            sheet.save(OUT / f"review-{category}-{start:03}.jpg")


if __name__ == "__main__":
    main()
