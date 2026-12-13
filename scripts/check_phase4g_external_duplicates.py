"""Compare external candidates to existing archive records and custom photographs."""
import hashlib
import io
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "test_images/independent/external"


def signature(image):
    gray = np.asarray(image.convert("L").resize((32, 32)), dtype=np.float32)
    values = cv2.dct(gray)[:8, :8].flatten()[1:]
    return values > np.median(values)


def main():
    candidates = json.loads((OUT / "candidates.json").read_bytes())
    references = []
    archives = {}
    seen = set()
    try:
        for line in (ROOT / "reports/phase4g/archive/eligibility.jsonl").read_text().splitlines():
            row = json.loads(line)
            archive, member = row["members"][0]
            if (archive, member) in seen:
                continue
            seen.add((archive, member))
            if archive not in archives:
                archives[archive] = zipfile.ZipFile(ROOT / "ml/datasets" / archive)
            with Image.open(io.BytesIO(archives[archive].read(member))) as image:
                references.append((archive + ":" + member, signature(image), row["pixel_hash"]))
        for path in (ROOT / "test_images").rglob("*"):
            if OUT in path.parents or path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                continue
            with Image.open(path) as image:
                references.append((str(path.relative_to(ROOT)), signature(image),
                    hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()))
        signatures = np.array([r[1] for r in references])
        result = []
        for row in candidates:
            with Image.open(OUT / row["image"]) as image:
                sig = signature(image)
                pixel_hash = hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
            distances = np.count_nonzero(signatures != sig, axis=1)
            nearest = np.argsort(distances)[:3]
            result.append(dict(image=row["image"], exact_matches=[r[0] for r in references if r[2] == pixel_hash],
                nearest=[dict(reference=references[i][0], phash_distance=int(distances[i])) for i in nearest],
                within_cohort=[]))
        for index, row in enumerate(candidates):
            with Image.open(OUT / row["image"]) as image:
                sig = signature(image)
            for j in range(index):
                with Image.open(OUT / candidates[j]["image"]) as other:
                    distance = int(np.count_nonzero(sig != signature(other)))
                if distance <= 10:
                    result[index]["within_cohort"].append(dict(image=candidates[j]["image"], phash_distance=distance))
        report = dict(reference_images=len(references), method="63-bit DCT pHash plus RGB pixel SHA256; nearest matches require visual review; hashes cannot certify physical identity", candidates=result)
        (OUT / "duplicate-check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("Compared", len(result), "candidates against", len(references), "existing images")
    finally:
        for archive in archives.values():
            archive.close()


if __name__ == "__main__":
    main()
