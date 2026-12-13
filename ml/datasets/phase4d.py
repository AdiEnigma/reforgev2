"""Read the Phase 4D references without exposing metadata as model inputs."""
import io
import json
import zipfile

import numpy as np
from PIL import Image

from ml.datasets.loader import ComponentDataset
from ml.scope import TRAIN_CLASSES


def supervision(synthetic, category):
    engineering = synthetic and category != "unknown"
    return dict(classification=category in TRAIN_CLASSES, bounding_box=not synthetic,
                features=engineering, dimensions=engineering, segmentation=engineering,
                depth=False)


def sample(root, row, view=0):
    category = row["category"]
    if "annotation" in row:
        record = json.loads((root / row["annotation"]).read_bytes())
        result = ComponentDataset.load_sample(root, record["component"], record["images"][view])
        if result["inputs"]["calibration"]["scenario"] == "a4":
            result["inputs"]["calibration"] = dict(scenario="uncalibrated")
            result["targets"]["calibrated_parameters"] = {}
        if category == "unknown":
            result["targets"] = {}
    else:
        with zipfile.ZipFile(root / row["archive"]) as archive:
            with Image.open(io.BytesIO(archive.read(row["member"]))) as image:
                x, y, w, h = row["bbox"]
                rgb = np.array(image.convert("RGB").crop((int(x), int(y), int(np.ceil(x+w)), int(np.ceil(y+h)))))
        result = dict(inputs=dict(rgb=rgb, calibration=dict(scenario="uncalibrated")), targets={})
    result["targets"].update(category=category, class_index=TRAIN_CLASSES.index(category),
                             unknown=category=="unknown", availability=row["availability"])
    return result
