"""Phase 4D vocabulary. Legacy model outputs retain their original order."""
import json
from pathlib import Path

CONFIG = json.loads((Path(__file__).resolve().parents[1] / "configs/training/phase4d.json").read_bytes())
TRAIN_CLASSES = tuple(CONFIG["classes"])
RECONSTRUCTABLE = tuple(c for c in TRAIN_CLASSES if c != "unknown")


def active_category(category):
    return category if category in RECONSTRUCTABLE else "unknown"
