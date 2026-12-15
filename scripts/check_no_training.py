"""Compare frozen inference and bolt-circle recovery on retained photographic cohorts."""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from ml.vision4e.improve4g import cohorts, evaluate, COHORT
from ml.vision4e.independent import freeze, ROOT
from ml.vision4e.archive_holdout import verify_lock
from ml.vision4e.models import Models
from ml.vision4e.pipeline import checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--proposals", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    policy = freeze(ROOT / "reports/phase4f/benchmark.json", ROOT / "ml/checkpoints/phase4f/best.pt")
    verify_lock(COHORT / "annotations.json", COHORT / "cohort.lock.json")
    model = checkpoint("phase4f", "cuda")
    chosen = policy["selected"]["phase4f"]
    model.temperature = chosen["temperature"]
    engine = Models("cuda", policy["sam"], False, 518)
    options = SimpleNamespace(**policy)
    results = {}
    stages = (
        ("baseline", ["gear_localization", "gear_features"]),
        ("flange_candidate", ["gear_localization", "gear_features", "flange_geometry"]),
    )
    if args.proposals:
        stages = (("flange_proposals", ["gear_localization", "gear_features", "flange_geometry", "flange_proposals"]),)
    for name, components in stages:
        results[name] = evaluate(name, components, model, engine, options, chosen, args.output)
        (args.output / "comparison.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    verify_lock(COHORT / "annotations.json", COHORT / "cohort.lock.json")


if __name__ == "__main__":
    main()
