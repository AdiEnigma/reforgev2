"""Build the interactive Research Results & Comparative Analysis Dashboard and downloadable exports."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.reporting.dashboard import build_dashboard


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "benchmarks/reports/latest")
    args = parser.parse_args()
    res = build_dashboard(args.output_dir, ROOT)
    print(f"Dashboard HTML: {res['dashboard_html']}")
    print(f"Generated {len(res['figures'])} figures and {len(res['downloads'])} downloadable artifacts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
