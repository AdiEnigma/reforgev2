# Report values

Start with [report.md](report.md). It contains the new model's measured results, replacement tables for the old report, graphs, an architecture diagram, and the evidence limits for real photographs. App integration is excluded.

- `tables/`: numeric CSV tables, denominators, availability and old-to-new table mapping.
- `figures/`: PNG and SVG graphs and architecture diagram.
- `fresh/report-inputs/`: extracted-photo and old-render inference, masks, feature overlays and raw predictions, for baseline and gear recovery.
- `fresh/cad-cases/`: nine controlled multi-view predictions, STEP exports, reference STEP files and previews.
- `source/`: PDF text, every embedded image, page renders and image provenance.
- `evidence/`: snapshots of earlier datasets, training history, benchmarks and attribution.
- `fresh-*.json`: raw fresh measurements, including 350 new-model robustness cases.
- `run-protocol.json`, `references.json`, `cad-selection.json`, `robustness-protocol.json`: frozen settings and evaluation references.
- `pytest.log`: 216 passing regression tests.
- `verification.json`, `artifact-manifest.json`: final integrity checks and output hashes.

All Python commands use the project `.venv/Scripts/python.exe`; reproduction commands are in the main report. PDF tools are isolated under ignored `_tools/`. Existing project source changes were preserved.
