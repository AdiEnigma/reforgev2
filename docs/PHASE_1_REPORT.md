# Phase 1 release report

Phase 1 passed the dataset acceptance checks. Tier B contains 900 supported models and 150 unknown objects, with 8,400 rendered views. 3 chipped gears and 24 diagnostic views are separate from the primary release.

## Implementation and validation

The new workspace provides six production-reusable CadQuery generators, an unsupported-object generator, selective ABC ingestion, STEP verification, VTK rendering with a CPU fallback, versioned schemas, atomic resumable preparation, split manifests, a framework-independent loader and local inspection tools. The original repository served as a read-only architectural reference.

The pilot validated 66 components and 528 images after fixing bracket overexposure and an incorrect flange surface label. The complete release audit checked 1,050 primary component records and 8,400 images. Every accepted component passed its generation-time B-Rep and STEP round-trip checks. 52 regression tests passed. Known cross-split near-duplicate pairs: 0. See [validation results](../benchmarks/results/dataset_validation.json) and [test results](../benchmarks/results/pytest.xml).

## Storage and execution

Dataset files total 143,848,058 logical bytes. Their conservative filesystem allocation estimate is 247,726,080 bytes. The isolated Python 3.11 environment occupies 1,226,743,792 logical bytes and contains the 54 pinned dependencies. Pretrained weight downloads were zero. Archive 0027 occupied 597,802,299 temporary bytes and was released after screening. The authoritative storage report distinguishes direct measurements from estimates.

Wall span from the first resource measurement through reporting was 5.59 hours, including an interruption. The primary Tier B run recorded 576.5 seconds and the final audit recorded 454.2 seconds. Total active implementation time was not continuously measured. Per-component render worker time yielded 70.2 images per worker-second, excluding encoding, export and audit. [Performance measurements](../benchmarks/results/generation_performance.json)

## Handoff

Phase 2 can consume the released manifests through the sample loader. No training has run. The main limitation is the absence of independent photographs with measured dimensions. ABC recognizers also cover a narrower set of analytic forms than the synthetic generators. Tier C remains configurable. [Dataset card](DATASET_CARD.md) · [Phase 2 loading instructions](PHASE_2_HANDOFF.md) · [Visual inspection](../benchmarks/results/inspection.html)
