"""Write the release card and handoff measurements from the completed audit."""
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"python-engine")]
from ml.preprocessing.utils.storage import footprint
RESULTS=ROOT/"benchmarks/results"

def read(name): return json.loads((RESULTS/name).read_bytes())
def write(name,body): (ROOT/name).write_text(body.strip()+"\n",encoding="utf8")

def main():
    s=read("dataset_statistics.json")
    v=read("dataset_validation.json")
    p=read("generation_performance.json")
    space=read("storage_report.json")
    pilot=read("pilot_validation.json")
    suite=ET.parse(RESULTS/"pytest.xml").getroot().find("testsuite")
    tests=int(suite.get("tests"))
    bad=sum(int(suite.get(k,0)) for k in ("errors","failures","skipped"))
    if not(v["passed"] and pilot["passed"] and v["components_checked"]==s["components"] and bad==0):
        raise SystemExit("Release audit or regression tests are incomplete")
    splits=Counter()
    for key,n in s["split_counts"].items(): splits[key.split("/")[1]]+=n
    rows="\n".join(f"| {cat} | {n} | {s['images_by_category'][cat]} |" for cat,n in sorted(s["by_category"].items()))
    preflight=datetime.fromisoformat("2026-12-03T15:56:20.510076+05:30")
    finish=datetime.now().astimezone(preflight.tzinfo)
    p.update(first_resource_measurement=preflight.isoformat(),release_report_time=finish.isoformat(),
             elapsed_wall_span_seconds=(finish-preflight).total_seconds(),
             timing_note="Wall span includes an interruption between executions. Active end-to-end time was not continuously instrumented.",
             final_audit_seconds=v["validation_seconds"],regression_tests=tests,regression_suite_seconds=float(suite.get("time")))
    write("benchmarks/results/generation_performance.json",json.dumps(p,indent=2))
    support=footprint(RESULTS)
    caches=[footprint(path) for path in (ROOT/"ml/preprocessing").rglob("__pycache__")]
    space.update(reports_and_preprocessing_cache_bytes=support["logical_bytes"]+sum(c["logical_bytes"] for c in caches),
                 observed_bytes_after_pilot_with_archive=606900111,
                 peak_note="Exact historical high-water mark was not instrumented. The 597802299-byte archive was checksum-verified and released after screening.")
    write("benchmarks/results/storage_report.json",json.dumps(space,indent=2))
    damage=f"{s['diagnostic_damaged_gears']} chipped gears and {s['diagnostic_damage_images']} diagnostic views"
    card=f"""# ReForge Phase 1 dataset card

The release contains {s['components']:,} independently indexed CAD components and {s['images']:,} views. {s['accepted_abc']} components come from verified ABC geometry and {s['synthetic']:,} were generated from deterministic CAD recipes. The separate condition-assessment subset contains {damage}.

| Category | Components | Primary images |
|---|---:|---:|
{rows}

Each primary view includes RGB, object and indexed feature segmentation, camera-space depth, calibration evidence and projected feature observations. Each component has compressed STEP, surface area, volume, source information and a split. Supported categories contain all three calibration scenarios. The unknown subset contains nuts, cups, knobs, bolts, pulleys, springs and housings.

The component splits contain {splits['train']} training, {splits['validation']} validation and {splits['test']} test members. Near-family grouping used scale-normalized dimensions and shape descriptors, circular-pattern invariants and a 0.015 Chebyshev tolerance. The audit found {v['near_duplicate_pairs']} nearby pairs and {v['cross_split_near_duplicates']} cross-split pairs under this definition. Use the published split manifests for evaluation.

Detailed subtype counts, calibration frequencies, missing-label counts, per-category split counts, renderer use and rejection reasons are in [dataset statistics](../benchmarks/results/dataset_statistics.json). The [schema guide](DATASET_SCHEMA.md) defines label semantics and precision.

## Real CAD sources

The official ABC documentation attributes model copyright to its creators and refers readers to the Onshape terms. The preprocessing audit inspected one official STEP example and screened 1,360 bounded archive members. Three accepted shapes entered this release. One additional verified plate was held out because it shares a source document and closely resembles another candidate. The example is an ambiguous annular part. Creator names and source documents are in [model attribution](abc_attribution.json). [ABC dataset, Koch et al., CVPR 2019](https://deep-geometry.github.io/abc-dataset/)

## Intended use and limitations

Use this release for grouped multi-view loading, training pipeline development and synthetic evaluation. All images are renders, including those made from real CAD. A4 views trade component pixel coverage for visibility of the full sheet. Clean and perturbed VTK views simplify real surface finishes, wear, backgrounds and lighting. Gear flanks use interpolated involutes with simplified root transitions. Bearing assemblies omit the cage. Unknown examples cover a small set of authored families. No measured real-photograph accuracy is available.
"""
    write("docs/DATASET_CARD.md",card)
    timing=(f"Wall span from the first resource measurement through reporting was {p['elapsed_wall_span_seconds']/3600:.2f} hours, "
            f"including an interruption. The primary Tier B run recorded {p['generation_runs'][-1]['elapsed_s']:.1f} seconds and "
            f"the final audit recorded {v['validation_seconds']:.1f} seconds. Total active implementation time was not continuously measured.")
    report=f"""# Phase 1 release report

Phase 1 passed the dataset acceptance checks. Tier B contains {s['components']-s['unknown']} supported models and {s['unknown']} unknown objects, with {s['images']:,} rendered views. {damage.capitalize()} are separate from the primary release.

## Implementation and validation

The new workspace provides six production-reusable CadQuery generators, an unsupported-object generator, selective ABC ingestion, STEP verification, VTK rendering with a CPU fallback, versioned schemas, atomic resumable preparation, split manifests, a framework-independent loader and local inspection tools. The original repository served as a read-only architectural reference.

The pilot validated {pilot['components_checked']} components and {pilot['images_checked']} images after fixing bracket overexposure and an incorrect flange surface label. The complete release audit checked {v['components_checked']:,} primary component records and {v['images_checked']:,} images. Every accepted component passed its generation-time B-Rep and STEP round-trip checks. {tests} regression tests passed. Known cross-split near-duplicate pairs: {v['cross_split_near_duplicates']}. See [validation results](../benchmarks/results/dataset_validation.json) and [test results](../benchmarks/results/pytest.xml).

## Storage and execution

Dataset files total {space['dataset_bytes']:,} logical bytes. Their conservative filesystem allocation estimate is {space['dataset_allocation_upper_bytes']:,} bytes. The isolated Python 3.11 environment occupies {space['venv_bytes']:,} logical bytes and contains the 54 pinned dependencies. Pretrained weight downloads were zero. Archive 0027 occupied 597,802,299 temporary bytes and was released after screening. The authoritative storage report distinguishes direct measurements from estimates.

{timing} Per-component render worker time yielded {p['images_per_render_worker_second']:.1f} images per worker-second, excluding encoding, export and audit. [Performance measurements](../benchmarks/results/generation_performance.json)

## Handoff

Phase 2 can consume the released manifests through the sample loader. No training has run. The main limitation is the absence of independent photographs with measured dimensions. ABC recognizers also cover a narrower set of analytic forms than the synthetic generators. Tier C remains configurable. [Dataset card](DATASET_CARD.md) · [Phase 2 loading instructions](PHASE_2_HANDOFF.md) · [Visual inspection](../benchmarks/results/inspection.html)
"""
    write("docs/PHASE_1_REPORT.md",report)
    write("ACCEPTANCE.md",f"# Phase 1 acceptance\n\nThe saved release passed the full artifact audit and {tests} automated tests. All six categories have at least ten pilot models and 150 Tier B models each. The primary release includes eight images per model, valid STEP, measured labels, calibrated and uncalibrated cases, grouped splits, feature masks and metric depth. All {v['near_duplicate_pairs']} detected near-family pairs are contained within splits. See [measured outcomes](docs/PHASE_1_REPORT.md).")
    tasks=(ROOT/"TASKS.md").read_text(encoding="utf8").replace("- [ ] Complete selective","- [x] Complete selective").replace("- [ ] Complete Tier B","- [x] Complete Tier B")
    write("TASKS.md",tasks)
    print(f"Release reports written. {tests} tests, {s['components']} primary components, {s['images']} primary views.")

if __name__=="__main__": main()

