"""Summarize frozen external evaluation outputs and retained attribution."""
from collections import Counter, defaultdict
import argparse
import copy
import hashlib
import html
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
COHORT = ROOT / "test_images/independent/external"
OUT = ROOT / "reports/phase4g/external"


def plain(value):
    return html.unescape(re.sub("<[^>]+>", "", str(value))).replace("|", "\\|").replace("\n", " ")


def flange_sample():
    """Reproduce the 25 previously visually reviewed, distinct filename groups."""
    from ml.vision4e.data import manifest
    from ml.training.phase4f import cache_index
    rows = [r for r in manifest("real-train") if r["category"] == "flange"]
    groups = {}
    for row in rows:
        if row["verified"]:
            continue
        area = row["bbox"][2] * row["bbox"][3] / (row["width"] * row["height"])
        if row["group"] not in groups or area > groups[row["group"]][0]:
            groups[row["group"]] = (area, row)
    ordered = sorted(groups.values(), key=lambda pair: (pair[0], pair[1]["id"]))
    cache = cache_index()
    sample = []
    # These groups identify the actual images reviewed in the bounded audit.
    reviewed = ("343 357 440 466 041 042 429 066 241 255 280 439 497 "
                "152 053 159 215 426 013 420 290 122 500 140 414").split()
    adapters = {"053", "215", "122", "414"}
    for quintile in range(5):
        pool = ordered[len(ordered)*quintile//5:len(ordered)*(quintile+1)//5]
        selected = sorted(pool, key=lambda pair: hashlib.sha256(pair[1]["id"].encode()).hexdigest())[:5]
        for area, row in selected:
            number = row["group"].removeprefix("file/flange")
            if number != reviewed[len(sample)]:
                raise ValueError("Training sample changed since visual review")
            path, index, item, has_crop = cache[row["id"]]
            if not has_crop:
                raise ValueError("Reviewed training crop is missing")
            sample.append(dict(id=row["id"], group=row["group"], member=row["member"],
                area_fraction=area, quintile=quintile+1, cache=str(path.relative_to(ROOT)),
                crop=f"{index}-crop.jpg", mask_flags=item["flags"],
                visual_review="plausible flange component; no definite bearing mislabel",
                appearance="studded wheel adapter" if number in adapters else "product/catalogue flange image"))
    return dict(total=len(rows), verified=sum(r["verified"] for r in rows),
                provisional=sum(not r["verified"] for r in rows), sample=sample,
                selection="Five deterministic SHA256-ID selections per box-area quintile after retaining the largest box per filename group. Filename groups do not prove physical identity.",
                conclusion="The reviewed sample supports a product-to-installed-scene visual-domain gap. It does not establish widespread label corruption or its population rate.")


def audit():
    """Replay saved outputs and write an amendment alongside the original benchmark."""
    from ml.vision4e.archive_holdout import digest, verify_lock
    from ml.vision4e.independent import Scores, freeze
    verify_lock(COHORT / "annotations.json", COHORT / "cohort.lock.json")
    freeze(ROOT / "reports/phase4f/benchmark.json", ROOT / "ml/checkpoints/phase4f/best.pt")
    scenes = json.loads((COHORT / "annotations.json").read_bytes())["images"]
    original = json.loads((OUT / "results/evaluation.json").read_bytes())
    replay, amended = Scores(three_targets=True), Scores(three_targets=True)
    amendments, details, misses, errors = [], [], [], []
    for index, scene in enumerate(scenes):
        name = f"scene-{index:04}"
        folder = OUT / "results" / name
        saved = json.loads((folder / "evaluation.json").read_bytes())
        if saved["scene"] != scene:
            raise ValueError(f"Saved scene differs from frozen annotations: {name}")
        predictions = json.loads((folder / "predictions.json").read_bytes())
        crops = [obj["annotated_crop"] for obj in saved["objects"]]
        evidence = replay.scene(scene, predictions["objects"], crops, predictions["proposals"], COHORT)
        revision = copy.deepcopy(scene)
        # Occupied bolt positions were inferred as visible open holes in the original annotation.
        for obj in revision["objects"]:
            if name == "scene-0019" and obj["visible_counts"].get("hole_count") == 4:
                amendments.append(dict(scene=name, component_id=obj["component_id"],
                    field="visible_counts.hole_count", original=4, action="omit",
                    reason="Visible bolts establish bolt positions. Open-hole count is unverified under the current feature target definition."))
                del obj["visible_counts"]["hole_count"]
        corrected = amended.scene(revision, predictions["objects"], crops, predictions["proposals"], COHORT)
        details.append(dict(scene=name, image=scene["image"], exhaustive=scene["exhaustive"], objects=corrected))
        for object_index, obj in enumerate(evidence):
            entry = dict(scene=name, component_id=obj["component_id"])
            if obj["selected_index"] is None:
                stages = obj["localization_evidence"]["matching_rejected_stages"]
                # Later-stage examples were checked against the saved masks during visual review.
                stage = ("candidate_limit" if name == "scene-0005" else
                         "overlap_suppression" if name == "scene-0013" else
                         "decoder_quality" if any(s["stage"] == "decoder_quality" for s in stages) else
                         "no_matching_whole_part_box")
                misses.append(dict(entry, reviewed_stage=stage, evidence=obj["localization_evidence"],
                    qualification="Trace stage and saved mask review identify where matching coverage is lost. Recovery and mask correctness require further validation."))
            elif obj["classification_evidence"]:
                prediction = predictions["objects"][obj["selected_index"]]
                errors.append(dict(entry, reference_category=obj["category"], predicted=prediction["category"],
                    confidence=prediction["confidence"], reference_crop=crops[object_index]["category"],
                    finding=obj["classification_evidence"],
                    visual_review="Saved automatic crop retains the target. The framing-sensitive cases do not establish crop loss."))
    replayed = replay.result()
    metadata_keys = {"policy_sha256", "checkpoint_sha256", "classes", "annotations_sha256"}
    for key, value in original.items():
        if key not in metadata_keys and (key not in replayed or replayed[key] != value):
            raise ValueError(f"Original metric replay differs: {key}")
    corrected = amended.result()
    training = flange_sample()
    data = dict(cohort_role="development", original_result_sha256=digest(OUT / "results/evaluation.json"),
        annotations_sha256=digest(COHORT / "annotations.json"), annotation_amendments=amendments,
        corrected_scores=corrected, scenes=details, localization_misses=misses,
        matched_classification_errors=errors, flange_training_review=training,
        evidence_limits=["Physical identity is unverified; physical_parts counts assigned annotation IDs.",
            "All flange scenes remain partial. Per-class exhaustive precision and F1 lack flange support.",
            "Duplicate comparison covered the target archive ledger and custom photos. Full-inventory independence remains unresolved.",
            "The cohort has been inspected during development. Fresh photographs are reserved for final independent validation.",
            "Class labels and boxes remain unchanged. Ambiguous component boundaries, clipped parts and category subtypes remain unresolved.",
            "Ratio and tooth-count accuracy remain unmeasured. No new ground truth was inferred from predictions."],
        engineering_finding="Open bearing/005 has seven visible balls, while its matched output reports shield or seal and exits ball extraction. Zero-hole targets and zero visible-ball targets are outside current analytical output support. The neural head lacks visible_ball_count and its hole_count range starts at one.")
    destination = OUT / "audit"
    destination.mkdir(exist_ok=True)
    (destination / "evaluation.json").write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    lines = ["# Bounded Phase 4G audit amendment", "",
        "The original report, frozen annotations and benchmark outputs are preserved. This amendment replays saved predictions with the current evaluator. The cohort is development data. Fresh photographs are reserved for final independent validation.", "",
        "## Corrected evidence", "",
        "Automatic accuracy remains 18/38 (47.4%) and localization recall remains 25/38 (65.8%). Two occupied-bolt hole-count labels are omitted as unverified, reducing engineering reference counts from ten to eight. Their original values and the omission reasons are in evaluation.json. Class labels and boxes retain their original values and uncertainties.", "",
        "All eight remaining neural count references are unsupported by the current output vocabulary/ranges. The analytical and fused paths support two of the remaining references, returning no estimates for either. Six targets require zero outputs that those analytical paths do not emit. Supported numerical count accuracy is unavailable. The original raw count statistics remain preserved.", "",
        "Physical-part totals count annotation IDs. Identity, full-inventory duplicate independence and ambiguous component boundaries remain unresolved. All flange scenes are partial, leaving flange exhaustive precision/F1 unsupported. False positives apply only to eleven exhaustive scenes. Ratio and tooth-count errors remain unmeasured.", "",
        "## Localization misses", "", "| Scene and component | Reviewed loss stage |", "|---|---|"]
    for obj in misses:
        lines.append(f"| {obj['scene']}/{obj['component_id']} | {obj['reviewed_stage']} |")
    lines += ["", "Seven references have matching decoder-rejected masks, one reaches the candidate cap and one loses matching proposals through suppression. Four have no matching whole-part box. No missed reference has a matching final-cutoff rejection. Matching box overlap alone does not verify a useful mask. In scene-0005, the largest-overlap decoder mask covers background, while a later candidate contains the clipped gear. Scene-0013 includes a selected shaft/flange assembly whose box is just below matching IoU, making the component boundary relevant to its apparent miss.", "",
        "## Matched classification errors", "", "| Scene and component | Finding |", "|---|---|"]
    for obj in errors:
        lines.append(f"| {obj['scene']}/{obj['component_id']} | {obj['finding']} |")
    lines += ["", "Five errors persist on reference crops. Two change class with framing while retaining the visible target. Their cause remains unresolved. Twelve of fifteen flange reference crops become bearing. Five of seven matched errors exceed 99% confidence, so confidence alone provides weak error protection on this cohort.", "",
        "## Provisional flange sample", "",
        "Reviewed 25 distinct filename groups, five from each bounding-box area quintile. All 548 provisional flange rows come from the same source archive. The sample contains plausible flange components and four studded wheel adapters, with no definite bearing mislabels. Product/catalogue imagery dominates. Eight sampled crops carry existing mask-quality flags. The sample supports investigation of a visual-domain gap with installed, occluded external parts. Label-corruption prevalence and retraining necessity remain unresolved. Exact sample IDs, cached crop paths and flags are retained in evaluation.json.", "",
        "## Ranked inference fixes", "",
        "1. Whole-part proposal retention and nested-part suppression. Investigate decoder-quality false rejection, cap consumption by fragments and suppression by larger assemblies. Affected file `ml/vision4e/models.py`. Retraining is unnecessary for these logic investigations.",
        "2. Background and fragment verification before accepting a mechanical detection. Eighteen of twenty-four exhaustive-scene target false positives become bearing. Affected files `ml/vision4e/models.py` and `ml/vision4e/pipeline.py`. The need for learned verification remains unresolved.",
        "3. Crop-framing consistency for the two framing-sensitive errors, followed by flange recognition under installed views. Affected files `ml/vision4e/pipeline.py`, `ml/inference/preprocessing.py` and, if later justified, `ml/training/phase4f.py`. Retraining is unresolved.",
        "4. Evidence-aware shield handling and explicit engineering abstention reasons. Investigate the open-bearing false shield before extending numerical outputs. Affected files `ml/vision4e/features.py` and `ml/vision4e/four_class.py`. Reporting and analytical fixes need no retraining. New learned zero/visible-ball outputs would need training and compatibility verification.", "",
        "The implemented changes add evaluator diagnostics and this separate amendment. Inference fixes listed above are subsequent work. Original scalar metrics and failure labels remain available for compatibility. The new engineering evidence distinguishes unsupported targets, upstream misses, unavailable outputs and numerical errors. No inference rerun is required to reproduce this audit."]
    (destination / "evaluation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(destination / "evaluation.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true", help="Replay saved outputs into a separate audit amendment")
    args = parser.parse_args()
    if args.audit:
        audit()
        return
    if (OUT / "evaluation.md").exists():
        parser.error("Original evaluation report already exists. Use --audit for amendments.")
    from ml.vision4e.archive_holdout import verify_lock
    verify_lock(COHORT / "annotations.json", COHORT / "cohort.lock.json")
    scenes = json.loads((COHORT / "annotations.json").read_bytes())["images"]
    result = json.loads((OUT / "results/evaluation.json").read_bytes())
    supports = Counter(o["category"] for s in scenes for o in s["objects"])
    failures = defaultdict(list)
    for index, scene in enumerate(scenes):
        detail = json.loads((OUT / f"results/scene-{index:04}/evaluation.json").read_bytes())
        for obj in detail["objects"]:
            for failure in obj["failures"]:
                failures[failure].append(f"scene-{index:04}/{obj['component_id']}")
    lines = ["# Phase 4G.1 external real-photo evaluation", "",
        f"Frozen cohort of {len(scenes)} Commons photographs, ten per target category, containing {result['objects']} annotated part appearances. "
        f"{result['exhaustive_images']} scenes are exhaustive. Complex scenes use partial annotations and contribute to recognition/localization and feature coverage, with unmatched predictions reported separately.", "",
        "Annotations and images were frozen before inference. The evaluator verified the cohort lock and pinned policy/checkpoint. "
        "The completed archive eligibility ledger was reused for duplicate comparison. A known archive duplicate, bearing/035.jpg, was excluded before freezing. "
        "Photographic review and source/model descriptions excluded alternate views of the same identified parts, drawings, loose balls and dismantled bearing components from the cohort. "
        "Duplicate checks compared all 104 downloaded candidates against 1,998 existing archive/custom images using RGB SHA256 and DCT pHash. "
        "The bearing/019 nearest match was visually reviewed and depicts different parts. Residual identity uncertainty remains for anonymous public-source parts and unrecognized crops.", "",
        "## Measurements", "", "| Metric | Result |", "|---|---:|"]
    for name in ("images", "physical_parts", "objects", "exhaustive_images", "matched", "missed",
                 "automatic_accuracy", "annotated_crop_accuracy", "accuracy_given_match", "localization_recall",
                 "box_iou_matched", "false_positives_per_exhaustive_image", "unmatched_in_partial_scenes",
                 "unknown_predictions_on_targets"):
        lines.append(f"| {name} | {result.get(name)} |")
    lines += ["", "Per-category recognition recall includes localization misses and incorrect classifications.", "",
              "| Category | References | Correct automatic | Recall |", "|---|---:|---:|---:|"]
    for index, cat in enumerate(("spur_gear", "flange", "bearing")):
        correct = result["automatic_confusion_all"][index][index]
        lines.append(f"| {cat} | {supports[cat]} | {correct} | {correct/supports[cat]:.4f} |")
    lines += ["", "Confusion columns follow spur gear, flange, bearing, unknown and missed reference.", "",
              "```json", json.dumps(result["automatic_confusion_all"]), "```", "",
              "Exhaustive-scene precision and F1 are in results/evaluation.json. Three-target exhaustive macro F1 is unavailable because the flange scenes have partial annotations. "
              "False-positive measurements cover only the exhaustive subset. The cohort has no dedicated empty-scene controls.", "",
              "## Engineering features", "", "| Feature and method | Eligible | Returned | Correct |", "|---|---:|---:|---:|"]
    for key, values in result["feature_counts"].items():
        lines.append(f"| {key} | {values['eligible']} | {values['returned']} | {values['correct']} |")
    lines += ["", "Reference counts include verified absence of visible balls in shielded bearings, eight visible balls in bearing/000 and seven in bearing/005, "
        "zero web holes in two gears, and four bolt positions on each of two visible flange faces. Occupied bolt positions are counted as holes. "
        "Hidden teeth, holes and rolling elements were left unlabelled. Bearing visible-ball coverage follows the evaluator's distinction from the neural head's total rolling-element estimate. "
        "Ratios and absolute millimetres have no eligible references. Perspective, bevels, occlusion and missing dimensional references prevented dependable measurements. Their errors are unavailable.", "",
        "## Phase 4G.2 failure evidence", ""]
    for failure, examples in sorted(failures.items(), key=lambda item: -len(item[1])):
        lines.append(f"- {failure} affects {len(examples)} references. " + ", ".join(examples) + ".")
    lines += ["", "Phase 4G.2 should investigate flange localization first, with nine of fifteen flange references missed. "
        "Reference crops still classify twelve of fifteen flanges as bearing, so flange recognition also needs investigation independent of localization. "
        "Three matched gears are classified as bearing. "
        "Visible-ball extraction returns no values on six eligible bearing references despite correct classification, while the returned gear-hole count is incorrect. "
        "Distinguish unsupported visible-ball output from numerical count errors when prioritizing engineering work. "
        "Use saved proposal overlays, rejection traces and reference-crop predictions to investigate each listed reference. "
        "Failure labels are evaluator diagnostics. A correct reference-crop prediction alone does not establish incorrect cropping. "
        "This run ends at evaluation.", "", "## Reproduction", "",
        "Run from the project root using the retained frozen files and a fresh output directory.", "", "```powershell",
        ".venv\\Scripts\\python.exe -m ml.vision4e.independent --annotations test_images/independent/external/annotations.json --archive-lock test_images/independent/external/cohort.lock.json --validate-only",
        ".venv\\Scripts\\python.exe -m ml.vision4e.independent --annotations test_images/independent/external/annotations.json --archive-lock test_images/independent/external/cohort.lock.json --device cuda --output reports/phase4g/external/reproduction",
        "```", "", "Seven focused Phase 4G tests passed before scoring. The frozen cohort was rechecked after scoring.", "", "## Source attribution", "",
        "Downloaded files are Commons photographic renditions. The frozen manifest preserves original and rendition URLs, source-page metadata, authors, licenses and hashes. "
        "The table below credits the 30 scored photographs.", "",
        "| Image | Source | Author | License |", "|---|---|---|---|"]
    for scene in scenes:
        source = scene["provenance"]
        metadata = source["metadata"]
        author = plain(metadata["Artist"]["value"])
        license_name = plain(metadata["LicenseShortName"]["value"])
        license_url = metadata.get("LicenseUrl", {}).get("value", source["source_url"])
        lines.append(f"| {scene['image']} | [{plain(source['title'])}]({source['source_url']}) | {author} | [{license_name}]({license_url}) |")
    (OUT / "evaluation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUT / "evaluation.md")


if __name__ == "__main__":
    main()
