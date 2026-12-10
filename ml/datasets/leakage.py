"""Dataset manifest, leakage, and ground-truth provenance verification."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

GT_QUALITY_TIERS = (
    "cad_derived_exact",
    "directly_measured_physical",
    "manually_annotated",
    "automatically_generated_synthetic",
    "estimated_uncertain",
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _dhash(image_path: Path, size: int = 8) -> int:
    """Compute a 64-bit difference hash for near-duplicate image detection."""
    with Image.open(image_path) as im:
        gray = np.asarray(im.convert("L").resize((size + 1, size), Image.Resampling.BILINEAR), dtype=np.int16)
    diff = gray[:, 1:] > gray[:, :-1]
    bits = 0
    for bit in diff.ravel():
        bits = (bits << 1) | int(bool(bit))
    return bits


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def check_manifest_splits(dataset_root: str | Path) -> dict[str, Any]:
    """Verify split disjointness, duplicate IDs, and path safety in committed manifests."""
    root = Path(dataset_root).resolve()
    splits_dir = root / "splits"
    split_files = {
        "train": splits_dir / "train.jsonl",
        "validation": splits_dir / "validation.jsonl",
        "test": splits_dir / "test.jsonl",
    }
    optional_train = {
        "phase2b-train": splits_dir / "phase2b-train.jsonl",
        "phase4a-train": splits_dir / "phase4a-train.jsonl",
    }

    errors: list[str] = []
    warnings: list[str] = []
    seen_by_split: dict[str, set[str]] = {}
    all_ids: dict[str, str] = {}
    manifest_hashes: dict[str, str] = {}
    split_counts: dict[str, int] = {}

    for split_name, path in split_files.items():
        if not path.is_file():
            errors.append(f"Missing required split manifest: {path}")
            seen_by_split[split_name] = set()
            split_counts[split_name] = 0
            continue
        manifest_hashes[split_name] = _sha256_bytes(path.read_bytes())
        rows = _read_jsonl(path)
        split_counts[split_name] = len(rows)
        local_ids: set[str] = set()
        for idx, row in enumerate(rows):
            cid = row.get("component_id")
            if not cid or not isinstance(cid, str):
                errors.append(f"{path.name}[{idx}]: missing or invalid component_id")
                continue
            if cid in local_ids:
                errors.append(f"{path.name}: duplicate component_id {cid!r}")
            local_ids.add(cid)
            if row.get("split") != split_name:
                errors.append(f"{path.name}: component {cid!r} has split={row.get('split')!r}, expected {split_name!r}")
            if cid in all_ids:
                errors.append(f"Cross-split overlap: {cid!r} in both {all_ids[cid]} and {split_name}")
            all_ids[cid] = split_name
            ann = row.get("annotation")
            if not ann or (root / ann).resolve().is_relative_to(root) is False:
                errors.append(f"{path.name}: annotation path outside dataset root for {cid!r}: {ann!r}")
        seen_by_split[split_name] = local_ids

    for name, path in optional_train.items():
        if not path.is_file():
            warnings.append(f"Optional manifest not present on disk: {path.name}")
            continue
        manifest_hashes[name] = _sha256_bytes(path.read_bytes())
        rows = _read_jsonl(path)
        split_counts[name] = len(rows)
        local_ids = set()
        for idx, row in enumerate(rows):
            cid = row.get("component_id")
            if not cid:
                errors.append(f"{path.name}[{idx}]: missing component_id")
                continue
            if cid in local_ids:
                errors.append(f"{path.name}: duplicate component_id {cid!r}")
            local_ids.add(cid)
            if row.get("split") != "train":
                errors.append(f"{path.name}: component {cid!r} has split={row.get('split')!r}, expected 'train'")
            if cid in all_ids and all_ids[cid] != "train":
                errors.append(f"Cross-split overlap: {cid!r} in {name} (train) and {all_ids[cid]}")
            all_ids[cid] = "train"

    all_manifest = root / "manifests" / "all.jsonl"
    if all_manifest.is_file():
        manifest_hashes["all"] = _sha256_bytes(all_manifest.read_bytes())
        all_rows = _read_jsonl(all_manifest)
        split_counts["all"] = len(all_rows)
        union_primary = seen_by_split["train"] | seen_by_split["validation"] | seen_by_split["test"]
        all_manifest_ids = {r.get("component_id") for r in all_rows if r.get("component_id")}
        if union_primary and union_primary != all_manifest_ids:
            errors.append(
                f"Primary splits union ({len(union_primary)}) does not match manifests/all.jsonl ({len(all_manifest_ids)})"
            )

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "split_counts": split_counts,
        "manifest_sha256": manifest_hashes,
    }


def check_image_and_cad_leakage(
    split_images: dict[str, list[Path]],
    split_cad_hashes: dict[str, dict[str, str]] | None = None,
    near_dup_max_hamming: int = 2,
) -> dict[str, Any]:
    """Detect exact duplicate images, near-duplicate images, and shared CAD source hashes across splits."""
    errors: list[str] = []
    exact_by_hash: dict[str, list[tuple[str, str]]] = defaultdict(list)
    dhashes_by_split: dict[str, list[tuple[str, int]]] = defaultdict(list)

    for split_name, paths in split_images.items():
        for path in paths:
            p = Path(path)
            if not p.is_file():
                continue
            digest = _sha256_bytes(p.read_bytes())
            exact_by_hash[digest].append((split_name, str(p)))
            dhashes_by_split[split_name].append((str(p), _dhash(p)))

    exact_cross_split = []
    for digest, entries in exact_by_hash.items():
        splits = {s for s, _ in entries}
        if len(splits) > 1:
            exact_cross_split.append({"sha256": digest, "occurrences": entries})
            errors.append(f"Exact duplicate image across splits {sorted(splits)}: {entries[0][1]}")

    near_duplicates = []
    split_names = sorted(dhashes_by_split)
    for i, s1 in enumerate(split_names):
        for s2 in split_names[i + 1 :]:
            for p1, h1 in dhashes_by_split[s1]:
                for p2, h2 in dhashes_by_split[s2]:
                    dist = hamming_distance(h1, h2)
                    if dist <= near_dup_max_hamming:
                        near_duplicates.append({"splits": [s1, s2], "paths": [p1, p2], "hamming": dist})
                        errors.append(f"Near-duplicate image (dHash distance={dist}) across {s1}/{s2}: {p1} vs {p2}")

    cad_overlaps = []
    if split_cad_hashes:
        cad_index: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for split_name, mapping in split_cad_hashes.items():
            for cid, cad_hash in mapping.items():
                if cad_hash:
                    cad_index[cad_hash].append((split_name, cid))
        for cad_hash, entries in cad_index.items():
            splits = {s for s, _ in entries}
            if len(splits) > 1:
                cad_overlaps.append({"cad_sha256": cad_hash, "occurrences": entries})
                errors.append(f"Shared CAD source hash across splits {sorted(splits)}: {entries}")

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "exact_cross_split_duplicates": exact_cross_split,
        "near_duplicates": near_duplicates,
        "shared_cad_sources": cad_overlaps,
    }


def check_synthetic_test_isolation(repo_root: str | Path) -> dict[str, Any]:
    """Verify synthetic_test specimens do not overlap any training split."""
    root = Path(repo_root).resolve()
    syn_dir = root / "synthetic_test"
    if not syn_dir.is_dir():
        return {"ok": True, "checked": 0, "errors": [], "warnings": ["synthetic_test directory absent"]}

    train_ids: set[str] = set()
    for name in ("train.jsonl", "phase2b-train.jsonl", "phase4a-train.jsonl"):
        for row in _read_jsonl(root / "ml/datasets/splits" / name):
            if row.get("component_id"):
                train_ids.add(row["component_id"])

    errors: list[str] = []
    checked = 0
    for src in sorted(syn_dir.glob("*/*/source.json")):
        data = json.loads(src.read_bytes())
        cid = data.get("component_id")
        checked += 1
        if cid in train_ids:
            errors.append(f"Leakage: synthetic_test specimen {cid!r} appears in training manifests")
        if data.get("split") != "test":
            errors.append(f"synthetic_test specimen {cid!r} has split={data.get('split')!r}, expected 'test'")

    return {"ok": len(errors) == 0, "checked": checked, "errors": errors, "warnings": []}


def assess_ground_truth_provenance(record: dict[str, Any]) -> dict[str, Any]:
    """Classify ground-truth provenance tier and check uncertainty metadata without discarding partial samples."""
    issues: list[str] = []
    # RealWorldCase.json format
    if "measurements" in record and "photos" in record:
        tiers = set()
        for idx, m in enumerate(record["measurements"]):
            inst = m.get("instrument")
            unc = m.get("uncertainty")
            if inst and unc is not None and unc >= 0:
                tiers.add("directly_measured_physical")
            else:
                tiers.add("estimated_uncertain")
                issues.append(f"measurement[{idx}] ({m.get('feature')}) lacks instrument or non-negative uncertainty")
        return {
            "specimen_id": record.get("component_id"),
            "provenance_tiers": sorted(tiers),
            "has_uncertainty": len(issues) == 0,
            "issues": issues,
        }

    # Custom ground_truth.json format (e.g., test_images/)
    if "dimensions_mm" in record or "feature_counts" in record:
        has_uncertainty = isinstance(record.get("uncertainty_mm"), dict) and len(record["uncertainty_mm"]) > 0
        has_instrument = bool(record.get("instrument"))
        tier = "directly_measured_physical" if (has_uncertainty and has_instrument) else "estimated_uncertain"
        if tier == "estimated_uncertain":
            issues.append("No formal instrument or per-dimension uncertainty_mm recorded; treat as uncertified physical reference")
        return {
            "specimen_id": record.get("component_id"),
            "provenance_tiers": [tier],
            "has_uncertainty": has_uncertainty,
            "issues": issues,
        }

    # Synthetic / ABC ComponentAnnotation format
    source = record.get("source")
    if source == "abc":
        tier = "cad_derived_exact" if record.get("units") == "mm" and record.get("brep_coordinate_units") == "mm" else "estimated_uncertain"
    elif source == "synthetic":
        tier = "cad_derived_exact"
    else:
        tier = "automatically_generated_synthetic"
    return {
        "specimen_id": record.get("component_id"),
        "provenance_tiers": [tier],
        "has_uncertainty": tier == "cad_derived_exact",
        "issues": issues,
    }
