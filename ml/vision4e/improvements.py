"""Bounded, image-only Phase 4G.2B candidates with explicit baseline routing."""
import json
import copy

import cv2
import numpy as np

from ml.inference.analytical import ellipse, radial, teeth
from .features import analyze
from .four_class import fused
from .models import bbox, crop, quality
from .pipeline import ROOT, classify_image, localized, measure

PROFILE = ROOT / "reports/phase4g/improvements/profile.json"
GEAR_PROFILE = ROOT / "reports/phase4g/gear-recovery/profile.json"
COMPONENTS = ("localization", "classification", "engineering")


def load_profile(checkpoint_sha256=None, profile_path=None):
    data = json.loads((profile_path or PROFILE).read_bytes())
    if any(name not in (*COMPONENTS,"gear_localization","gear_features") for name in data["accepted_components"]):
        raise ValueError("Unknown improvement component")
    policy = json.loads((ROOT / "reports/phase4f/benchmark.json").read_bytes())["policy"]
    if data["base_policy"] != policy or (checkpoint_sha256 is not None and data["checkpoint_sha256"] != checkpoint_sha256):
        raise ValueError("Improvement profile does not match the baseline policy/checkpoint")
    if not data["accepted_components"]:
        raise ValueError("No candidate passed measured acceptance. Use the baseline inference profile.")
    return data["accepted_components"]


def refine_gear_geometry(rgb, row):
    geometry = copy.deepcopy(row["geometry"])
    observed = analyze(rgb, row["mask"], "spur_gear", semantic=row["semantic"],
                       source=row["source"], observe_openings=True)
    for key in ("bore", "keyway", "hub", "hole_count", "web_holes"):
        old = geometry["features"].get(key, {})
        new = observed["features"].get(key, {})
        if key not in ("hole_count","web_holes") and old.get("value") is not None and old.get("status") in ("observed", "estimated"):
            continue
        if new.get("value") is not None and new.get("status") in ("observed","estimated"):
            geometry["features"][key] = new
            new["manual_confirmation_required"] = True
            if key in observed["counts"]:
                geometry["counts"][key] = observed["counts"][key]
    for key, value in observed["ratios"].items():
        if key not in geometry["ratios"] and key != "root_diameter":
            geometry["ratios"][key] = value
    geometry["details"]["image_opening_candidates"] = observed["details"].get("image_opening_candidates", [])
    geometry["details"]["observed_concentric_ratios"] = observed["details"].get("concentric_ratios", [])
    geometry["details"]["measurement_provenance"] = "Original RGB background-consistent openings and existing outer silhouette. Heights and absolute scale unmeasured."
    geometry["features"].pop("raised_face", None)
    return geometry


def component_evidence(mask):
    contours, hierarchy = cv2.findContours(mask.astype("uint8"), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return dict(whole=False, teeth=None, opening=False)
    outer = max(contours, key=cv2.contourArea)
    fit = ellipse(outer)
    if fit is None:
        return dict(whole=False, teeth=None, opening=False)
    center, matrix, diameter, aspect, error = fit
    if diameter < 24 or aspect < .38 or error > .20:
        return dict(whole=False, teeth=None, opening=False)
    tooth_count = teeth(radial((outer[:, 0]-center) @ matrix))
    opening = False
    for index, contour in enumerate(contours):
        if hierarchy[0, index, 3] < 0 or cv2.contourArea(contour) < 14:
            continue
        inner = ellipse(contour)
        if inner and np.linalg.norm(inner[0]-center)/diameter < .10 and .08 < inner[2]/diameter < .90:
            opening = True
    border = sum(int(edge.any()) for edge in (mask[0], mask[-1], mask[:, 0], mask[:, -1]))
    return dict(whole=bool((opening or tooth_count) and (border < 3 or tooth_count)),
                teeth=tooth_count, opening=opening)


def select_components(raw, trace=None):
    scored = []
    recovered = []
    for mask, score, stability in raw:
        flags = quality(mask, score)
        evidence = component_evidence(mask)
        regular = not (set(flags)-{"clipped"}) and stability >= .72
        recovery = evidence["whole"] and score >= .50 and stability >= .50 and mask.mean() < .94
        if not regular and not recovery:
            if trace:
                trace(mask, "component_quality", score=score, stability=stability, flags=flags)
            continue
        x, y, u, v = box = bbox(mask)
        h, w = mask.shape
        fill = mask.sum()/max(1, (u-x)*(v-y))
        center = 1-np.hypot((x+u)/w-1, (y+v)/h-1)/1.4143
        rank = .45*score+.2*stability+.16*center+.1*min(fill*2, 1)+.09*min(mask.mean()*8, 1)-.14*bool(flags)
        row = dict(mask=mask, box=box, score=score, stability=stability, rank=float(rank),
                   flags=flags, component_evidence=evidence, recovered=not regular)
        (scored if regular else recovered).append(row)
    scored.extend(sorted(recovered, key=lambda row: -row["rank"])[:4])
    selected = []
    for row in sorted(scored, key=lambda row: -(row["rank"]+.15*row["component_evidence"]["whole"])):
        duplicate = any((row["mask"] & old["mask"]).sum()/max(1, (row["mask"] | old["mask"]).sum()) > .55
                        for old in selected)
        if duplicate or len(selected) == 12:
            if trace:
                trace(row["mask"], "component_duplicate" if duplicate else "component_limit", rank=row["rank"])
            continue
        selected.append(row)
        if trace:
            trace(row["mask"], "component_recovered" if row["recovered"] else "proposed", rank=row["rank"])
    return selected


def classification_support(rgb, row, category):
    geometry = analyze(rgb, row["mask"], category, semantic=row["semantic"])
    key = {"spur_gear": "tooth_count", "flange": "hole_count", "bearing": "visible_ball_count"}[category]
    feature = geometry["features"].get(key, {})
    return feature.get("value") is not None and feature.get("confidence", 0) >= .62


def infer(rgb, model, engine, args, chosen, components=(), trace=None):
    if "localization" in components:
        raw = engine.run(engine.segment, rgb, None, args.grid, None, True)
        regions = select_components(raw, trace)
    else:
        regions = engine.run(engine.segment, rgb, None, args.grid, trace)
    rows = localized(model, rgb, regions, args, chosen["variant"])
    if "flange_proposals" in components:
        from .flange_recovery import recover_flanges
        from .models import iou
        raw = engine.run(engine.segment, rgb, None, args.grid, None, True)
        extras = localized(model, rgb, select_components(raw), args, chosen["variant"])
        for extra in recover_flanges(rgb, extras):
            if "flange_evidence" not in extra:
                continue
            if any(iou(extra["box"], row["box"]) >= .5 for row in rows):
                continue
            rows.append(extra)
    if "flange_geometry" in components:
        from .flange_recovery import recover_flanges
        rows = recover_flanges(rgb, rows)
    if "classification" in components:
        for row in rows:
            alternate_rgb, _, transform = crop(rgb, row["mask"], args.resolution, .70)
            alternate, view = classify_image(model, alternate_rgb)
            row["crop_decisions"] = dict(original=row["category"], context=alternate["category"], occupancies=[args.occupancy, .70])
            if row["category"] != alternate["category"] and "unknown" not in (row["category"], alternate["category"]):
                alternative_row = dict(row, semantic=cv2.warpAffine(view["semantic_mask"], transform, rgb.shape[1::-1],
                    flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST))
                if classification_support(rgb, alternative_row, alternate["category"]) and not classification_support(rgb, row, row["category"]):
                    row.update(alternate)
                    row.update(semantic=alternative_row["semantic"], transform=transform.tolist(), crop_occupancy=.70)
    rows = [row for row in rows if row["rank"] >= chosen["cutoff"]]
    if "gear_localization" in components:
        from .gear_recovery import recover_nested
        rows = recover_nested(rgb, rows, model, engine, args, chosen)
    if "localization" in components:
        rows = [row for row in rows if row["category"] == "unknown" or row["component_evidence"]["whole"]]
        rows.sort(key=lambda row: -(row["rank"]+.15*row["component_evidence"]["whole"]))
        kept = []
        for row in rows:
            if any((row["mask"] & old["mask"]).sum()/max(1, min(row["mask"].sum(), old["mask"].sum())) > .92 for old in kept):
                continue
            kept.append(row)
        rows = kept[:5]
    if "engineering" in components:
        rows = [dict(row, geometry=analyze(rgb, row["mask"], row["category"], semantic=row["semantic"],
                                        source=row["source"], improved=True)) for row in rows]
        for row in rows:
            for feature in row["geometry"]["features"].values():
                feature["manual_confirmation_required"] = True
                if feature["status"] == "ambiguous":
                    feature["status"] = "uncertain"
            row["geometry"]["inference_profile"] = "phase4g2b"
    else:
        rows = measure(rgb, rows)
    if "gear_features" in components:
        for row in rows:
            if row["category"] == "spur_gear":
                row["geometry"] = refine_gear_geometry(rgb, row)
    for row in rows:
        row["confidence"] = max(row["probabilities"].values())
        row["fused_counts"] = fused(row, chosen["fusion_threshold"])
        if "engineering" in components:
            for key, feature in row["geometry"]["features"].items():
                if feature["status"] == "uncertain" and key in row["fused_counts"]:
                    if key in row["neural"]["counts"]:
                        row["fused_counts"][key] = row["neural"]["counts"][key]
                    else:
                        del row["fused_counts"][key]
    return rows
