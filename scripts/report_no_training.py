"""Render measured photographic accuracy gates from the no-training comparisons."""
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TRIAL = ROOT / "reports/no_training_flange_trial"


def main():
    stages = json.loads((TRIAL / "comparison.json").read_text())
    extra = ROOT / "reports/no_training_flange_proposals/comparison.json"
    if extra.exists():
        stages.update(json.loads(extra.read_text()))
    decisions = {}
    baseline = stages["baseline"]["results"]
    for name, data in stages.items():
        if name == "baseline":
            continue
        regressions = []
        for cohort, original in baseline.items():
            before = original["automatic_confusion_all"]
            after = data["results"][cohort]["automatic_confusion_all"]
            for index, category in enumerate(("spur_gear", "flange", "bearing", "unknown")):
                if after[index][index] < before[index][index]:
                    regressions.append(f"{cohort}/{category} recognition decreased")
        gain = data["results"]["external"]["automatic_confusion_all"][1][1] > baseline["external"]["automatic_confusion_all"][1][1]
        decisions[name] = dict(retained=gain and not regressions, external_flange_gain=gain, regressions=regressions)
    (TRIAL / "decisions.json").write_text(json.dumps(decisions, indent=2))
    rows = []
    for stage, data in stages.items():
        for cohort in ("external", "real"):
            result = data["results"][cohort]
            for index, category in enumerate(("spur_gear", "flange", "bearing")):
                confusion = result["automatic_confusion_all"][index]
                support = sum(confusion)
                rows.append(dict(stage=stage, cohort=cohort, category=category,
                    metric="end-to-end recognition recall", numerator=confusion[index], denominator=support))
                rows.append(dict(stage=stage, cohort=cohort, category=category,
                    metric="localization recall", numerator=sum(confusion[:4]), denominator=support))
                exhaustive = result["automatic_exhaustive"]["per_class"][category]
                # Partial scenes cannot establish precision or F1 for the full cohort.
                if exhaustive["support"] == support and support:
                    for metric in ("precision", "f1"):
                        rows.append(dict(stage=stage, cohort=cohort, category=category,
                            metric=metric, value=exhaustive[metric], denominator=support))
            for key, counts in result["feature_counts"].items():
                if not key.endswith("/fused"):
                    continue
                category, feature, _ = key.split("/")
                rows.append(dict(stage=stage, cohort=cohort, category=category,
                    metric=f"{feature} exact accuracy", numerator=counts["correct"], denominator=counts["eligible"]))
    for row in rows:
        if "numerator" in row:
            row["value"] = row["numerator"] / row["denominator"] if row["denominator"] else None
        row["passes_80"] = row["value"] >= .8 if row["value"] is not None else None
    (TRIAL / "scorecard.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
    lines = ["# Frozen-model photographic comparison", "",
        "All results use existing checkpoints without training. These retained photographs are development/regression data. They do not establish accuracy on new physical parts.", "",
    ]
    for name, decision in decisions.items():
        lines += [f"{name} retained: {decision['retained']}. External flange gain: {decision['external_flange_gain']}. Regressions: {', '.join(decision['regressions']) or 'none'}.", ""]
    lines += ["| Profile | Cohort | Category | Metric | Result | At least 80% |", "|---|---|---|---|---|---|"]
    for row in rows:
        score = f"{row['value']:.1%}" if row["value"] is not None else "Unavailable"
        if "numerator" in row:
            score += f" ({row['numerator']}/{row['denominator']})"
        lines.append(f"| {row['stage']} | {row['cohort']} | {row['category']} | {row['metric']} | {score} | {'Yes' if row['passes_80'] else 'No'} |")
    lines += ["", "Missing eligible predictions and localization failures count as failures in recognition and feature accuracy.", "",
        "External flange scenes are partially annotated, so full-cohort flange precision and F1 are unavailable. Empty-scene controls are absent.", "",
        "Object/semantic mask IoU, feature-presence F1, real dimension-ratio accuracy, normalized 3D IoU and correct complete CAD success are unverified by this run. Photographic box overlap cannot establish mask or CAD correctness. The photographs have no independent reference CAD or verified ratio measurements.", "",
        "The experiment does not activate a candidate in the default inference profile. Compare per-category gains and regressions before using a candidate."]
    (TRIAL / "scorecard.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
