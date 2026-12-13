"""Materialize visually reviewed external scene annotations, without inference."""
import json
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "test_images/independent/external"
# Boxes are manual image-space annotations normalized to the retained photograph.
# Partial scenes identify target references and exclude unmatched regions from FP scoring.
REVIEW = {
    "spur_gear": {
        1: (False, [(.195, .035, .76, .88)]),
        7: (True, [(.24, .22, .78, .87)]),
        9: (True, [(.30, .29, .57, .66)]),
        12: (False, [(.14, .42, .49, .85), (.46, .48, .76, .88), (.64, .20, .97, .59)]),
        13: (True, [(.19, .36, .88, .80)]),
        15: (False, [(0, 0, 1, 1)]),
        18: (False, [(.06, .04, .77, .95)]),
        22: (False, [(.22, .17, .72, .74)]),
        33: (False, [(0, 0, .60, 1), (.20, 0, 1, .87)]),
        39: (True, [(.01, 0, .995, .93)]),
    },
    "flange": {
        1: (False, [(.49, .31, .55, .69)]),
        4: (False, [(.02, .13, .95, .57), (.06, .64, .94, .89)]),
        5: (False, [(.10, .68, .56, .99)]),
        7: (False, [(.15, .10, .67, .97)]),
        8: (False, [(.355, .62, .44, .92), (.68, .70, .81, .94)]),
        9: (False, [(.40, .29, .65, .60)]),
        10: (False, [(.23, .18, .96, .97)]),
        13: (False, [(.33, .10, .59, .97)]),
        21: (False, [(.36, .10, .55, .96), (.43, .20, .65, .96)]),
        24: (False, [(.21, .35, .61, .59), (.61, .34, .89, .56), (.36, .67, .72, .91)]),
    },
    "bearing": {
        0: (False, [(.05, .08, .54, .88)]),
        4: (True, [(.04, .09, .98, .96)]),
        5: (False, [(.28, .15, .82, .75)]),
        9: (True, [(.06, .05, .96, .95)]),
        12: (True, [(.02, .10, .89, .90)]),
        13: (True, [(.04, .09, .98, .96)]),
        17: (False, [(.13, .16, .62, .77)]),
        19: (True, [(.25, .07, .76, .78)]),
        21: (True, [(.04, .02, .96, .98)]),
        36: (True, [(.02, .05, .97, .97)]),
    },
}


def main():
    candidates = {r["image"]: r for r in json.loads((OUT / "candidates.json").read_bytes())}
    scenes = []
    for category, rows in REVIEW.items():
        sheet = Image.new("RGB", (1200, 5 * 400), "white")
        draw = ImageDraw.Draw(sheet)
        for index, (number, (exhaustive, boxes)) in enumerate(rows.items()):
            name = f"{category}/{number:03}.jpg"
            source = candidates[name]
            with Image.open(OUT / name) as image:
                w, h = image.size
                objects = [dict(component_id=f"external-{category}-{number:03}-{j}", category=category,
                    box=[round(x*w), round(y*h), min(w, round(u*w)), min(h, round(v*h))],
                    visible_counts={}, ratios={}, dimensions_mm={}) for j, (x,y,u,v) in enumerate(boxes)]
                if category == "spur_gear" and number in (7, 9):
                    objects[0]["visible_counts"] = {"hole_count": 0}
                if category == "bearing" and number in (4, 12, 17, 36):
                    objects[0]["visible_counts"] = {"visible_ball_count": 0}
                if category == "bearing" and number in (0, 5):
                    objects[0]["visible_counts"] = {"visible_ball_count": 8 if number == 0 else 7}
                if category == "flange" and number == 24:
                    for j in (0, 2):
                        objects[j]["visible_counts"] = {"hole_count": 4}
                source = dict(source, verified=True)
                scenes.append(dict(image=name, exhaustive=exhaustive, objects=objects,
                    viewing_conditions="Public-source physical-part photograph; see retained image and source description. "
                    + ("Scene reviewed exhaustively." if exhaustive else "Partial target annotation; additional components or clipped profiles present."),
                    provenance=source))
                preview = image.convert("RGB")
                annotation = ImageDraw.Draw(preview)
                for j, obj in enumerate(objects):
                    annotation.rectangle(obj["box"], outline="red", width=4)
                    annotation.text(tuple(obj["box"][:2]), str(j), fill="red")
                preview.thumbnail((590, 370))
                x, y = index % 2 * 600, index // 2 * 400
                sheet.paste(preview, (x, y))
                draw.text((x, y+375), name + f" exhaustive={exhaustive}", fill="black")
        sheet.save(OUT / f"boxes-{category}.jpg")
    (OUT / "annotations.draft.json").write_text(json.dumps(dict(images=scenes), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
