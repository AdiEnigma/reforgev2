"""Image-derived nested component recovery without category overrides."""
import cv2
import numpy as np

from ml.inference.analytical import ellipse, radial, teeth
from .models import bbox, crop, iou, quality
from .pipeline import localized


def geometric_components(rgb):
    gray = cv2.bilateralFilter(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 5, 28, 4)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    found = []
    for image in (binary, 255-binary):
        contours, hierarchy = cv2.findContours(image, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
        for index, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            if not .006 < area/image.size < .8:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if x == 0 or y == 0 or x+w == image.shape[1] or y+h == image.shape[0]:
                continue
            fit = ellipse(contour)
            if fit is None:
                continue
            center, matrix, diameter, aspect, error = fit
            if diameter < 24 or aspect < .38 or error > .10:
                continue
            periodic = teeth(radial((contour[:, 0]-center) @ matrix))
            openings = []
            for j, inner in enumerate(contours):
                if hierarchy[0, j, 3] != index or cv2.contourArea(inner) < 14:
                    continue
                opening = ellipse(((inner[:, 0]-center) @ matrix).astype(np.float32)[:, None])
                if opening is None:
                    continue
                offset, _, size, roundness, residual = opening
                radius = np.linalg.norm(offset)/diameter
                ratio = size/diameter
                if .12 < radius < .47 and roundness > .73 and residual < .075 and radius+ratio/2 < .49:
                    openings.append((offset, ratio, radius))
            repeated = False
            for opening in openings:
                group = [item for item in openings if abs(item[1]-opening[1]) < .035 and abs(item[2]-opening[2]) < .035]
                if len(group) < 3:
                    continue
                angles = np.sort([np.arctan2(*item[0][::-1]) for item in group])
                gaps = np.diff(np.r_[angles, angles[0]+2*np.pi])
                repeated |= gaps.std()/gaps.mean() < .19
            if not periodic and not repeated:
                continue
            box = [x, y, x+w, y+h]
            if any(iou(box, item["box"]) > .8 for item in found):
                continue
            found.append(dict(box=box, fit_error=float(error), periodic_teeth=periodic,
                              repeated_openings=bool(repeated)))
    return sorted(found, key=lambda item: item["fit_error"])[:3]


def recover_nested(rgb, rows, model, engine, args, chosen):
    wrappers = [row for row in rows if row["category"] == "unknown"]
    if not wrappers:
        return rows
    proposals = []
    for component in geometric_components(rgb):
        x, y, u, v = component["box"]
        area = (u-x)*(v-y)
        enclosing = any(x >= parent["box"][0] and y >= parent["box"][1]
                        and u <= parent["box"][2] and v <= parent["box"][3]
                        and area < .6*(parent["box"][2]-parent["box"][0])*(parent["box"][3]-parent["box"][1])
                        for parent in wrappers)
        if not enclosing or any(row["category"] != "unknown" and iou(component["box"], row["box"]) >= .5 for row in rows):
            continue
        region = np.zeros(rgb.shape[:2], bool)
        region[y:v, x:u] = True
        context, _, transform = crop(rgb, region, 1024, 1/1.1)
        regions = engine.run(engine.segment, context, None, args.grid, None, True)
        refined = []
        for local_mask, sam_score, stability in regions:
            if set(quality(local_mask,sam_score)) - {"clipped"} or stability < .72:
                continue
            mask = cv2.warpAffine(local_mask.astype(np.uint8), transform, rgb.shape[1::-1],
                                  flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST) > 0
            if iou(bbox(mask), component["box"]) < .70:
                continue
            contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
            boundary=max(contours,key=cv2.contourArea)
            fit=ellipse(boundary)
            periodic=None
            if fit is not None:
                center,matrix,_,aspect,error=fit
                if aspect>.55 and error<.20:
                    periodic=teeth(radial((boundary[:,0]-center)@matrix))
            refined.append(dict(mask=mask, box=bbox(mask), score=sam_score, stability=stability,
                rank=1-component["fit_error"], flags=[], geometric_proposal=component,
                boundary_tooth_evidence=periodic,
                proposal_quality_method="closed component with repeated structure; unchanged analytical tooth test before duplicate selection"))
        if refined:
            proposals.append(max(refined,key=lambda row:(row["boundary_tooth_evidence"] is not None,row["score"],row["stability"])))
    recovered = localized(model, rgb, proposals, args, chosen["variant"])
    for row in recovered:
        row["source"] = "RGB component proposal + local SAM2.1"
    retained = [row for row in recovered if row["category"] != "unknown" and row["rank"] >= chosen["cutoff"]]
    return sorted([*rows, *retained], key=lambda row: -row["rank"])
