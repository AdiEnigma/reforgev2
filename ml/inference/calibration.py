"""Public calibration evidence in original RGB pixel coordinates and millimetres."""
import math

import cv2
import numpy as np


def points(value, count, shape=None):
    result=np.asarray(value,dtype=np.float64)
    if result.shape!=(count,2) or not np.isfinite(result).all():
        raise ValueError(f"Expected {count} finite [x,y] image coordinates")
    if shape is not None:
        h,w=shape[:2]
        if np.any(result < -.5) or np.any(result > [w-.5,h-.5]):
            raise ValueError("Calibration evidence lies outside its source image")
    return result


def positive(value, name):
    number=float(value)
    if not math.isfinite(number) or number<=0: raise ValueError(f"{name} must be finite and positive")
    return number


def homography(corners):
    """Corners trace the 210, 297, 210, 297 mm edges in cyclic order."""
    xy=points(corners,4)
    dst=np.array([[0,0],[210,0],[210,297],[0,297]],np.float32)
    contour=xy.astype(np.float32)
    if not cv2.isContourConvex(contour) or cv2.contourArea(contour)<4:
        raise ValueError("A4 corners must form a nondegenerate convex quadrilateral in cyclic order")
    matrix=cv2.getPerspectiveTransform(contour,dst)
    if not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix)<3: raise ValueError("Degenerate A4 projection")
    return matrix


def normalize_evidence(raw,shape):
    raw=raw or {"scenario":"uncalibrated"}
    if not isinstance(raw,dict): raise ValueError("Each calibration entry must be a JSON object")
    mode=raw.get("scenario","uncalibrated")
    if mode=="uncalibrated": return {"scenario":mode}
    if mode=="a4":
        corners=points(raw.get("corners_px"),4,shape)
        homography(corners)
        if "dimensions_mm" in raw and list(raw["dimensions_mm"])!=[210,297]:
            raise ValueError("A4 reference dimensions must be [210,297] mm")
        result=dict(scenario=mode,corners_px=corners.tolist(),dimensions_mm=[210,297])
        if "coplanar_reference" in raw:
            r=raw["coplanar_reference"]
            if r.get("confirmed_on_reference_plane") is not True:
                raise ValueError("A4 feature endpoints must be explicitly confirmed coplanar")
            if not r.get("feature_id"): raise ValueError("Missing coplanar reference feature identifier")
            result["coplanar_reference"]=dict(feature_id=r["feature_id"],endpoints_px=points(r["endpoints_px"],2,shape).tolist(),
                                              confirmed_on_reference_plane=True)
        return result
    if mode!="manual": raise ValueError(f"Unknown calibration scenario {mode!r}")
    feature=raw.get("feature_id")
    if not isinstance(feature,str) or not feature: raise ValueError("Manual evidence needs a named reference feature")
    multiplier={"mm":1,"cm":10,"m":1000,"in":25.4}.get(raw.get("units","mm"))
    if multiplier is None: raise ValueError("Unsupported manual reference units")
    result=dict(scenario=mode,feature_id=feature,value=positive(raw.get("value"),"Reference length")*multiplier,units="mm")
    if raw.get("endpoints_px") is not None:
        ends=points(raw["endpoints_px"],2,shape)
        if np.linalg.norm(ends[1]-ends[0])<1: raise ValueError("Reference endpoints coincide")
        result["endpoints_px"]=ends.tolist()
    if feature=="surface_chord" and "endpoints_px" not in result:
        raise ValueError("A surface chord needs two indicated image endpoints")
    if raw.get("uncertainty") is not None:
        u=float(raw["uncertainty"])*multiplier
        if not math.isfinite(u) or u<0: raise ValueError("Invalid reference uncertainty")
        result["uncertainty"]=u
    return result


def scale_evidence(evidence, view_ratios, ratio_sigma=None):
    """Evaluate one observation. Ratios are relative to max 3D bounding dimension."""
    mode=evidence["scenario"]
    result={"scenario":mode,"scale_mm":None,"uncertainty_mm":None}
    if mode=="uncalibrated": return result
    reference=evidence
    if mode=="a4":
        matrix=homography(evidence["corners_px"])
        result["image_to_paper_mm"]=matrix.tolist()
        if "coplanar_reference" not in evidence:
            result["reason"]="Paper-plane coordinates are available. Object height and pose remain unresolved."
            return result
        reference=evidence["coplanar_reference"]
        xy=cv2.perspectiveTransform(points(reference["endpoints_px"],2)[None],matrix)[0]
        value=float(np.linalg.norm(xy[0]-xy[1]))
        origin="geometrically_derived"
    else:
        value=evidence["value"]
        origin="user_provided"
    name=reference["feature_id"]
    slot="reference_chord_ratio" if name=="surface_chord" else name
    ratio=view_ratios.get(slot)
    result.update(feature=name,value_mm=value,reference_origin=origin)
    if ratio is None or not np.isfinite(ratio) or ratio<=.0001:
        result["reason"]="No supported positive visible ratio for the named reference"
        return result
    scale=value/ratio
    result["scale_mm"]=scale
    # Unknown measurement or model variance precludes a quantified absolute uncertainty.
    sigma=(ratio_sigma or {}).get(slot)
    observed=reference.get("uncertainty")
    if sigma is not None and observed is not None:
        result["uncertainty_mm"]=scale*math.hypot(observed/value,sigma/ratio)
    return result

