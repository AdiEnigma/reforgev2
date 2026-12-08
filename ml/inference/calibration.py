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
    weights=np.column_stack((xy,np.ones(4)))@matrix[2]
    if np.any(weights*weights[0]<=0) or min(abs(weights))<.05*max(abs(weights)):
        raise ValueError("A4 homography crosses the horizon or has extreme foreshortening")
    inverse=np.linalg.inv(matrix)
    back=cv2.perspectiveTransform(dst.astype(float)[None],inverse)[0]
    if np.max(np.linalg.norm(back-xy,axis=1))>.25:
        raise ValueError("A4 homography failed corner reprojection")
    return matrix


def normalize_evidence(raw,shape):
    raw=raw or {"scenario":"uncalibrated"}
    if not isinstance(raw,dict): raise ValueError("Each calibration entry must be a JSON object")
    mode=raw.get("scenario","uncalibrated")
    if mode=="uncalibrated":
        return {k:raw[k] for k in ("scenario","reason") if k in raw} | {"scenario":mode}
    if mode=="a4":
        corners=points(raw.get("corners_px"),4,shape)
        homography(corners)
        if "dimensions_mm" in raw and list(raw["dimensions_mm"])!=[210,297]:
            raise ValueError("A4 reference dimensions must be [210,297] mm")
        result=dict(scenario=mode,corners_px=corners.tolist(),dimensions_mm=[210,297])
        if raw.get("projection") in ("orthographic","perspective"):
            result["projection"]=raw["projection"]
        if raw.get("intrinsics") is not None:
            result["intrinsics"]=intrinsic_matrix(raw).tolist()
        if raw.get("face_on_paper_plane") is True:
            result["face_on_paper_plane"]=True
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
    if mode=="uncalibrated":
        if evidence.get("reason"): result["reason"]=evidence["reason"]
        return result
    reference=evidence
    if mode=="a4":
        matrix=homography(evidence["corners_px"])
        result["image_to_paper_mm"]=matrix.tolist()
        if "pose_reference" in evidence:
            pose=evidence["pose_reference"]
            ratio=view_ratios.get(pose["feature"])
            result.update(pose,reference_origin="A4 pose and known feature-plane height",method="a4_pose_elevated")
            if ratio and ratio>0: result["scale_mm"]=pose["value_mm"]/ratio
            else: result["reason"]="No usable dimension ratio for the elevated reference feature."
            return result
        if "coplanar_reference" not in evidence:
            result["reason"]="Paper-plane coordinates are available. Object height and pose remain unresolved."
            return result
        reference=evidence["coplanar_reference"]
        xy=cv2.perspectiveTransform(points(reference["endpoints_px"],2)[None],matrix)[0]
        value=float(np.linalg.norm(xy[0]-xy[1]))
        origin="geometrically_derived"
        result["method"]="a4_coplanar_endpoints"
    else:
        value=evidence["value"]
        origin="user_provided"
        result["method"]="manual_surface_chord" if reference["feature_id"]=="surface_chord" else "manual_named_dimension"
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


def intrinsic_matrix(evidence):
    k=np.asarray(evidence.get("intrinsics"),float)
    if k.shape!=(3,3) or not np.isfinite(k).all() or min(k[0,0],k[1,1])<=0 or not np.allclose(k[2],[0,0,1]):
        raise ValueError("Invalid intrinsic matrix")
    return k


PAPER_CORNERS=np.float64([[0,0,0],[210,0,0],[210,297,0],[0,297,0]])


def paper_pose(xy,k):
    ok,r,t=cv2.solvePnP(PAPER_CORNERS,xy,k,None,flags=cv2.SOLVEPNP_IPPE)
    if not ok or not np.isfinite(r).all() or not np.isfinite(t).all():
        raise ValueError("A4 pose unavailable")
    projected=cv2.projectPoints(PAPER_CORNERS,r,t,k,None)[0][:,0]
    error=float(np.max(np.linalg.norm(projected-xy,axis=1)))
    rotation=cv2.Rodrigues(r)[0]
    if error>1.5 or np.min(PAPER_CORNERS@rotation[2]+t[2,0])<=0:
        raise ValueError("Inconsistent A4 pose")
    return rotation,t.ravel(),error


def phase3_evidence(raw, rgb):
    """Resolve explicitly indicated A4 sheets and optional known feature-plane height."""
    if not raw or raw.get("scenario")!="a4":
        return raw
    raw=dict(raw)
    if raw.get("corners_px") is None:
        gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        edges=cv2.Canny(cv2.GaussianBlur(gray,(5,5),0),30,90)
        contours=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
        k=intrinsic_matrix(raw) if raw.get("intrinsics") is not None else None
        candidates=[]
        for contour in contours:
            p=cv2.approxPolyDP(contour,.018*cv2.arcLength(contour,True),True)
            if len(p)!=4 or not cv2.isContourConvex(p) or not .14*gray.size<cv2.contourArea(p)<.97*gray.size: continue
            xy=p[:,0].astype(float)
            if np.any(xy<3) or np.any(xy>[gray.shape[1]-4,gray.shape[0]-4]): continue
            xy=cv2.cornerSubPix(gray,xy.astype(np.float32),(3,3),(-1,-1),
                                (cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_MAX_ITER,25,.04)).astype(float)
            for ordered in (xy,np.roll(xy,-1,axis=0)):
                try:
                    homography(ordered)
                    if k is not None:
                        _,_,error=paper_pose(ordered,k)
                    else:
                        sides=np.linalg.norm(ordered-np.roll(ordered,-1,axis=0),axis=1)
                        families=(sides[:2]+sides[2:])/2
                        error=abs(families[1]/families[0]-297/210)
                        if error>.14 or max(abs(sides[:2]-sides[2:])/families)>.12: continue
                except ValueError:
                    continue
                candidates.append((cv2.contourArea(p),error,ordered))
        if not candidates:
            return {"scenario":"uncalibrated","reason":"A4 boundary or short-edge ordering could not be established. Supply ordered corners."}
        area=max(c[0] for c in candidates)
        raw["corners_px"]=min((c for c in candidates if c[0]>=.97*area),key=lambda c:c[1])[2].tolist()
    if "elevated_reference" in raw:
        reference=raw["elevated_reference"]
        k=intrinsic_matrix(raw)
        xy=points(raw["corners_px"],4,rgb.shape)
        rotation,t,error=paper_pose(xy,k)
        normal=rotation[:,2]
        height=positive(reference["height_above_paper_mm"],"Feature plane height")
        plane_distance=abs(normal@t)
        if height>=plane_distance: raise ValueError("Elevated reference plane reaches or passes the camera")
        translation=t-np.sign(normal@t)*height*normal
        matrix=k@np.column_stack((rotation[:,:2],translation))
        ends=points(reference["endpoints_px"],2,rgb.shape)
        plane=cv2.perspectiveTransform(ends[None],np.linalg.inv(matrix))[0]
        if np.any((plane@rotation[2,:2]+translation[2])<=0): raise ValueError("Feature behind camera")
        raw["_pose_reference"]=dict(feature=reference["feature_id"],value_mm=positive(np.linalg.norm(plane[0]-plane[1]),"Feature span"),
                                    height_above_paper_mm=height,reprojection_error_px=error)
    return raw


def affine_diameter(evidence, observation, axial_ratio=0.):
    """Weak-perspective circular OD estimate on an oblique A4 view.

    A foreshortened sheet with parallel opposite edges supports weak perspective.
    Circular OD projected perpendicular to the tilt retains its diameter even
    for an elevated parallel face under scaled orthographic projection.
    """
    if evidence["scenario"]!="a4" or observation["anchor"]!="outer_diameter":
        return None
    if evidence.get("projection")=="perspective" or "intrinsics" in evidence:
        return None
    p=np.asarray(evidence["corners_px"])
    closure=np.linalg.norm(p[0]+p[2]-p[1]-p[3])
    axes=np.column_stack(((p[1]-p[0])/210,(p[3]-p[0])/297))
    directions,scales,_=np.linalg.svd(axes)
    extent=observation["details"].get("transverse_extent_px")
    if not extent or scales[0]<=0: return None
    aspect=scales[1]/scales[0]
    observed=observation["details"].get("face_aspect",0)
    alignment=abs(directions[:,0]@observation["details"].get("major_axis",[0,0]))
    projected_aspect=aspect+axial_ratio*np.sqrt(1-aspect**2)
    if alignment<.94 or closure>.003*min(np.linalg.norm(np.diff(p,axis=0),axis=1)) or not .45<aspect<.94 or min(abs(aspect-observed),abs(projected_aspect-observed))>.08:
        return None
    return extent/scales[0]
