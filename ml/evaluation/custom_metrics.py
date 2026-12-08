"""Independent measurements for the custom-image CLI. No model inputs originate here."""
import json
import math

import numpy as np
from PIL import Image

from ml.datasets.loader import SEMANTICS
from ml.evaluation.classification import fraction
from ml.evaluation.reconstruction import distances, tessellation


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def comparisons(truth, predicted, excluded=(), counts=False):
    rows = []
    for name in sorted(set(truth) | set(predicted)):
        actual, estimate = truth.get(name), predicted.get(name)
        reason = None
        if actual is None:
            reason = "No independent reference"
        elif isinstance(actual, bool) or not isinstance(actual, (float, int)) or not math.isfinite(actual):
            reason = "Invalid numeric reference"
        elif counts and (actual < 0 or int(actual) != actual):
            reason = "Invalid count reference"
        elif name in excluded:
            reason = "Calibration feature excluded from independent errors"
        elif estimate is None:
            reason = "No matching prediction at the required scale or feature"
        error = None if reason else abs(estimate - actual)
        rows.append(dict(parameter=name, actual=actual, predicted=estimate, absolute_error=error,
                         percentage_error=100 * error / abs(actual) if error is not None and actual else None,
                         reason=reason or ("Zero reference, percentage undefined" if not actual else None)))
    return rows


def error_summary(rows, counts=False):
    errors = [r["absolute_error"] for r in rows if r["absolute_error"] is not None]
    result = dict(references=sum(r["actual"] is not None for r in rows), matched=len(errors),
                  mae=fraction(sum(errors), len(errors)))
    if counts:
        result["exact_accuracy"] = fraction(errors.count(0), len(errors))
    else:
        percentages = [r["percentage_error"] for r in rows if r["percentage_error"] is not None]
        result.update(rmse=math.sqrt(sum(e*e for e in errors)/len(errors)) if errors else None,
                      mape=fraction(sum(percentages), len(percentages)), mape_n=len(percentages))
    return result


def segmentation(images, views):
    totals = np.zeros(3, dtype=np.int64)
    matrix = np.zeros((len(SEMANTICS), len(SEMANTICS)), dtype=np.int64)
    coverage = {"object": 0, "semantic": 0}
    issues = []
    for path, view in zip(images, views):
        for kind in coverage:
            source = path.parent / "masks" / f"{path.name}.{kind}.png"
            if not source.exists():
                continue
            try:
                with Image.open(source) as im:
                    target = np.array(im)
                predicted = view[kind + "_mask"]
                if target.shape != predicted.shape:
                    raise ValueError("Expected a single channel in original image coordinates")
                if kind == "object":
                    mask = target != 0
                    totals += [(mask & predicted).sum(), (~mask & predicted).sum(), (mask & ~predicted).sum()]
                else:
                    valid = target != 255
                    ids = target[valid].astype(np.int64)
                    if np.any((ids < 0) | (ids >= len(matrix))):
                        raise ValueError("Unknown semantic class ID")
                    matrix += np.bincount(ids * len(matrix) + predicted[valid],
                                          minlength=matrix.size).reshape(matrix.shape)
                coverage[kind] += 1
            except (ValueError, OSError) as exc:
                issues.append(f"{source.name}: {exc}")
    tp, fp, fn = map(int, totals)
    intersection = matrix.diagonal()
    union = matrix.sum(1) + matrix.sum(0) - intersection
    fg = (np.arange(len(matrix)) > 0) & (union > 0)
    return dict(views=len(images), reference_views=coverage, tp=tp, fp=fp, fn=fn,
                object_iou=fraction(tp,tp+fp+fn), dice_f1=fraction(2*tp,2*tp+fp+fn),
                precision=fraction(tp,tp+fp), recall=fraction(tp,tp+fn),
                semantic_miou=float(np.mean(intersection[fg]/union[fg])) if fg.any() else None,
                semantic_classes=int(fg.sum()), issues=issues,
                undefined_reason="No usable reference pixels or zero metric denominator")


def stl_reference(path):
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy
    reader = vtk.vtkSTLReader()
    reader.SetFileName(str(path))
    reader.Update()
    mesh = reader.GetOutput()
    edges = vtk.vtkFeatureEdges()
    edges.SetInputData(mesh)
    edges.FeatureEdgesOff()
    edges.ManifoldEdgesOff()
    edges.Update()
    if not mesh.GetNumberOfCells() or edges.GetOutput().GetNumberOfCells():
        raise ValueError("STL must contain closed manifold triangles")
    points = vtk_to_numpy(mesh.GetPoints().GetData()).astype(float)
    triangles = vtk_to_numpy(mesh.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    mass = vtk.vtkMassProperties()
    mass.SetInputData(mesh)
    mass.Update()
    return (points, triangles), mass.GetVolume()


def geometry(folder, shape, calibrated):
    result = dict(normalized=None, physical_mm=None)
    try:
        if shape is None:
            raise ValueError("No verified reconstruction")
        if (folder / "reference.step").exists():
            import cadquery as cq
            ref = cq.importers.importStep(str(folder / "reference.step")).val()
            if not ref.isValid() or not ref.Solids():
                raise ValueError("Invalid reference STEP")
            mesh, volume = tessellation(ref), ref.Volume()
        elif (folder / "reference.stl").exists():
            mesh, volume = stl_reference(folder / "reference.stl")
        else:
            raise ValueError("No reference STEP or STL")
        if not math.isfinite(volume) or volume <= 0:
            raise ValueError("Invalid reference volume")
        args = tessellation(shape), mesh, shape.Volume(), volume
        result["normalized"] = distances(*args, normalize=True)
        if calibrated:
            result["physical_mm"] = distances(*args, normalize=False)
        else:
            result["reason"] = "Physical scale unavailable"
    except Exception as exc:
        result["reason"] = str(exc)
    return result


def raster_view(mesh, camera):
    from ml.preprocessing.rendering.views import raster
    v, t = mesh
    w, h = camera["size"]
    pose = np.asarray(camera["world_to_camera"], float)
    xyz = v @ pose[:3,:3].T + pose[:3,3]
    if not np.isfinite(xyz).all() or xyz[:,2].min() <= 0 or w != h:
        raise ValueError("Expected a square camera with mesh in front")
    perspective = camera["projection"] == "perspective"
    if perspective:
        uv = xyz @ np.asarray(camera["intrinsics"]).T
        xy = uv[:,:2] / uv[:,2,None]
    else:
        if camera["projection"] != "orthographic" or camera["parallel_half_height"] <= 0:
            raise ValueError("Invalid orthographic projection")
        xy = xyz[:,:2] * w/(2*camera["parallel_half_height"]) + (w-1)/2
    _, faces, _ = raster(np.column_stack((xy, xyz[:,2])), t, np.zeros(len(t),np.int32), w, 1, perspective)
    return faces


def preview_and_consistency(shape, images, views, destination, calibrated):
    from ml.preprocessing.rendering.views import camera
    scores = {}
    if shape is None:
        return dict(iou=scores, reason="No verified reconstruction")
    mesh = tessellation(shape)
    v, t = mesh
    cam, _ = camera(v, 5, 384, np.random.default_rng(0), False)
    faces = raster_view(mesh, cam)
    normals = np.cross(v[t[:,1]]-v[t[:,0]], v[t[:,2]]-v[t[:,0]])
    lighting = np.abs(normals @ np.array([.4,-.5,.7])) / np.maximum(np.linalg.norm(normals,axis=1),1e-12)
    preview = np.full((*faces.shape,3), 245, np.uint8)
    preview[faces>=0] = (0.4+0.6*lighting[faces[faces>=0],None])*np.array([102,154,187])
    Image.fromarray(preview).save(destination/"preview.png")
    path = images[0].parent/"cameras.json"
    if not path.exists() or not calibrated:
        return dict(iou=scores, reason="Requires calibrated CAD and registered camera poses in its frame")
    try:
        cameras = read_json(path)
        if not isinstance(cameras,dict):
            raise ValueError("Expected cameras keyed by image filename")
    except (ValueError,OSError) as exc:
        return dict(iou=scores, reason=f"Invalid cameras.json: {exc}")
    reasons = {}
    for image, view in zip(images, views):
        try:
            cam = cameras[image.name]
            mask = view["object_mask"]
            if tuple(cam["size"]) != mask.shape[::-1]:
                raise ValueError("Camera and photograph dimensions differ")
            silhouette = raster_view(mesh, cam) >= 0
            Image.fromarray(silhouette).save(destination/f"{image.name}.silhouette.png")
            scores[image.name] = fraction((silhouette & mask).sum(), (silhouette | mask).sum())
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            reasons[image.name] = str(exc)
    return dict(iou=scores, issues=reasons)
