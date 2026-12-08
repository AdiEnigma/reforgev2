"""End-to-end predicted CAD evaluation in the generators' common +Z frame."""
import gzip
import hashlib
from pathlib import Path
import tempfile
import time
import numpy as np
from scipy.spatial import cKDTree

from ml.datasets.loader import CLASSES
from ml.evaluation.classification import fraction


def select_components(index, per_category=2):
    ids=set()
    for cat in CLASSES[:-1]:
        group=[item["component_id"] for item in index if item["category"]==cat]
        ordered=sorted(group,key=lambda cid:hashlib.sha256(("reforge-phase2-cad-v1/"+cid).encode()).digest())
        ids.update(ordered[:per_category])
    return ids


def tessellation(shape):
    size=shape.BoundingBox()
    vertices,triangles=shape.tessellate(max(size.xlen,size.ylen,size.zlen)*.0006,.14)
    return np.array([v.toTuple() for v in vertices]),np.asarray(triangles,dtype=np.int64)


def surface_points(v,tri,rng,n=4096):
    points=v[tri]
    a,b,c=points[:,0,:],points[:,1,:],points[:,2,:]
    areas=np.linalg.norm(np.cross(b-a,c-a),axis=-1)
    face=rng.choice(len(areas),size=n,p=areas/areas.sum())
    u=np.sqrt(rng.uniform(size=(n,1)))
    t=rng.uniform(size=(n,1))
    return (1-u)*a[face]+u*(1-t)*b[face]+u*t*c[face]


def occupancy(v,tri,lo,hi,n):
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk,numpy_to_vtkIdTypeArray,vtk_to_numpy
    points=vtk.vtkPoints()
    points.SetData(numpy_to_vtk(np.ascontiguousarray(v),deep=True))
    polys=vtk.vtkCellArray()
    polys.SetData(numpy_to_vtkIdTypeArray(np.arange(0,tri.size+1,3,dtype=np.int64),deep=True),
                  numpy_to_vtkIdTypeArray(np.ascontiguousarray(tri.ravel()),deep=True))
    poly=vtk.vtkPolyData()
    poly.SetPoints(points)
    poly.SetPolys(polys)
    spacing=(hi-lo)/n
    origin=lo+.5*spacing
    stencil=vtk.vtkPolyDataToImageStencil()
    stencil.SetInputData(poly)
    stencil.SetOutputOrigin(*origin)
    stencil.SetOutputSpacing(*spacing)
    stencil.SetOutputWholeExtent(0,n-1,0,n-1,0,n-1)
    stencil.SetTolerance(0.)
    convert=vtk.vtkImageStencilToImage()
    convert.SetInputConnection(stencil.GetOutputPort())
    convert.SetInsideValue(1)
    convert.SetOutsideValue(0)
    convert.SetOutputScalarTypeToUnsignedChar()
    convert.Update()
    return vtk_to_numpy(convert.GetOutput().GetPointData().GetScalars()).copy().astype(bool)


def distances(pred,truth,pred_vol,true_vol,normalize,n=64):
    p,pt=pred
    t,tt=truth
    if normalize:
        ps=np.ptp(p,axis=0).max()
        ts=np.ptp(t,axis=0).max()
        p=p/ps
        t=t/ts
        pred_vol/=ps**3
        true_vol/=ts**3
    lo=np.minimum(p.min(axis=0),t.min(axis=0))
    hi=np.maximum(p.max(axis=0),t.max(axis=0))
    margin=.005*(hi-lo)
    po=occupancy(p,pt,lo-margin,hi+margin,n)
    to=occupancy(t,tt,lo-margin,hi+margin,n)
    p_pts=surface_points(p,pt,np.random.default_rng(4742))
    t_pts=surface_points(t,tt,np.random.default_rng(4743))
    chamfer=.5*(cKDTree(p_pts).query(t_pts)[0].mean()+cKDTree(t_pts).query(p_pts)[0].mean())
    return dict(volumetric_iou=fraction((po&to).sum(),(po|to).sum()),chamfer=float(chamfer),
                volume_absolute_relative_error=abs(pred_vol-true_vol)/true_vol,
                bounding_dimension_mae=float(np.abs(np.ptp(p,axis=0)-np.ptp(t,axis=0)).mean()))


class Reconstruction:
    def __init__(self,data_root):
        self.root=Path(data_root)
        self.rows=[]

    def attempt(self,component,result,mode):
        # Only the production inference result supplies generator inputs. Truth
        # file/mesh is opened strictly after an independent predicted STEP exists.
        row=dict(component_id=component["component_id"],true_category=component["category"],
                 mode=mode,predicted_category=result["predicted_category"],valid=False,step_exported=False)
        self.rows.append(row)
        row["reconstruction_status"]=result["reconstruction_status"]
        recipe=result.get("recipe")
        if not recipe:
            row.update(status="insufficient_evidence",reason=result.get("reconstruction_diagnostics") or
                       result.get("unresolved_features") or ["No validated recipe parameters were available."])
            return
        import cadquery as cq
        try:
            with tempfile.TemporaryDirectory(prefix="reforge-predicted-") as tmp:
                path=Path(tmp)/"prediction.step"
                from ml.inference.cad_export import export_prediction
                start=time.perf_counter()
                reloaded=export_prediction(result,path)
                row["export_seconds"]=time.perf_counter()-start
                row["valid"]=True
                row["reconstruction_status"]=result["reconstruction_status"]
                row["step_exported"]=True
                row["export_metadata"]=result["export_metadata"]
                truth_path=Path(tmp)/"truth.step"
                truth_path.write_bytes(gzip.decompress((self.root/component["step"]).read_bytes()))
                truth=cq.importers.importStep(str(truth_path)).val()
            p,t=tessellation(reloaded),tessellation(truth)
            pv,tv=reloaded.Volume(),truth.Volume()
            row["normalized"]=distances(p,t,pv,tv,normalize=True)
            if mode=="calibrated_multi" and result.get("physical_parameters") and result.get("scale_status") not in ("assumed","unknown","relative"):
                row["metric_mm"]=distances(p,t,pv,tv,normalize=False)
            row["status"]="success"
        except Exception as exc:
            row.update(status="failed",reconstruction_status=result["reconstruction_status"],
                       reason=result.get("reconstruction_diagnostics") or [f"{type(exc).__name__}: {exc}"])

    def summary(self):
        def group(rows):
            summary=dict(attempted=len(rows),recipe_returned=sum(r["status"]!="insufficient_evidence" for r in rows),
                         valid_cad=sum(r["valid"] for r in rows),step_exported=sum(r["step_exported"] for r in rows),
                         valid_cad_rate=fraction(sum(r["valid"] for r in rows),len(rows)),
                         step_export_rate=fraction(sum(r["step_exported"] for r in rows),len(rows)))
            for status in ("complete","approximate","exterior_only","insufficient_evidence"):
                count=sum((r["reconstruction_status"]==status if r["step_exported"] else status=="insufficient_evidence") for r in rows)
                summary[status]=count
                summary[status+"_rate"]=fraction(count,len(rows))
            for kind in ("normalized","metric_mm"):
                values=[r[kind] for r in rows if kind in r]
                summary[kind]=dict(n=len(values))
                for name in ("volumetric_iou","chamfer","volume_absolute_relative_error","bounding_dimension_mae"):
                    scores=[v[name] for v in values if v[name] is not None]
                    summary[kind][name]=float(np.mean(scores)) if scores else None
                summary[kind]["iou_across_all_attempts"]=fraction(sum(v["volumetric_iou"] or 0. for v in values),len(rows))
            reasons={}
            for row in rows:
                reasons_for_row=row.get("reason",[])
                if isinstance(reasons_for_row,str): reasons_for_row=[reasons_for_row]
                for reason in reasons_for_row:
                    reasons[reason]=reasons.get(reason,0)+1
            summary["failure_reasons"]=reasons
            return summary
        return dict(method="Stratified deterministic component selection before prediction. Group includes every abstention and failure. Canonical component origin and +Z orientation, no fitted translation or rotation. 64^3 voxel cell centers on joint AABB with 0.5% padding per side. Symmetric mean Euclidean Chamfer from 4096 area-weighted samples per shape. Normalized metrics divide each part by its own maximum bounding dimension. Millimetre metrics use predicted calibration without scaling alignment.",
                    by_mode={m:group([r for r in self.rows if r["mode"]==m]) for m in ("calibrated_multi","uncalibrated_multi")},
                    by_category={m:{c:group([r for r in self.rows if r["mode"]==m and r["true_category"]==c])
                                    for c in CLASSES[:-1]} for m in ("calibrated_multi","uncalibrated_multi")},
                    records=self.rows)

