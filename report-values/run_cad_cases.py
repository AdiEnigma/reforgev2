"""Nine fixed synthetic cases for measured replacement of the old CAD table."""
import sys,json,gzip,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import numpy as np, torch
from scipy.spatial import cKDTree
from time import perf_counter
from PIL import Image
from ml.datasets.loader import ComponentDataset
from ml.vision4e.four_class import load
from scripts.compare_reconstruction_4f import LegacyCategoryLayout
from ml.inference.cad_export import export_prediction
from ml.evaluation.reconstruction import tessellation,distances,surface_points
from ml.evaluation.custom_metrics import comparisons,error_summary,raster_view
from ml.preprocessing.rendering.views import camera

OUT=ROOT/'report-values'; DEST=OUT/'fresh/cad-cases'; DEST.mkdir(exist_ok=True,parents=True)
def write(path,data): path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf8')
def preview(shape,path):
    v,t=tessellation(shape)
    cam,_=camera(v,5,384,np.random.default_rng(0),False)
    faces=raster_view((v,t),cam)
    normals=np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]])
    lighting=np.abs(normals@np.array([.4,-.5,.7]))/np.maximum(np.linalg.norm(normals,axis=1),1e-12)
    rgb=np.full((*faces.shape,3),245,np.uint8)
    rgb[faces>=0]=(0.4+0.6*lighting[faces[faces>=0],None])*np.array([102,154,187])
    Image.fromarray(rgb).save(path)
def main():
    torch.set_num_threads(2)
    previous=json.loads((ROOT/'benchmarks/results/4f-vs-4b-reconstruction/comparison.json').read_bytes())
    ids=[]
    for cat in ('flange','spur_gear','bearing'):
        ids.extend(sorted({r['component_id'] for r in previous['phase4f']['metrics']['records'] if r['true_category']==cat})[:3])
    write(OUT/'cad-selection.json',dict(ids=ids,rule='First three lexically sorted IDs per supported category from the existing matched 30-component protocol; frozen before inference.',views='all stored views',scale='loader-provided calibration only',sam=False,temperature=1.,solver='analytical',note='Separate multi-view CAD diagnostic, not the SAM gear-recovery pipeline.'))
    model=load(ROOT/'ml/checkpoints/phase4f/best.pt','cuda')
    write(OUT/'model-size.json',dict(parameters=sum(p.numel() for p in model.model.parameters()),
        trainable_parameters=sum(p.numel() for p in model.model.parameters() if p.requires_grad),
        checkpoint_bytes=(ROOT/'ml/checkpoints/phase4f/best.pt').stat().st_size,
        config=model.model.config,classes=['spur_gear','flange','bearing','unknown']))
    model.model=LegacyCategoryLayout(model.model).eval();model.threshold=1.;model.solver_mode='analytical';model.use_sam=False
    data=ComponentDataset('test'); results=[]
    # Warm neural kernels; input dictionaries only.
    warm=next(i for i,r in enumerate(data.index) if r['component_id'] in ids)
    model.predict_views([s['inputs']['rgb'] for s in data[warm]])
    for index,entry in enumerate(data.index):
        if entry['component_id'] not in ids: continue
        folder=DEST/entry['component_id'];folder.mkdir(exist_ok=True)
        samples=data[index]; inputs=[s['inputs'] for s in samples]
        torch.cuda.synchronize();tick=perf_counter()
        views=model.predict_views([s['rgb'] for s in inputs],[s['calibration'] for s in inputs]); pred=model.fuse(views)
        torch.cuda.synchronize(); inference=perf_counter()-tick
        write(folder/'prediction.json',pred)
        row=dict(component_id=entry['component_id'],category=entry['category'],predicted_category=pred['predicted_category'],
            status=pred['reconstruction_status'],inference_seconds=inference,views=len(views),step_valid=False,
            scale_status=pred['scale_status'],output=folder.relative_to(OUT).as_posix())
        shape=None; tick=perf_counter()
        try:
            shape=export_prediction(pred,folder/'prediction.step')
            row.update(step_valid=bool(shape.isValid()),solid_count=len(shape.Solids()),volume_mm3=shape.Volume())
        except Exception as exc: row['export_error']=f'{type(exc).__name__}: {exc}'
        row['export_seconds']=perf_counter()-tick
        row['inference_export_seconds']=inference+row['export_seconds']
        # Open reference geometry, counts and measurements strictly after inference/export.
        record=data.record(index);component=record['component'];dims=component['verified_parameters'];valid=component['label_valid']
        excluded={s.get('feature') for s in pred['scale_observations'] if s.get('scale_mm') is not None}
        actual={k:v for k,v in dims.items() if valid.get(k) and not k.endswith('count') and k!='pressure_angle' and type(v) in (float,int)}
        count_truth={k:v for k,v in dims.items() if valid.get(k) and k.endswith('count')}
        row['dimensions']=comparisons(actual,pred['physical_parameters'],excluded)
        row['counts']=comparisons(count_truth,pred['discrete_parameters'],counts=True)
        row['dimension_summary']=error_summary(row['dimensions'])
        segment=[]
        for view,sample in zip(views,samples):
            p=np.asarray(view['object_mask'],bool);t=np.asarray(sample['targets']['object_mask'],bool)
            tp=int((p&t).sum()); fp=int((p&~t).sum()); fn=int((~p&t).sum())
            segment.append(dict(iou=tp/(tp+fp+fn),f1=2*tp/(2*tp+fp+fn),precision=tp/(tp+fp) if tp+fp else 0,recall=tp/(tp+fn)))
        row['neural_segmentation']={k:float(np.mean([s[k] for s in segment])) for k in segment[0]}
        if shape:
            import cadquery as cq
            truth_path=folder/'reference.step';truth_path.write_bytes(gzip.decompress((data.root/component['step']).read_bytes()))
            truth=cq.importers.importStep(str(truth_path)).val()
            p,t=tessellation(shape),tessellation(truth)
            row['normalized']=distances(p,t,shape.Volume(),truth.Volume(),True)
            if pred['scale_status']=='calibrated':
                row['metric_mm']=distances(p,t,shape.Volume(),truth.Volume(),False)
                pp=surface_points(*p,np.random.default_rng(4742));tt=surface_points(*t,np.random.default_rng(4743))
                a=cKDTree(pp).query(tt)[0];b=cKDTree(tt).query(pp)[0]
                row['metric_mm']['sampled_hausdorff']=float(max(a.max(),b.max()))
                row['metric_mm']['chamfer_squared_sum']=float((a*a).mean()+(b*b).mean())
            preview(shape,folder/'prediction-preview.png');preview(truth,folder/'reference-preview.png')
        Image.fromarray(inputs[0]['rgb']).save(folder/'input-view.png')
        results.append(row);write(OUT/'fresh-cad-results.json',results)
        print(row['component_id'],row['status'],row['step_valid'],flush=True)
    print('CAD measurements complete',flush=True)
if __name__=='__main__':main()
