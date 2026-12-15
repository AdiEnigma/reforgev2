"""Fresh frozen-policy model measurements; run with the project Python 3.11."""
import sys, json, hashlib, platform
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import cv2, numpy as np, torch
from types import SimpleNamespace
from time import perf_counter
from ml.vision4e.independent import freeze, Scores
from ml.vision4e.pipeline import checkpoint, export, classify_image
from ml.vision4e.models import Models
from ml.vision4e.improvements import infer, load_profile, GEAR_PROFILE
from ml.vision4e.improve4g import evaluate
from ml.vision4e.metrics import Metrics, match
from ml.vision4e.benchmark import dataset

OUT=ROOT/'report-values'
def save(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    torch.set_num_threads(2)
    policy=freeze(ROOT/'reports/phase4f/benchmark.json',ROOT/'ml/checkpoints/phase4f/best.pt')
    args=SimpleNamespace(**policy)
    model=checkpoint('phase4f','cuda')
    chosen=policy['selected']['phase4f']; model.temperature=chosen['temperature']
    components=load_profile(model.identifier,GEAR_PROFILE)
    engine=Models('cuda',policy['sam'],False,518)
    paths=['ml/vision4e/pipeline.py','ml/vision4e/improvements.py','ml/vision4e/features.py','ml/vision4e/gear_recovery.py','ml/vision4e/flange_recovery.py','ml/vision4e/models.py','ml/vision4e/four_class.py','report-values/references.json']
    save(OUT/'run-protocol.json',dict(policy=policy,accepted_components=components,
        python=platform.python_version(),torch=torch.__version__,gpu=torch.cuda.get_device_name(),
        source_sha256={p:digest(ROOT/p) for p in paths},checkpoint_sha256=model.identifier,
        timing='Warm inference only; synchronized CUDA; excludes input reading, scoring and export. Single run, descriptive.',
        note='Uncommitted user changes retained. Experimental flange recovery is not enabled. No fitting or training on report inputs.'))
    refs=json.loads((OUT/'references.json').read_text())['images']
    assert digest(OUT/'references.json')==(OUT/'references.sha256').read_text()
    first=cv2.imread(str(OUT/refs[0]['image']))[:,:,::-1].copy()
    infer(first,model,engine,args,chosen,components)
    results=[]
    for ref in refs:
        rgb=cv2.imread(str(OUT/ref['image']))[:,:,::-1].copy()
        for profile,cc in [('baseline',[]),('gear-recovery',components)]:
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); start=perf_counter()
            rows=infer(rgb,model,engine,args,chosen,cc)
            torch.cuda.synchronize(); elapsed=perf_counter()-start
            # Independent reference evidence is applied only after automatic predictions exist.
            truth=dict(category=ref['category'],box=ref['box'])
            mapping,overlaps=match([truth],rows)
            pred=rows[mapping[0]] if 0 in mapping else None
            crop,_=classify_image(model,rgb[ref['box'][1]:ref['box'][3],ref['box'][0]:ref['box'][2]])
            record=dict(id=ref['id'],profile=profile,kind=ref['kind'],true_category=ref['category'],
                physical_group=ref['physical_group'],seconds=elapsed,peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                returned_regions=len(rows),matched=pred is not None,correct=pred is not None and pred['category']==ref['category'],
                matched_category=pred['category'] if pred else None,box_iou=float(overlaps[0,mapping[0]]) if pred else 0.,
                best_box_iou=max((float(v) for v in overlaps[0]),default=0.),
                annotated_crop_category=crop['category'],annotated_crop_correct=crop['category']==ref['category'],
                count_comparisons={key:dict(reference=val,estimate=pred['fused_counts'].get(key) if pred and pred['category']==ref['category'] else None)
                                   for key,val in ref['visible_counts'].items()})
            folder=OUT/'fresh/report-inputs'/profile/ref['id']
            export(folder,rgb,rows,None,args,dict(record,checkpoint_sha256=model.identifier,policy=chosen))
            record['output']=folder.relative_to(OUT).as_posix()
            results.append(record)
            save(OUT/'fresh-report-results.json',results)
            print(profile,ref['id'],record['matched_category'],round(elapsed,3),flush=True)
    # Full retained external, real and synthetic cohorts; no new policy selection.
    result=evaluate('gear-recovery',components,model,engine,args,chosen,OUT/'fresh/cohorts')
    save(OUT/'fresh-cohort-results.json',result)
    # Independent saved silhouette targets enable per-image segmentation precision/recall/F1.
    segment=[]
    for index,(rgb,gt) in enumerate(dataset('synthetic','test')):
        rows=infer(rgb,model,engine,args,chosen,components)
        mapping,_=match(gt,rows)
        for i,g in enumerate(gt):
            target=np.asarray(g['target']['object_mask'],bool)
            pred=rows[mapping[i]]['mask'].astype(bool) if i in mapping else np.zeros_like(target)
            tp=int((target&pred).sum()); fp=int((~target&pred).sum()); fn=int((target&~pred).sum())
            segment.append(dict(index=index,category=g['category'],tp=tp,fp=fp,fn=fn,
                iou=tp/(tp+fp+fn),dice_f1=2*tp/(2*tp+fp+fn),
                precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn)))
    save(OUT/'fresh-segmentation.json',segment)
    assert digest(OUT/'references.json')==(OUT/'references.sha256').read_text()
    print('Measurement run complete',flush=True)
if __name__=='__main__': main()
