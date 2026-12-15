"""Fresh Phase 4F single-image robustness on the existing frozen 35-specimen set."""
import sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import cv2,numpy as np,torch
from types import SimpleNamespace
from time import perf_counter
from ml.vision4e.independent import freeze
from ml.vision4e.pipeline import checkpoint,public
from ml.vision4e.models import Models,bbox
from ml.vision4e.improvements import infer,load_profile,GEAR_PROFILE
from ml.vision4e.metrics import match
OUT=ROOT/'report-values'
def main():
    torch.set_num_threads(2)
    policy=freeze(ROOT/'reports/phase4f/benchmark.json',ROOT/'ml/checkpoints/phase4f/best.pt')
    model=checkpoint('phase4f','cuda');chosen=policy['selected']['phase4f'];model.temperature=chosen['temperature']
    components=load_profile(model.identifier,GEAR_PROFILE);args=SimpleNamespace(**policy);engine=Models('cuda','small',False,518)
    selection=json.loads((ROOT/'synthetic_test_results/selection.json').read_bytes())['specimens']
    conditions=['single','size80','size50','size25','size10','offcenter','background','brightness_contrast','shadow_blur','rotation']
    protocol=dict(checkpoint=model.identifier,components=components,specimens=[s['component_id'] for s in selection],
        conditions=conditions,multi_view=False,calibration=False,policy=policy,
        selection_sha256=hashlib.sha256((ROOT/'synthetic_test_results/selection.json').read_bytes()).hexdigest(),
        note='Existing controlled RGB and masks reused without regeneration; unsupported families map to unknown. Original nominal scale and pattern conditions retained. No training or threshold fitting. Not a direct legacy protocol comparison.')
    (OUT/'robustness-protocol.json').write_text(json.dumps(protocol,indent=2))
    rows=[]
    warmed=False
    for condition in conditions:
        for source in selection:
            cid=source['component_id'];cat=source['category']
            if condition=='single':
                folder=ROOT/'synthetic_test'/cat/cid;image=sorted(folder.glob('*.webp'))[0]
                mask=folder/'masks'/f'{image.name}.object.png'
            else:
                folder=ROOT/'synthetic_test_results/controlled_inputs'/condition/cat/cid;image=folder/'front.png';mask=folder/'masks/front.png.object.png'
            rgb=cv2.imread(str(image))[:,:,::-1].copy()
            if not warmed:infer(rgb,model,engine,args,chosen,components);warmed=True
            torch.cuda.synchronize();start=perf_counter();pred=infer(rgb,model,engine,args,chosen,components);torch.cuda.synchronize();seconds=perf_counter()-start
            # Reference mask is opened only after prediction; labels never enter inference.
            target=cv2.imread(str(mask),0)>0;label=cat if cat in ('spur_gear','flange','bearing') else 'unknown'
            mapping,overlap=match([dict(box=bbox(target),category=label)],pred)
            p=pred[mapping[0]] if 0 in mapping else None
            pm=p['mask'] if p else np.zeros_like(target)
            tp=int((pm&target).sum());fp=int((pm&~target).sum());fn=int((~pm&target).sum())
            rows.append(dict(condition=condition,component_id=cid,original_category=cat,reference_category=label,
                predicted=p['category'] if p else 'miss',correct=p is not None and p['category']==label,
                matched=p is not None,box_iou=float(overlap[0,mapping[0]]) if p else 0.,
                mask_iou=tp/(tp+fp+fn),mask_f1=2*tp/(2*tp+fp+fn),seconds=seconds,
                input=str(image.relative_to(ROOT)),input_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                predictions=[public(p) for p in pred]))
        (OUT/'fresh-robustness-results.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
        print(condition,sum(r['correct'] for r in rows if r['condition']==condition),'/ 35',flush=True)
if __name__=='__main__':main()
