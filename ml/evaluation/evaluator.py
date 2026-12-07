"""Frozen-checkpoint evaluation using inference-only inputs and held-out labels."""
from collections import defaultdict
import json,time
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ml.datasets.loader import ComponentDataset,CLASSES
from ml.datasets.torch_adapter import TorchComponentDataset
from ml.inference.predictor import Predictor
from ml.evaluation.classification import Classification
from ml.evaluation.parameters import ParameterMetrics,truth_from_tensor,merge_truth
from ml.evaluation.segmentation import Segmentation
from ml.evaluation.reconstruction import Reconstruction,select_components

def evaluate(checkpoint,split,device,max_components,output_dir):
    output_dir=Path(output_dir)
    output_dir.mkdir(exist_ok=True,parents=True)
    def save(name,data):
        (output_dir/(name+".json")).write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8")
    model=Predictor.from_checkpoint(checkpoint,device)
    ds=ComponentDataset(split)
    adapter=TorchComponentDataset(split,resolution=model.resolution,augment=False)
    singles,multi=Classification(),Classification()
    params,mp=ParameterMetrics(),ParameterMetrics()
    modes=defaultdict(ParameterMetrics)
    seg=Segmentation()
    cad=Reconstruction(ds.root)
    selected=select_components(ds.index[:max_components])
    examples=[]
    pictures=[]
    timings=[]
    for ci,entry in enumerate(ds.index[:max_components]):
        c=ds.record(ci)["component"]
        samples=ds[ci]
        imgs=[s["inputs"]["rgb"] for s in samples]
        es=[s["inputs"]["calibration"] for s in samples]
        t=time.perf_counter()
        views=model.predict_views(imgs,es)
        timings.append((time.perf_counter()-t)/len(views))
        truth=[]
        cat=c["category"]
        for j,(v,s) in enumerate(zip(views,samples)):
            r=model.fuse([v])
            gt=truth_from_tensor(adapter[ci*8+j],c)
            truth.append(gt)
            singles.add(cat,c["subtype"],r)
            params.add(cat,gt,r,es[j]["scenario"]!="uncalibrated")
            modes[es[j]["scenario"]].add(cat,gt,r,es[j]["scenario"]!="uncalibrated")
            seg.add(s["targets"],v["object_mask"],v["semantic_mask"])
            if j==6 and cat not in [k for k,_ in pictures]:
                masks=[np.repeat(a[...,None],3,2) for a in [s["targets"]["object_mask"]*255,v["object_mask"]*255,v["semantic_mask"]*11]]
                pictures.append((cat,np.hstack([imgs[j],*masks]).astype("uint8")))
        fused=model.fuse(views)
        multi.add(cat,c["subtype"],fused)
        mp.add(cat,merge_truth(truth),fused)
        if len(examples)<7: examples.append(dict(truth=cat,prediction=fused))
        if c["component_id"] in selected:
            cad.attempt(c,fused,"calibrated_multi")
            # Recompute without reference points or mode flags in the model inputs.
            cad.attempt(c,model.fuse(model.predict_views(imgs)),"uncalibrated_multi")
        if ci%20==0: print(f"Evaluated {ci+1} components",flush=True)
    summ=params.summary(True)
    report=dict(checkpoint_id=model.identifier,split=split,components=len(timings),classification=singles.summary(),
                multi_view=multi.summary(),segmentation=seg.summary(),parameters=summ,multi_view_parameters=mp.summary())
    save(split+"_metrics",report)
    save("per_category_metrics",summ["per_category"])
    save("calibration_metrics",{k:v.summary() for k,v in modes.items()})
    save("unknown_detection_metrics",dict(single=singles.rejection(),multi=multi.rejection()))
    save("reconstruction_metrics",cad.summary())
    save("prediction_examples",examples)
    save("inference_performance",dict(device=device,mean_seconds_per_image=float(np.mean(timings)),median_seconds_per_image=float(np.median(timings)),samples=len(timings)*8))
    if pictures: Image.fromarray(np.vstack([p for _,p in pictures])).save(output_dir/"segmentation_examples.jpg")
    fig,ax=plt.subplots(figsize=(8,7))
    ax.imshow(report["classification"]["confusion_matrix"])
    ax.set(xticks=range(7),yticks=range(7),xticklabels=CLASSES,yticklabels=CLASSES,xlabel="Predicted",ylabel="Actual")
    plt.setp(ax.get_xticklabels(),rotation=45,ha="right")
    fig.tight_layout();fig.savefig(output_dir/"confusion_matrix.png");plt.close(fig)
    fig,ax=plt.subplots()
    points={k:v["ratios"]["mae"] for k,v in summ["per_category"].items() if v.get("ratios",{}).get("mae") is not None}
    if points:
        ax.barh(list(points),list(points.values()))
        ax.set_xlabel("Mean absolute normalized dimension error, returned estimates")
        fig.tight_layout();fig.savefig(output_dir/"parameter_error_plots.png")
    plt.close(fig)
    return report

