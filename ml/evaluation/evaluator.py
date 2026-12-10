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
from ml.evaluation.parameters import ParameterMetrics,truth_from_tensor,merge_truth,match_holes,unpack
from ml.evaluation.segmentation import Segmentation
from ml.evaluation.reconstruction import Reconstruction,select_components

def evaluate(checkpoint,split,device,max_components,output_dir,solver="analytical",cad_per_category=2,comparison=False,standard_gear_angle=None,strict_reconstruction=False,smoke_per_category=None,full_frame_only=False):
    output_dir=Path(output_dir)
    output_dir.mkdir(exist_ok=True,parents=True)
    def save(name,data):
        (output_dir/(name+".json")).write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8")
    model=Predictor.from_checkpoint(checkpoint,device)
    model.solver_mode=solver
    model.standard_gear_angle=standard_gear_angle
    model.strict_reconstruction=strict_reconstruction
    ds=ComponentDataset(split)
    adapter=TorchComponentDataset(split,resolution=model.resolution,augment=False)
    singles,multi=Classification(),Classification()
    params,mp=ParameterMetrics(),ParameterMetrics()
    modes=defaultdict(ParameterMetrics)
    seg=Segmentation()
    cad=Reconstruction(ds.root)
    index=ds.index[:max_components]
    selected=select_components(index,cad_per_category)
    smoke_ids=select_components(index,smoke_per_category) if smoke_per_category else None
    matched={}
    a4_errors=[]
    a4_methods=defaultdict(list)
    a4_measurements=defaultdict(ParameterMetrics)
    a4_eligible=0
    failures=defaultdict(int)
    examples=[]
    pictures=[]
    timings=[]
    end_to_end=[]
    for ci,entry in enumerate(index):
        if smoke_ids is not None and entry["component_id"] not in smoke_ids: continue
        c=ds.record(ci)["component"]
        samples=ds[ci]
        imgs=[s["inputs"]["rgb"] for s in samples]
        es=[s["inputs"]["calibration"] for s in samples]
        t=time.perf_counter()
        views=model.predict_views(imgs,es,full_frame_only=full_frame_only)
        fused=model.fuse(views)
        inference_seconds=time.perf_counter()-t
        truth=[]
        cat=c["category"]
        for j,(v,s) in enumerate(zip(views,samples)):
            r=model.fuse([v])
            gt=truth_from_tensor(adapter[ci*8+j],c)
            truth.append(gt)
            if es[j]["scenario"]=="a4" and cat!="unknown":
                a4_eligible+=1
                if r["scale_mm"] and r["predicted_category"]==cat:
                    error=abs(r["scale_mm"]-max(c["verified_parameters"]["bounding_dimensions"]))
                    a4_errors.append(error)
                    for method in {s["method"] for s in r["scale_observations"] if s.get("used_for_scale",solver=="neural") and s.get("method")}:
                        a4_methods[method].append(error)
                        a4_measurements[method].add(cat,gt,r)
            singles.add(cat,c["subtype"],r)
            params.add(cat,gt,r,es[j]["scenario"]!="uncalibrated")
            modes[es[j]["scenario"]].add(cat,gt,r,es[j]["scenario"]!="uncalibrated")
            seg.add(s["targets"],v["object_mask"],v["semantic_mask"])
            if j==6 and cat not in [k for k,_ in pictures]:
                masks=[np.repeat(a[...,None],3,2) for a in [s["targets"]["object_mask"]*255,v["object_mask"]*255,v["semantic_mask"]*11]]
                pictures.append((cat,np.hstack([imgs[j],*masks]).astype("uint8")))
        timings.append(inference_seconds/len(views))
        multi.add(cat,c["subtype"],fused)
        mp.add(cat,merge_truth(truth),fused)
        if comparison:
            metrics={}
            if cat==fused["predicted_category"] and cat!="unknown":
                for kind,key in (("ratios","ratio_parameters"),("physical_mm","physical_parameters"),("counts","discrete_parameters")):
                    gt=merge_truth(truth)[kind]
                    values=match_holes(gt,fused[key])
                    metrics[kind]={k:abs(v-value) for k,v in gt.items() if (value:=unpack(values,k)) is not None}
            matched[c["component_id"]]=metrics
            if not fused["recipe"]:
                for why in fused.get("reconstruction_diagnostics") or ["Unknown or insufficient evidence"]:
                    failures[why]+=1
        if len(examples)<7: examples.append(dict(truth=cat,prediction=fused))
        if c["component_id"] in selected:
            cad.attempt(c,fused,"calibrated_multi")
            if "export_seconds" in cad.rows[-1]:
                end_to_end.append(inference_seconds+cad.rows[-1]["export_seconds"])
            # Recompute without reference points or mode flags in the model inputs.
            cad.attempt(c,model.fuse(model.predict_views(imgs)),"uncalibrated_multi")
        if ci%20==0: print(f"Evaluated {ci+1} components",flush=True)
    summ=params.summary(True)
    report=dict(checkpoint_id=model.identifier,split=split,components=len(timings),classification=singles.summary(),
                multi_view=multi.summary(),segmentation=seg.summary(),parameters=summ,multi_view_parameters=mp.summary(comparison))
    if comparison:
        save("matched_parameter_errors",matched)
        report.update(a4_scale=dict(eligible=a4_eligible,scored=len(a4_errors),coverage=len(a4_errors)/a4_eligible if a4_eligible else None,
                                   mae_mm=float(np.mean(a4_errors)) if a4_errors else None,
                                   by_method={m:dict(scored=len(errors),scale_mae_mm=float(np.mean(errors)),
                                                     physical_dimensions=a4_measurements[m].summary().get("physical_mm"))
                                              for m,errors in a4_methods.items()}),
                      abstentions=failures)
    save(split+"_metrics",report)
    save("per_category_metrics",summ["per_category"])
    save("calibration_metrics",{k:v.summary() for k,v in modes.items()})
    save("unknown_detection_metrics",dict(single=singles.rejection(),multi=multi.rejection()))
    save("reconstruction_metrics",cad.summary())
    save("prediction_examples",examples)
    save("inference_performance",dict(device=device,mean_seconds_per_image=float(np.mean(timings)),median_seconds_per_image=float(np.median(timings)),samples=len(timings)*8,
                                      mean_multi_view_through_step_seconds=float(np.mean(end_to_end)) if end_to_end else None,
                                      multi_view_through_step_seconds=end_to_end))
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

