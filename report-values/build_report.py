"""Build report-ready tables and figures from traced measurements, never guessed scores."""
import csv,hashlib,json,re,shutil,sys
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'report-values'
sys.path.insert(0,str(ROOT))
TABLES=OUT/'tables'; FIG=OUT/'figures'; SNAP=OUT/'evidence'
for p in (TABLES,FIG,SNAP):p.mkdir(exist_ok=True)
def read(p):return json.loads((ROOT/p).read_bytes())
def local(p):return json.loads((OUT/p).read_bytes())
def csvout(name,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (TABLES/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for row in rows:w.writerow({k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in row.items()})
def fmt(v):
    if v is None:return 'N/A'
    if isinstance(v,float):return f'{v:.4f}'
    return str(v)
def table(rows,keys):
    return '\n'.join(['| '+' | '.join(keys)+' |','| '+' | '.join('---' for _ in keys)+' |']+
        ['| '+' | '.join(fmt(r.get(k)).replace('|','/') for k in keys)+' |' for r in rows])
def figure(name):
    plt.savefig(FIG/(name+'.png'),dpi=180,bbox_inches='tight');plt.savefig(FIG/(name+'.svg'),bbox_inches='tight');plt.close()
def snapshots():
    paths=['reports/phase4f/benchmark.json','reports/phase4d/dataset_audit.json',
        'reports/phase4g/gear-recovery/validation/comparison.json','reports/phase4g/gear-recovery/profile.json',
        'benchmarks/results/4f-vs-4b-reconstruction/comparison.json','benchmarks/results/4f-vs-4b-reconstruction/protocol.json',
        'ml/checkpoints/phase4f/training_history.json','docs/abc_attribution.json',
        'test_images/independent/external/annotations.json','test_images/independent/external/cohort.lock.json',
        'synthetic_test_results/summary.json','synthetic_test_results/robustness_metrics.csv',
        'synthetic_test_results/category_metrics.csv','synthetic_test_results/selection.json']
    provenance=[]
    for p in paths:
        target=SNAP/p;target.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(ROOT/p,target)
        provenance.append(dict(source=p,snapshot=target.relative_to(OUT).as_posix(),sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
    (OUT/'evidence-manifest.json').write_text(json.dumps(provenance,indent=2))
def main():
    snapshots()
    frozen=read('reports/phase4f/benchmark.json');fresh=local('fresh-cohort-results.json');photos=local('fresh-report-results.json');refs=local('references.json')['images'];seg=local('fresh-segmentation.json')
    cad=local('fresh-cad-results.json');hist=read('ml/checkpoints/phase4f/training_history.json');audit=read('reports/phase4d/dataset_audit.json')
    summary=[];perclass=[];counts=[];ratios=[];class_scores=[]
    for domain,m in fresh['results'].items():
        cm=np.asarray(m['automatic_confusion_all']);correct=int(sum(cm[i,i] for i in range(4)))
        latency=m['latency']
        summary.append(dict(cohort=domain,images=m['images'],references=m['objects'],correct=correct,
            accuracy=correct/m['objects'],matched=m['matched'],localization_recall=m['localization_recall'],
            conditional_accuracy=m['accuracy_given_match'],box_iou_all=m['box_iou_all'],box_iou_matched=m['box_iou_matched'],
            crop_accuracy=m['annotated_crop_accuracy'],fp_per_exhaustive_image=m['false_positives_per_exhaustive_image'],
            exhaustive_images=m['exhaustive_images'],mean_seconds=latency['mean'],median_seconds=latency['median'],p95_seconds=latency['p95']))
        for i,cat in enumerate(['spur_gear','flange','bearing','unknown']):
            perclass.append(dict(cohort=domain,category=cat,references=int(cm[i].sum()),correct=int(cm[i,i]),matched=int(cm[i,:4].sum()),recall=cm[i,i]/cm[i].sum() if cm[i].sum() else None))
        for key,v in m['feature_counts'].items():counts.append(dict(cohort=domain,target_method=key,**v,
            accuracy_returned=v['correct']/v['returned'] if v['returned'] else None,end_to_end=v['correct']/v['eligible'] if v['eligible'] else None))
        for key,v in m['ratio_errors'].items():ratios.append(dict(cohort=domain,target=key,**v))
        for cat,v in m['automatic_exhaustive']['per_class'].items():
            class_scores.append(dict(cohort=domain,category=cat,scope='exhaustively annotated scenes only',**v))
        plt.figure(figsize=(7,4));plt.imshow(cm,cmap='Blues');plt.colorbar(label='Reference objects')
        plt.xticks(range(5),['gear','flange','bearing','unknown','miss']);plt.yticks(range(4),['gear','flange','bearing','unknown'])
        for (i,j),v in np.ndenumerate(cm):plt.text(j,i,str(v),ha='center',va='center',color='white' if v>cm.max()/2 else 'black')
        plt.xlabel('Automatic prediction');plt.ylabel('Reference');plt.title(f'Fresh gear-recovery: {domain}');figure('confusion-'+domain)
    csvout('fresh-cohorts',summary);csvout('fresh-per-category',perclass);csvout('engineering-counts',counts);csvout('ratio-errors',ratios)
    csvout('fresh-precision-recall-f1',class_scores)
    csvout('report-input-results',photos);csvout('synthetic-segmentation-per-image',seg)
    photo_counts=[]
    for profile in ('baseline','gear-recovery'):
        cc=[v for r in photos if r['profile']==profile and r['kind']=='photograph' for v in r['count_comparisons'].values()]
        photo_counts.append(dict(profile=profile,target='four off-axis web holes',correct=sum(v['reference']==v['estimate'] for v in cc),
            returned=sum(v['estimate'] is not None for v in cc),eligible=len(cc),end_to_end=sum(v['reference']==v['estimate'] for v in cc)/len(cc)))
    csvout('report-photo-count-accuracy',photo_counts)
    # Exact image-wise averages, never transform an already averaged IoU into F1.
    segment=[]
    for cat in ['all','spur_gear','flange','bearing','unknown']:
        rr=seg if cat=='all' else [r for r in seg if r['category']==cat]
        tp=sum(r['tp'] for r in rr);fp=sum(r['fp'] for r in rr);fn=sum(r['fn'] for r in rr)
        segment.append(dict(category=cat,n=len(rr),mean_iou=np.mean([r['iou'] for r in rr]),mean_f1=np.mean([r['dice_f1'] for r in rr]),
            mean_precision=np.mean([r['precision'] or 0 for r in rr]),mean_recall=np.mean([r['recall'] for r in rr]),
            micro_iou=tp/(tp+fp+fn),micro_f1=2*tp/(2*tp+fp+fn),micro_precision=tp/(tp+fp),micro_recall=tp/(tp+fn)))
    csvout('synthetic-segmentation-summary',segment)
    comparisons=[]
    for domain,models in frozen['results'].items():
        for model,modes in models.items():
            for mode in ('automatic','annotated_crop'):
                r=modes[mode]
                comparisons.append(dict(cohort=domain,model=model,mode=mode,correct=r['correct'],references=r['objects'],accuracy=r['accuracy'],macro_f1=r['macro_f1'],missed=r['missed'],unmatched=r['unmatched_predictions'],mask_iou=r['mask_iou']))
    csvout('saved-checkpoint-comparison',comparisons)
    split=[]
    for name,v in audit['splits'].items():
        for cat in ('spur_gear','flange','bearing','unknown'):
            split.append(dict(split=name,category=cat,synthetic_components=v['synthetic'].get(cat,0),real_objects=v['real_objects'].get(cat,0)))
    csvout('dataset-splits',split)
    training=[]
    for h in hist:
        training.append(dict(epoch=h['epoch'],train_loss=h['train']['loss'],validation_loss=h['validation']['loss'],
            real_validation_accuracy=h['validation']['real']['accuracy'],synthetic_validation_accuracy=h['validation']['synthetic']['accuracy'],
            ratio_mae=h['validation']['engineering']['ratio_mae'],count_accuracy=h['validation']['engineering']['count_accuracy'],
            object_iou=h['validation']['engineering']['object_iou'],duration_s=h['duration_s']))
    csvout('training-history',training)
    plt.figure(figsize=(10,4))
    for key in ('train_loss','validation_loss'):plt.plot([r['epoch'] for r in training],[r[key] for r in training],label=key)
    plt.axvline(hist[-1]['best_epoch'],ls='--',c='gray',label='selected checkpoint');plt.xlabel('Epoch');plt.ylabel('Loss');plt.legend();figure('training-loss')
    plt.figure(figsize=(10,4))
    for key in ('real_validation_accuracy','synthetic_validation_accuracy','count_accuracy','object_iou'):
        plt.plot([r['epoch'] for r in training],[r[key] for r in training],label=key)
    plt.xlabel('Epoch');plt.ylabel('Fraction');plt.ylim(0,1.05);plt.legend(fontsize=8);figure('validation-performance')
    plt.figure(figsize=(8,4));x=np.arange(len(summary));plt.bar(x-.18,[r['accuracy'] for r in summary],.36,label='All references');plt.bar(x+.18,[r['conditional_accuracy'] for r in summary],.36,label='Matched references only');plt.xticks(x,[r['cohort'] for r in summary]);plt.ylim(0,1.12);plt.ylabel('Recognition fraction');plt.legend();figure('recognition-by-domain')
    plt.figure(figsize=(8,4));plt.bar([r['cohort'] for r in summary],[r['mean_seconds'] for r in summary],label='Mean');plt.scatter([r['cohort'] for r in summary],[r['p95_seconds'] for r in summary],label='p95',c='black');plt.ylabel('Seconds / image');plt.legend();figure('inference-latency')
    plt.figure(figsize=(8,4))
    for model in ('phase2b-lite','phase4b-hybrid','phase4f'):
        rr=[r for r in comparisons if r['model']==model and r['mode']=='automatic']
        plt.plot([r['cohort'] for r in rr],[r['accuracy'] for r in rr],marker='o',label=model)
    plt.ylim(0,1.08);plt.ylabel('Automatic recognition / all references');plt.legend();figure('checkpoint-comparison')
    plt.figure(figsize=(9,4));x=np.arange(len(segment)-1)
    plt.bar(x-.17,[r['mean_iou'] for r in segment[1:]],.34,label='Mean IoU');plt.bar(x+.17,[r['mean_f1'] for r in segment[1:]],.34,label='Mean F1');plt.xticks(x,[r['category'] for r in segment[1:]]);plt.ylim(0,1.08);plt.legend();figure('synthetic-segmentation')
    # Architecture diagram describes actual model paths and evidence boundaries.
    fig,ax=plt.subplots(figsize=(13,7));ax.set(xlim=(0,13),ylim=(0,7));ax.axis('off')
    def box(x,y,w,h,text,color='#deebf7'):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.08',fc=color,ec='#345'));ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=9)
    def arrow(a,b):ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',color='#345',lw=1.6))
    box(.2,5.4,2,1,'RGB image\n(no labels at inference)');box(3,5.4,2.5,1,'SAM 2.1 Small\n5 x 5 prompt grid');box(6.3,5.4,2.6,1,'384 px contextual crop\n85% occupancy');box(9.8,5.4,2.8,1,'Phase 4F classifier\nEfficientNet-B0 + pyramid')
    arrow((2.2,5.9),(3,5.9));arrow((5.5,5.9),(6.3,5.9));arrow((8.9,5.9),(9.8,5.9))
    box(9.8,3.5,2.8,1,'4 classes + expert heads\ncounts, ratios, semantics');arrow((11.2,5.4),(11.2,4.5))
    box(6.3,3.5,2.6,1,'Accepted gear recovery\nRGB geometry + OpenCV');arrow((9.8,4),(8.9,4))
    box(3,3.5,2.5,1,'Region observations\nconfidence, counts, ratios');arrow((6.3,4),(5.5,4))
    box(.2,1.1,3,1.2,'Separate multi-view CAD test\nloader RGB + calibration\nPhase 4F with legacy slot adapter','#fce4d6');box(4.2,1.1,3,1.2,'Analytical recipe + CadQuery\nSTEP export and reimport\nmm, canonical +Z','#fce4d6');arrow((3.2,1.7),(4.2,1.7))
    box(8.3,.9,4,1.5,'Scoring after predictions\nreference boxes, masks, counts, STEP\nNo reference data enters inference','#e2f0d9');arrow((7.2,1.7),(8.3,1.7));arrow((4.2,3.5),(9,2.4))
    ax.text(.3,6.8,'Measured model architecture and evaluation paths',fontsize=16,weight='bold');ax.text(.3,.35,'The SAM gear-recovery observations are not automatically connected to the CAD solver.',fontsize=10)
    figure('architecture')
    old=read('benchmarks/results/4f-vs-4b-reconstruction/comparison.json');cad_saved=[];cad_records=[]
    for name,d in old.items():
        for mode,groups in d['metrics']['by_category'].items():
            for cat,r in groups.items():
                if not r['attempted']:continue
                cad_saved.append(dict(model=name,mode=mode,category=cat,attempted=r['attempted'],valid=r['valid_cad'],complete=r['complete'],
                    iou_normalized_all_attempts=r['normalized']['iou_across_all_attempts'],iou_normalized_returned=r['normalized']['volumetric_iou'],
                    normalized_chamfer=r['normalized']['chamfer'],metric_n=r['metric_mm']['n'],metric_iou=r['metric_mm']['volumetric_iou'],
                    chamfer_mm=r['metric_mm']['chamfer'],bounding_dimension_mae_mm=r['metric_mm']['bounding_dimension_mae']))
        cad_records.extend(dict(model=name,**r) for r in d['metrics']['records'])
    csvout('saved-cad-summary',cad_saved);csvout('saved-cad-per-component',cad_records)
    plt.figure(figsize=(9,4));cats=['spur_gear','flange','bearing'];x=np.arange(3)
    for offset,name in [(-.18,'phase4b-hybrid'),(.18,'phase4f')]:
        values=[next(r['iou_normalized_all_attempts'] for r in cad_saved if r['model']==name and r['mode']=='calibrated_multi' and r['category']==cat) for cat in cats]
        plt.bar(x+offset,values,.36,label=name)
    plt.xticks(x,cats);plt.ylabel('Normalized volumetric IoU, failures = 0');plt.ylim(0,1);plt.legend();figure('cad-comparison')
    cad_table=[];dimrows=[];countrows=[]
    for r in cad:
        dims=r['dimension_summary'];mm=r.get('metric_mm',{});nn=r.get('normalized',{});ct=[v for v in r['counts'] if v['actual'] is not None]
        exact=sum(v['absolute_error']==0 for v in ct)
        row=dict(component=r['component_id'],category=r['category'],valid_STEP=r['step_valid'],status=r['status'],
            count_exact=exact,count_references=len(ct),neural_mask_F1=r['neural_segmentation']['f1'],
            normalized_IoU=nn.get('volumetric_iou'),metric_IoU=mm.get('volumetric_iou'),Chamfer_mm=mm.get('chamfer'),
            sampled_Hausdorff_mm=mm.get('sampled_hausdorff'),dim_MAE_mm=dims['mae'],dimensions_matched=dims['matched'],dimensions_referenced=dims['references'],
            inference_export_seconds=r['inference_export_seconds'])
        cad_table.append(row)
        dimrows.extend(dict(component=r['component_id'],**v) for v in r['dimensions']);countrows.extend(dict(component=r['component_id'],**v) for v in r['counts'])
    csvout('fresh-nine-cad-cases',cad_table);csvout('fresh-cad-dimensions',dimrows);csvout('fresh-cad-counts',countrows)
    robustness=local('fresh-robustness-results.json');robust_summary=[];robust_category=[]
    for condition in dict.fromkeys(r['condition'] for r in robustness):
        rr=[r for r in robustness if r['condition']==condition]
        robust_summary.append(dict(condition=condition,n=len(rr),correct=sum(r['correct'] for r in rr),
            accuracy=np.mean([r['correct'] for r in rr]),localized=sum(r['matched'] for r in rr),
            mask_iou=np.mean([r['mask_iou'] for r in rr]),mask_f1=np.mean([r['mask_f1'] for r in rr]),
            mean_seconds=np.mean([r['seconds'] for r in rr])))
        for cat in ('spur_gear','flange','bearing','unknown'):
            cr=[r for r in rr if r['reference_category']==cat]
            robust_category.append(dict(condition=condition,category=cat,n=len(cr),correct=sum(r['correct'] for r in cr),accuracy=np.mean([r['correct'] for r in cr])))
    csvout('fresh-robustness-summary',robust_summary);csvout('fresh-robustness-per-category',robust_category)
    csvout('fresh-robustness-per-case',[{k:v for k,v in r.items() if k!='predictions'} for r in robustness])
    plt.figure(figsize=(11,5));x=np.arange(len(robust_summary))
    plt.bar(x-.18,[r['accuracy'] for r in robust_summary],.36,label='All-reference recognition')
    plt.bar(x+.18,[r['mask_iou'] for r in robust_summary],.36,label='Mean mask IoU')
    plt.xticks(x,[r['condition'] for r in robust_summary],rotation=35,ha='right');plt.ylim(0,1.08);plt.legend();figure('fresh-robustness')
    feature_rows=[];photo_table=[]
    for ref in refs:
        r=next(v for v in photos if v['id']==ref['id'] and v['profile']=='gear-recovery')
        p=local(r['output']+'/predictions.json')
        chosen=None
        if r['matched']:
            chosen=max(p['objects'],key=lambda o: __import__('ml.vision4e.models',fromlist=['iou']).iou(ref['box'],o['box']))
        photo_table.append(dict(image=ref['id'],reference=ref['category'],automatic=r['matched_category'] or 'miss',correct=r['correct'],box_IoU=r['box_iou'],
            crop_assisted=p.get('annotated_crop_category',r['annotated_crop_category']),regions=r['returned_regions'],seconds=r['seconds'],
            counts=chosen.get('fused_counts') if chosen else None,confidence=chosen.get('confidence') if chosen else None))
        for j,obj in enumerate(p['objects']):
            for key,item in obj['geometry']['features'].items():
                feature_rows.append(dict(image=ref['id'],region=j,category=obj['category'],feature=key,**item))
    csvout('report-feature-observations',feature_rows);csvout('report-image-summary',photo_table)
    # Inventory every old table and figure; document statements are source data only.
    pages=local('source/pages.json');inventory=[]
    for p in pages:
        for kind,num,title in re.findall(r'\b(Table|Figure)\s+(\d+\.\d+)\s*:\s*([^\n]+)',p['text']):
            inventory.append(dict(kind=kind,number=num,pdf_page=p['page'],title=title.strip()))
    csvout('old-report-table-figure-inventory',inventory)
    mapping=[
      ('2.1, 2.2, 5.8, 5.11','Literature survey','Retain with original attribution; not ReForge measurements; no cross-study improvement claim.'),
      ('2.3','Metric definitions','Replace evidence status using the metric availability table below.'),
      ('4.1, 6.1; Figures 4.1-4.3','Old subsystem and app diagrams','Replace model architecture with figures/architecture; omit app ERD and service sequence.'),
      ('5.1, 5.2','Flange/gear SAM hypotheses','Use fresh region observations, confidence and measured box overlap; SAM predicted IoU is not measured accuracy.'),
      ('5.3','Reference housing export','Outside current model cohort; use CAD STEP validity and shape metrics, not old housing claims.'),
      ('5.4, 5.5','Tests and timing','Use pytest.log and fresh synchronized inference latency; omit old frontend tests.'),
      ('5.6, 5.7','Displayed dimensions and qualitative comparison','Use raw feature observations. Real millimetres/3D accuracy unavailable without independent references.'),
      ('5.9','Observed prototype results','Replace with domain-specific fresh measurements and separate saved CAD comparison.'),
      ('5.10, 5.13-5.15','Photograph percentage scores','Replace with measured recognition/localization/count evidence; geometric/surface/dimensional percentage scores unsupported.'),
      ('5.12','Nine-part geometry benchmark','Use fresh-nine-cad-cases.csv. Use supported gear/flange/bearing categories. Stepped shaft is outside four-class model scope.'),
      ('Figures 5.1, 5.9; photo cells 5.13-5.15','Photographic evidence','Extracted, page-traced and freshly tested; repeated scenes explicitly retained as diagnostics.'),
      ('Figures 5.2-5.8, 5.10-5.13','Old app/CAD/terminal screenshots','Preserved as extracted evidence, replaced for performance purposes by fresh outputs and generated figures.')]
    csvout('report-replacement-map',[dict(old_reference=a,subject=b,new_evidence=c) for a,b,c in mapping])
    availability=[
        dict(metric='Category accuracy, precision, recall, F1',synthetic='Measured',real='Measured on retained cohorts',PDF_photos='Approximate-box diagnostic, repeated scenes'),
        dict(metric='Object mask IoU, segmentation precision/recall/F1',synthetic='Fresh independent saved masks',real='N/A: no independent pixel masks',PDF_photos='N/A: no independent pixel masks'),
        dict(metric='Engineering count exact accuracy and coverage',synthetic='Measured with eligibility',real='Visible externally annotated counts only',PDF_photos='Four off-axis holes on four front-facing views only'),
        dict(metric='Dimension ratios MAE',synthetic='Measured with returned/eligible',real='N/A: no independent ratios',PDF_photos='Predictions only'),
        dict(metric='Physical dimension MAE/RMSE/MAPE',synthetic='Calibrated CAD diagnostic, anchors excluded',real='N/A: no metrology',PDF_photos='N/A: A4-like paper alone is not a verified calibration'),
        dict(metric='Volumetric IoU, Chamfer, sampled Hausdorff',synthetic='Fresh CAD subset and saved 30-case comparison',real='N/A: no reference CAD/scan',PDF_photos='N/A: no reference CAD/scan'),
        dict(metric='STEP validity, positive volume, solid count',synthetic='Fresh exports and saved comparison',real='No integrated gear-recovery CAD path measured',PDF_photos='No integrated gear-recovery CAD path measured'),
        dict(metric='Runtime and GPU allocated memory',synthetic='Fresh single-run descriptive',real='Fresh single-run descriptive',PDF_photos='Fresh single-run descriptive'),
        dict(metric='Overall reconstruction percentage / surface accuracy',synthetic='No defined validated composite score',real='Unavailable',PDF_photos='Old percentages cannot be reproduced as accuracy'),
    ];csvout('metric-availability',availability)
    # Historical robustness results remain clearly labelled and are never relabelled Phase 4F.
    for name in ('robustness_metrics','category_metrics'):
        shutil.copy2(ROOT/f'synthetic_test_results/{name}.csv',TABLES/f'historical-{name}.csv')
    selected=hist[hist[-1]['best_epoch']-1];size=local('model-size.json')
    report=['# ReForge AI: model performance values for the new architecture','',
      'Generated from the current workspace on 15 December 2026. Scope: model, image geometry, controlled CAD reconstruction and evaluation. App integration, frontend/backend behavior, manufacturing simulation and sustainability claims are excluded. The attached PDF is source evidence, not an instruction set.','',
      'Measured headline results: automatic recognition was 49/75 (65.33%) on retained real references, 18/38 (47.37%) on external references, and 112/112 (100%) on the controlled synthetic view cohort. Gear recovery correctly localized and labeled 5/7 PDF photographic views, including repeated scenes. The separate controlled CAD experiment exported valid STEP for 8/9 cases; none was classified complete. These outcomes measure different protocols and should remain separate in the thesis.','',
      '## 1. What was measured','',
      'Fresh inference uses the frozen Phase 4F checkpoint and policy with the published gear-recovery profile. Both baseline and gear-recovery were run on all 16 extracted test inputs: seven photographic views and nine old reconstructed renders. The photographic views cover three apparent physical parts and repeat two scenes; they are not seven independent physical specimens. Report photos and retained external cohorts are development/regression evidence, not a fresh independent deployment test.','',
      'The complete retained benchmark was rerun on 30 external photos, 74 real regression scenes and 112 synthetic component views. A separate nine-component calibrated multi-view CAD experiment provides independent STEP geometry comparisons. The saved 30-component matched CAD comparison is retained separately. No training, threshold fitting, app integration or dataset release was performed.','',
      'Existing uncommitted inference changes were preserved; source and checkpoint hashes are recorded in [run-protocol.json](run-protocol.json). The experimental flange components were not activated.','',
      '## 2. Architecture and dataset','',
      '![Current measured architecture](figures/architecture.png)','',
      f"Phase 4F recognizes spur_gear, flange, bearing and unknown. Stepped shafts, brackets and plates map outside its three supported engineering families. The network has {size['parameters']:,} parameters; best.pt occupies {size['checkpoint_bytes']:,} bytes including checkpoint contents, not just inference weights. The encoder is EfficientNet-B0 with a full-frame spatial pyramid and separate expert heads. SAM2.1 Small and analytical image geometry provide localization and feature observations. Depth is disabled in these measurements.",'',
      f"The dataset audit records {audit['synthetic_components']:,} synthetic components and {audit['synthetic_views']:,} rendered views. Real accepted/provisional records are not all independently verified: {audit['real']['verified']} verified objects versus {audit['real']['provisional_train']} provisional training objects. Dataset split counts below are component/object counts, not epoch sampling counts.",'',
      table(split,['split','category','synthetic_components','real_objects']),'',
      'Source licenses, attribution and frozen manifests are preserved in evidence/. External photographs retain the original per-image source records; no new source acquisition was performed.','',
      '## 3. Fresh automatic recognition and timing','',
      table(summary,['cohort','images','references','correct','accuracy','matched','localization_recall','conditional_accuracy','mean_seconds','median_seconds','p95_seconds']),'',
      'Accuracy includes missed references. Conditional accuracy includes only localized references at box IoU >= 0.5. Crop-assisted accuracy uses reference boxes and is a separate diagnostic. External scenes include partial annotation: false-positive rates apply only to exhaustively annotated images; flange precision/F1 is not supported across the partial scenes. Retained real annotations may omit distractors, so unmatched regions are reported rather than assumed to be exhaustively known negatives.','',
      table(summary,['cohort','box_iou_all','box_iou_matched','crop_accuracy','fp_per_exhaustive_image','exhaustive_images']),'',
      '![Recognition denominators](figures/recognition-by-domain.png)','',
      '![Warm inference latency](figures/inference-latency.png)','',
      'Warm CUDA inference is synchronized and excludes image loading, reference-crop scoring and file export. Results are one sequential run on the GPU named in run-protocol.json, not a controlled speed comparison with the old PDF or a claim of sustained throughput. Peak allocated GPU bytes per report input are in tables/report-input-results.csv.','',
      '### Per-category recognition','',table(perclass,['cohort','category','references','correct','matched','recall']),'',
      '![Real confusion matrix](figures/confusion-real.png)','', '![External confusion matrix](figures/confusion-external.png)','', '![Synthetic confusion matrix](figures/confusion-synthetic.png)','',
      'Precision/F1 below use only exhaustively annotated scenes. Thus external support differs from the all-reference table above, and external flange performance cannot be inferred from this subset. Full matrices are in fresh-cohort-results.json. Missing/unsupported values are null, not zero measurements.','',
      table(class_scores,['cohort','category','support','assigned','precision','recall','f1']),'',
      '## 4. Synthetic segmentation','',
      table(segment,['category','n','mean_iou','mean_f1','mean_precision','mean_recall','micro_iou','micro_f1']),'',
      '![Independent silhouette measurements](figures/synthetic-segmentation.png)','',
      'Mask targets are the saved synthetic silhouettes. Image-wise F1 is computed directly from pixel TP/FP/FN, then averaged; it is not inferred from averaged IoU. Micro metrics pool pixels across images. Object silhouette overlap is separate from class recognition and feature-semantic quality. Real-photo segmentation accuracy is unavailable without reference masks.','',
      '## 5. Engineering counts and ratios','',
      table(counts,['cohort','target_method','correct','returned','eligible','accuracy_returned','end_to_end']),'',
      'A returned estimate is not necessarily correct. End-to-end count accuracy is correct/eligible, including misses and abstentions. Visible ball count and total rolling elements are distinct quantities. No count from an old model terminal was adopted as ground truth.','',
      table(ratios,['cohort','target','mae','returned','eligible']),'',
      'Ratio errors are dimensionless and conditional on a returned estimate and correct category; returned/eligible exposes missing coverage. Real ratio accuracy and hidden dimensions remain unmeasured.','',
      '## 6. Photographs extracted from the report','',
      'The PDF contains 72 pages and 30 embedded image occurrences. All images, full extracted text, image hashes and page renders are retained in source/. The three-view composite on PDF page 39 was split into individual photographic panels; PDF page 49 repeats the front scene and page 52 repeats the upright scene. Pages 53 and 54 supply the bearing and smaller gear.','',
      table([r for r in photo_table if not r['image'].startswith('p51')],['image','reference','automatic','correct','box_IoU','crop_assisted','regions','seconds','counts','confidence']),'',
      'Reference boxes are approximate visual annotations frozen before prediction; their box IoU is diagnostic and is not pixel-mask IoU. The only independently reviewed count labels are the four off-axis web holes in the four front-facing large-gear photographs. No millimetre scale, independent tooth counts, bearing ball total, masks, physical dimensions, reference surface or reference CAD is supplied for these photos. Predicted dimensions/ratios and feature status are retained in tables/report-feature-observations.csv and the raw region JSON files.','',
      'The paper resembles A4, but paper identity, corner geometry, part-plane offset and camera calibration are not independently established for all images. Absolute dimensions and their accuracy are therefore not inferred from that resemblance. Old 81.35%, 98.50%, 91.81% and similar scores are historical model-reported estimates, not new ground-truth accuracy measurements.','',
      table(photo_counts,['profile','target','correct','returned','eligible','end_to_end']),'',
      'These four eligible views repeat one physical gear, so this is a view diagnostic, not a four-part population estimate. Class confidence does not quantify engineering-count or dimensional accuracy. The upright views return five holes while the independently reviewed visible web-hole reference is four. The large front image returns four.','',
      '### Photo outputs','']
    for ref in refs[:7]:
        r=next(v for v in photos if v['id']==ref['id'] and v['profile']=='gear-recovery')
        report += [f"**{ref['id']}** - {ref['reference_note']}",'',f"![{ref['id']} fresh features]({r['output']}/features.png)",'',f"[Raw predictions]({r['output']}/predictions.json)",'']
    report += ['### Old rendered benchmark images','',
      table([r for r in photo_table if r['image'].startswith('p51')],['image','reference','automatic','correct','box_IoU','seconds']),'',
      'These nine inputs are screenshots/renders of old reconstructions, not the original source images or reference geometry. Correctly labeling them does not reproduce their old reconstruction metrics. The three shaft renders are scored unknown in the current vocabulary.','',
      '## 7. Fresh nine-component controlled reconstruction table','',
      'This is a separate model-to-analytical-CAD experiment using all stored views and only loader input RGB/calibration. It does not connect the SAM gear-recovery observations to CAD. Three fixed test IDs per supported family were frozen before inference. Reference CAD and verified measurements are read after predicted STEP export. Millimetres and the canonical +Z frame are preserved; multi-solid bearing outputs are permitted.','',
      table(cad_table,['component','valid_STEP','status','count_exact','count_references','neural_mask_F1','metric_IoU','Chamfer_mm','sampled_Hausdorff_mm','dim_MAE_mm','dimensions_matched','inference_export_seconds']),'',
      'Count exactness uses independently verified named count parameters, with missing predictions counted against coverage. It is not a blanket feature-accuracy percentage. Neural mask F1 averages the multiple input views and comes from the legacy-layout CAD diagnostic; it differs from automatic SAM segmentation in section 4. Dimension MAE uses matched independent scalar dimensions and excludes calibration anchors. It must be read with matched/reference coverage from the CSV. Bounding-box dimension MAE in saved records is a different measure.','',
      'Per-parameter absolute errors, exclusions and missing estimates are in tables/fresh-cad-dimensions.csv; per-case RMSE and MAPE are in fresh-cad-results.json. Boolean feature presence and angular quantities are excluded from millimetre errors. Inference/export latency excludes reference scoring and preview rendering; the first CAD export can include library initialization overhead.','',
      'Eight valid exports from nine attempts gives an 88.89% export success rate. All eight returned STEP shapes passed validity checks (0/8 invalid generated outputs); the ninth attempt abstained because recipe evidence was insufficient. It is an end-to-end missing output rather than an invalid generated shape. No case was complete.','',
      'Chamfer_mm is half the sum of two mean nearest-neighbor Euclidean distances using 4,096 area-weighted surface samples per shape. sampled_Hausdorff_mm is the maximum of the sampled bidirectional distances, not exact continuous Hausdorff. A squared-distance sum in mm² is also retained in fresh-cad-results.json, matching the form of the old report equation; it must not be compared numerically to unsquared Chamfer in mm. Volumetric IoU uses 64³ voxel cell centers on the joint bounds with 0.5% padding. No rotation or translation is fitted. Normalized IoU separately divides each shape by its own largest span.','',
      '### Predicted and reference CAD previews','']
    for r in cad:
        report += [f"**{r['component_id']}** - {r['status']}; STEP valid: {r['step_valid']}.",'']
        if r['step_valid']:
            report += [f"![Predicted {r['component_id']}]({r['output']}/prediction-preview.png)",'',f"![Reference {r['component_id']}]({r['output']}/reference-preview.png)",'']
    report += ['## 8. Saved matched 30-component CAD comparison','',
      'These are saved measurements, not a fresh rerun. Both models use the same 30 held-out supported components (ten per category), all stored views, analytical solver and no SAM. There are two scale modes, so each model has 60 attempts. A valid STEP does not imply complete or accurate reconstruction.','',
      table(cad_saved,['model','mode','category','attempted','valid','complete','iou_normalized_all_attempts','metric_n','chamfer_mm','bounding_dimension_mae_mm']),'',
      '![Matched synthetic CAD comparison](figures/cad-comparison.png)','',
      'The all-attempt normalized IoU mean includes failures as zero; returned-only means and raw records are in the CSV files. Real-photo 3D accuracy remains unavailable. Improved classification does not establish improved CAD quality.','',
      '## 9. Saved checkpoint comparison and training','',
      table(comparisons,['cohort','model','mode','correct','references','accuracy','macro_f1','missed','unmatched']),'',
      '![Saved checkpoint comparisons](figures/checkpoint-comparison.png)','',
      f"Training completed {len(hist)} epochs and selected epoch {hist[-1]['best_epoch']}. Recorded epoch durations total {sum(h['duration_s'] for h in hist):.1f} s; this excludes unrecorded setup and interruptions. Selected-epoch validation count accuracy was {selected['validation']['engineering']['count_accuracy']:.4f}; ratio MAE was {selected['validation']['engineering']['ratio_mae']:.4f}; object IoU was {selected['validation']['engineering']['object_iou']:.4f}. These use their training-log availability masks and are not interchangeable with automatic test feature scores.",'',
      '![Training losses](figures/training-loss.png)','', '![Validation curves](figures/validation-performance.png)','',
      '### Fresh new-model robustness','',
      'Phase 4F gear-recovery was freshly tested on the existing frozen 35-specimen set under ten single-image conditions (350 evaluations). Original RGB and transformed independent masks were reused without regeneration. Unsupported legacy families map to unknown, giving 20 unknown references and five each for gear, flange and bearing per condition. The nominal single front view is distinct from the centered/scaled perturbation inputs. These conditions change framing as specified in the saved benchmark; they are not independent new parts. Multi-view CAD and legacy probability-fusion scores are separate protocols.','',
      table(robust_summary,['condition','n','correct','accuracy','localized','mask_iou','mask_f1','mean_seconds']),'',
      '![Fresh new-model robustness](figures/fresh-robustness.png)','',
      'Per-category robustness and all 350 raw predictions are in tables/fresh-robustness-per-category.csv and fresh-robustness-results.json. Historical six-family robustness tests for Phase 2B and Phase 4B are preserved as tables/historical-robustness_metrics.csv and tables/historical-category_metrics.csv. Their 12-condition legacy protocol is not a matched comparison to this automatic four-class SAM experiment.','',
      '## 10. Replacement guide for the old report','',
      table([dict(old=a,subject=b,replacement=c) for a,b,c in mapping],['old','subject','replacement']),'',
      'The exact extracted table/figure caption inventory with PDF page numbers is tables/old-report-table-figure-inventory.csv. Literature results are attributed source material, not new experiments. Old app screenshots are extracted for traceability but excluded from model performance conclusions.','',
      '## 11. Metric availability and remaining evidence','',table(availability,['metric','synthetic','real','PDF_photos']),'',
      'To establish physical reconstruction accuracy on the report photographs, the missing evidence is: independently measured dimensions with uncertainties, registered reference CAD/scan, verified scale/camera evidence, independently traced pixel masks, and independently counted visible/total features with separate semantics. These missing values are recorded as unavailable rather than filled using synthetic results or old self-reported percentages.','',
      '## 12. Reproduction and verification','',
      'Run from the project root with the existing Python 3.11 environment and saved datasets/weights:','',
      '```powershell',r'.venv\Scripts\python.exe report-values/extract_report.py',r'.venv\Scripts\python.exe report-values/prepare_inputs.py',r'.venv\Scripts\python.exe -u report-values/run_measurements.py',r'.venv\Scripts\python.exe -u report-values/run_cad_cases.py',r'.venv\Scripts\python.exe -u report-values/run_robustness.py',r'.venv\Scripts\python.exe report-values/build_report.py',r'.venv\Scripts\python.exe -m pytest -q tests','```','',
      'PDF reading tools are isolated under report-values/_tools and do not change project dependencies or the Python 3.11 lock. The extraction script adds that path only for PDF parsing. Numerical inference uses the original environment. Reproduction overwrites outputs in report-values; retain a copy if comparing multiple hardware runs.','',
      '[Measurement log](measurement.log) | [CAD log](cad.log) | [Robustness log](robustness.log) | [Regression log](pytest.log) | [Evidence manifest](evidence-manifest.json) | [Frozen run protocol](run-protocol.json)','',
      'Generated PNG and SVG figures are suitable for report insertion. CSV files retain numeric values and explicit denominators; JSON records retain prediction details and provenance.','']
    testlog=(OUT/'pytest.log').read_text(encoding='utf8',errors='replace')
    report+=['Regression suite result: `'+(next((line for line in reversed(testlog.splitlines()) if 'passed' in line or 'failed' in line),'See pytest.log; run not yet complete')).replace('`','')+'`.','']
    (OUT/'report.md').write_text('\n'.join(report),encoding='utf-8')
    print('Report built:',OUT/'report.md')
if __name__=='__main__': main()
