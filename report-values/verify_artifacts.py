"""Verify report completeness, numerical consistency and provenance."""
import csv,hashlib,json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'report-values'
def read(p):return json.loads((OUT/p).read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    checks={}
    photos=read('fresh-report-results.json');cohorts=read('fresh-cohort-results.json');cad=read('fresh-cad-results.json');robust=read('fresh-robustness-results.json')
    assert len(photos)==32 and len({r['id'] for r in photos})==16
    assert len(cad)==9 and len(robust)==350 and len(read('fresh-segmentation.json'))==112
    for domain,r in cohorts['results'].items():
        cm=r['automatic_confusion_all'];n=sum(map(sum,cm));matched=sum(sum(row[:4]) for row in cm);correct=sum(cm[i][i] for i in range(4))
        assert n==r['objects'] and matched==r['matched'] and abs(correct/n-r['automatic_accuracy'])<1e-12
    checks['fresh_cases']=dict(report_inputs=16,report_profile_runs=32,cohort_images=216,cohort_objects=225,synthetic_masks=112,cad_attempts=9,valid_cad=sum(r['step_valid'] for r in cad),robustness=350)
    checks['frozen_references_unchanged']=sha(OUT/'references.json')==(OUT/'references.sha256').read_text()
    assert checks['frozen_references_unchanged']
    for p,digest in read('run-protocol.json')['source_sha256'].items():assert sha(ROOT/p)==digest,p
    checks['inference_sources_unchanged_since_run']=True
    for item in read('evidence-manifest.json'):
        assert sha(OUT/item['snapshot'])==item['sha256'] and sha(ROOT/item['source'])==item['sha256']
    checks['source_snapshots_verified']=len(read('evidence-manifest.json'))
    for item in read('source/image-inventory.json'):assert sha(OUT/item['path'])==item['sha256']
    checks['extracted_image_occurrences']=len(read('source/image-inventory.json'))
    report=(OUT/'report.md').read_text(encoding='utf8')
    links=re.findall(r'\]\(([^)]+)\)',report)
    missing=[p for p in links if not p.startswith(('http:','https:','#')) and not (OUT/p).exists()]
    assert not missing,missing
    checks['report_local_links_verified']=len(links)
    assert '216 passed' in (OUT/'pytest.log').read_text()
    checks['regression_tests_passed']=216
    checks['tables']=len(list((OUT/'tables').glob('*.csv')))
    checks['figure_pairs']=len(list((OUT/'figures').glob('*.png')))
    errors=[v['absolute_error'] for r in cad for v in r['dimensions'] if v['absolute_error'] is not None]
    checks['cad_pooled_dimension_mae_mm']=sum(errors)/len(errors)
    checks['cad_pooled_matched_dimensions']=len(errors)
    selected=[r for r in photos if r['kind']=='photograph' and r['profile']=='gear-recovery']
    checks['report_photo_views_correct']=sum(r['correct'] for r in selected)
    checks['report_photo_views']=len(selected)
    (OUT/'verification.json').write_text(json.dumps(checks,indent=2))
    artifacts=[]
    for p in sorted(OUT.rglob('*')):
        relative=p.relative_to(OUT)
        if not p.is_file() or any(v in relative.parts for v in ('_tools','_cache','__pycache__')) or p.name=='artifact-manifest.json':continue
        artifacts.append(dict(path=relative.as_posix(),bytes=p.stat().st_size,sha256=sha(p)))
    (OUT/'artifact-manifest.json').write_text(json.dumps(artifacts,indent=2))
    print(json.dumps(checks,indent=2))
if __name__=='__main__':main()
