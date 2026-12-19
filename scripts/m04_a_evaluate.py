"""One reference per writer. Calibrate on disjoint writers, freeze, then evaluate once."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
import psutil
from sklearn.metrics import roc_auc_score
from sigmatch.similarity.engine import SimilarityMatcher, DEFAULT_CONFIG, load_config

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/m04_a'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarize(rows,thresholds):
    y=np.array([r['positive'] for r in rows],bool)
    scores=np.array([r['score'] if r['score'] is not None else -1 for r in rows])
    pred=scores>=thresholds['similar_min']
    uncertain=(scores>thresholds['not_similar_max'])&(scores<thresholds['similar_min']) | (scores<0)
    tp=int(sum(y&pred));fp=int(sum(~y&pred));fn=int(sum(y&~pred));tn=int(sum(~y&~pred))
    precision=tp/(tp+fp) if tp+fp else 0;recall=tp/(tp+fn) if tp+fn else 0
    return dict(n=len(rows),positive=int(sum(y)),negative=int(sum(~y)),tp=tp,fp=fp,fn=fn,tn=tn,
                precision=precision,recall=recall,f1=2*precision*recall/(precision+recall) if precision+recall else 0,
                fpr=fp/(fp+tn) if fp+tn else None,fnr=fn/(fn+tp) if fn+tp else None,
                roc_auc=float(roc_auc_score(y[scores>=0],scores[scores>=0])) if len(set(y[scores>=0]))==2 else None,
                roc_auc_valid_scores=int(sum(scores>=0)),
                uncertain=int(sum(uncertain)),coverage=float(np.mean(~uncertain)) if len(y) else 0,
                cpu_ms_mean=float(np.mean([r['inference_ms'] for r in rows])) if rows else None,
                cpu_ms_p95=float(np.percentile([r['inference_ms'] for r in rows],95)) if rows else None)


def calibrate(rows):
    # Upper threshold maximizes recall subject to zero observed calibration false positives.
    # This finite sample constraint is not a population FPR guarantee.
    negatives=[r['score'] for r in rows if not r['positive'] and r['score'] is not None]
    positives=[r['score'] for r in rows if r['positive'] and r['score'] is not None]
    if not negatives or not positives:raise ValueError('calibration needs both labels')
    high=min(1.,float(np.nextafter(max(negatives),np.inf)))
    # Low threshold leaves at most approximately 10% calibration positives below the review band.
    low=min(float(np.quantile(positives,.1)), high-.000001)
    return dict(not_similar_max=max(0.,low),similar_min=high,
                calibration='mendeley-ghvhwcpkbg-v1/seed-20261219/20-writers',
                policy='upper: above max calibration negative; lower: positive score 10th percentile')


def read(path):
    image=cv2.imread(str(ROOT/path))
    if image is None:raise ValueError(f'unreadable image: {path}')
    return image


def transformed(image,kind):
    if kind=='rotation':
        h,w=image.shape[:2];return cv2.warpAffine(image,cv2.getRotationMatrix2D((w/2,h/2),8,1),(w,h),borderValue=(255,255,255))
    if kind=='resolution':
        h,w=image.shape[:2];return cv2.resize(cv2.resize(image,(max(16,w//4),max(16,h//4))),(w,h))
    if kind=='illumination':return np.clip(image.astype(float)*.65+45,0,255).astype(np.uint8)
    if kind=='partial':
        out=image.copy();out[:,out.shape[1]//2:]=255;return out
    if kind=='handwriting':
        out=np.full_like(image,255);cv2.putText(out,'ordinary notes',(15,out.shape[0]//2),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,0),2);return out
    return image


def score_rows(matcher,pairs):
    references={};rows=[]
    for pair in pairs:
        refpath=pair['reference']
        if refpath not in references:
            start=perf_counter();reference,_=matcher.register(read(refpath));references[refpath]=(reference,(perf_counter()-start)*1000)
        ref,reg_ms=references[refpath]
        candidate=transformed(read(pair['candidate']),pair.get('transform'))
        result=matcher.compare(ref,candidate)
        rows.append(dict(**pair,score=result['similarity'],inference_ms=result['inference_ms'],registration_ms=reg_ms,
                         reasons=result['reasons']))
    return rows


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--model',choices=['classical','signet','dinov2'],required=True)
    parser.add_argument('--manifest',default='datasets/m04_a/manifest.json');args=parser.parse_args()
    cv2.setNumThreads(1)
    manifest=json.loads((ROOT/args.manifest).read_text())
    cal=set(manifest['splits']['calibration']);test=set(manifest['splits']['evaluation'])
    if cal&test:raise ValueError('writer leakage')
    records={r['path']:r for r in manifest['files']}
    for split,writers in [('calibration',cal),('evaluation',test)]:
        for pair in manifest['pairs'][split]:
            if pair['writer'] not in writers or pair['candidate_writer'] not in writers:raise ValueError('pair writer leakage')
            for key,writer in [('reference',pair['writer']),('candidate',pair['candidate_writer'])]:
                if records[pair[key]]['writer']!=writer:raise ValueError('pair writer/path mismatch')
            if pair['positive']!=(pair['writer']==pair['candidate_writer']):raise ValueError('pair label mismatch')
    if {r['pixel_sha256'] for r in manifest['files'] if r['writer'] in cal}&{r['pixel_sha256'] for r in manifest['files'] if r['writer'] in test}:
        raise ValueError('pixel duplicate leakage')
    for record in manifest['files']:
        if sha(ROOT/record['path'])!=record['sha256']:raise ValueError('dataset image hash mismatch')
    process=psutil.Process();rss_before=process.memory_info().rss
    matcher=SimilarityMatcher(args.model)
    rss_loaded=process.memory_info().rss
    # One warmup before recorded inference. No training or test-dependent model selection.
    warm=read(manifest['pairs']['calibration'][0]['reference']);ref,_=matcher.register(warm);matcher.compare(ref,warm);matcher.clear_cache()
    calibration=score_rows(matcher,manifest['pairs']['calibration'])
    thresholds=calibrate(calibration)
    config=json.loads(DEFAULT_CONFIG.read_text())
    config['thresholds'][args.model]=thresholds
    # Write the frozen policy before independent evaluation. Weights remain pinned.
    for entry in config['models'].values():
        for field in ('weights','directory'):
            if field in entry:entry[field]=str((DEFAULT_CONFIG.parent/entry[field]).resolve())
    OUT.mkdir(parents=True,exist_ok=True)
    frozen=OUT/f'{args.model}-frozen.json';frozen.write_text(json.dumps(config,indent=2)+'\n')
    matcher.config=load_config(frozen)
    matcher.config_identity=hashlib.sha256(json.dumps(matcher.config,sort_keys=True).encode()).hexdigest()
    matcher.clear_cache()
    evaluation=score_rows(matcher,manifest['pairs']['evaluation'])
    synthetic=score_rows(matcher,manifest['pairs']['synthetic'])
    for row in calibration+evaluation+synthetic:
        score=row['score'];row['decision']=('UNCERTAIN' if score is None else 'SIMILAR' if score>=thresholds['similar_min'] else 'NOT_SIMILAR' if score<=thresholds['not_similar_max'] else 'UNCERTAIN')
    output=dict(model=args.model,model_identity=matcher.adapter.identity,thresholds=thresholds,config_identity=matcher.config_identity,manifest_sha256=sha(ROOT/args.manifest),
                cpu=dict(platform=platform.platform(),processor=platform.processor(),threads=1,initialization_ms=matcher.initialization_ms,
                         model_parameter_bytes=matcher.adapter.model_bytes,rss_before=rss_before,rss_after_load=rss_loaded,
                         rss_after_evaluation=process.memory_info().rss),
                calibration=summarize(calibration,thresholds),real_evaluation=summarize(evaluation,thresholds),
                hard_negatives=summarize([r for r in evaluation if r['category']=='hard_other_writer'],thresholds),
                synthetic_evaluation=summarize(synthetic,thresholds),
                synthetic_groups={k:summarize([r for r in synthetic if r['transform']==k],thresholds) for k in ['rotation','resolution','illumination','partial','handwriting']},
                real_groups={k:summarize([r for r in evaluation if r['category']==k],thresholds) for k in ['repeated_genuine','random_other_writer','hard_other_writer']},
                rows=dict(calibration=calibration,evaluation=evaluation,synthetic=synthetic))
    (OUT/f'{args.model}-results.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps({k:v for k,v in output.items() if k!='rows'},indent=2),flush=True)


if __name__=='__main__':main()
