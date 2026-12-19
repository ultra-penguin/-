"""Single frozen test evaluation and matched ROI/proposal bottleneck comparison."""
import json
import hashlib
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
from sklearn.metrics import roc_auc_score
from sigmatch.similarity.engine import SimilarityMatcher, DEFAULT_CONFIG
from sigmatch.retrieval.pipeline import search
from sigmatch.retrieval.candidates import overlap
from sigmatch.retrieval.evaluation import evaluate_scene, summarize

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'artifacts/m04_c'


def metrics(rows):
    tp = sum(r['positive'] and r['decision']=='SIMILAR' for r in rows)
    fp = sum(not r['positive'] and r['decision']=='SIMILAR' for r in rows)
    p = sum(r['positive'] for r in rows)
    n = len(rows)-p
    scored = [r for r in rows if r['similarity'] is not None]
    return dict(tp=tp,fp=fp,fn=p-tp,tn=n-fp,positive_count=p,negative_count=n,
                recall=tp/p if p else None,precision=tp/(tp+fp) if tp+fp else 0,
                f1=2*tp/(tp+fp+p) if tp+fp+p else 0,fpr=fp/n if n else None,
                auc=roc_auc_score([r['positive'] for r in scored],[r['similarity'] for r in scored]) if len({r['positive'] for r in scored})==2 else None,
                uncertain=sum(r['decision']=='UNCERTAIN' for r in rows),
                mean_ms=float(np.mean([r.get('inference_ms',0) for r in rows])))


def main():
    previous = json.loads((ROOT/'datasets/m04_a/manifest.json').read_text())
    data = json.loads((ROOT/'datasets/m04_c/manifest.json').read_text())
    config = json.loads(DEFAULT_CONFIG.read_text())
    weight = OUT/'metric.safetensors'
    config['models']['metric'] = dict(weights='../../../artifacts/m04_c/metric.safetensors',sha256=hashlib.sha256(weight.read_bytes()).hexdigest())
    config['thresholds']['metric'] = dict(not_similar_max=.5,similar_min=.9)
    DEFAULT_CONFIG.write_text(json.dumps(config,indent=2)+'\n')
    matcher = SimilarityMatcher('metric')
    def read(path):
        image = cv2.imread(str(ROOT/path))
        if image is None:
            raise ValueError(f'missing image: {path}')
        return image
    cal = []
    for pair in previous['pairs']['calibration']:
        if pair['writer'] not in data['splits']['validation'] or pair['candidate_writer'] not in data['splits']['validation']:
            continue
        ref,_ = matcher.register(read(pair['reference']))
        result = matcher.compare(ref,read(pair['candidate']))
        cal.append(dict(**pair,similarity=result['similarity']))
    if any(r['similarity'] is None for r in cal):
        raise ValueError('unusable calibration input')
    high = float(np.nextafter(max(r['similarity'] for r in cal if not r['positive']),np.inf))
    low = min(float(np.quantile([r['similarity'] for r in cal if r['positive']],.1)), high-1e-6)
    config['thresholds']['metric'] = dict(not_similar_max=max(0,low),similar_min=high,
        policy='upper above maximum validation negative; lower positive 10th percentile; frozen before test',
        calibration_count=len(cal),manifest_sha256=hashlib.sha256((ROOT/'datasets/m04_c/manifest.json').read_bytes()).hexdigest())
    DEFAULT_CONFIG.write_text(json.dumps(config,indent=2)+'\n')
    (OUT/'calibration.json').write_text(json.dumps(cal,indent=2)+'\n')
    scenes = json.loads((ROOT/'datasets/m04_b/synthetic.manifest.json').read_text())['scenes']
    scenes = [s for s in scenes if s['category']=='synthetic_rewritten_scan_layout']
    all_results = {}
    for model in ('classical','signet','dinov2','metric'):
        matcher = SimilarityMatcher(model)
        rows, scene_rows, crops = [],[],[]
        start = perf_counter()
        for pair in previous['pairs']['evaluation']:
            ref,_ = matcher.register(read(pair['reference']))
            result = matcher.compare(ref,read(pair['candidate']))
            rows.append(dict(**pair,**result))
        for scene in scenes:
            ref,_ = matcher.register(read(scene['reference']))
            target = read(scene['target'])
            result = search(matcher,ref,target)
            evaluated = evaluate_scene(result,scene['annotations'])
            evaluated.update(id=scene['id'],total_ms=result['search_ms'])
            scene_rows.append(evaluated)
            for ann in scene['annotations']:
                x,y,w,h = ann['bbox']
                oracle = matcher.compare(ref,target[y:y+h,x:x+w])
                # Best geometrical IoU is chosen independently of model score.
                proposal = max(result['candidates'],key=lambda c:overlap(c['bbox'],ann['bbox']))
                crops.append(dict(scene=scene['id'],positive=ann['similar'],bbox=ann['bbox'],
                                  oracle=oracle,proposal=proposal,iou=overlap(proposal['bbox'],ann['bbox'])))
        oracle_rows = [dict(positive=c['positive'],**c['oracle']) for c in crops]
        proposal_rows = [dict(positive=c['positive'],**{k:v for k,v in c['proposal'].items() if k!='positive'}) for c in crops]
        summary = dict(pair=metrics(rows),retrieval=summarize(scene_rows),
                       oracle=metrics(oracle_rows),proposal=metrics(proposal_rows),
                       initialization_ms=matcher.initialization_ms,model_bytes=matcher.adapter.model_bytes,
                       seconds=perf_counter()-start)
        all_results[model] = summary
        (OUT/f'{model}-evaluation.json').write_text(json.dumps(dict(summary=summary,pairs=rows,scenes=scene_rows,crops=crops),indent=2)+'\n')
        print(json.dumps({model:summary}),flush=True)
    (OUT/'comparison.json').write_text(json.dumps(all_results,indent=2)+'\n')

if __name__=='__main__':
    main()
