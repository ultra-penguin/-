"""Evaluate a frozen annotated scene manifest once; supports local PM photo manifests."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
import cv2
from sigmatch.retrieval.candidates import SearchLimits
from sigmatch.retrieval.pipeline import search
from sigmatch.retrieval.evaluation import evaluate_scene,summarize
from sigmatch.similarity.engine import SimilarityMatcher

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,default=ROOT/'datasets/m04_b/synthetic.manifest.json')
    p.add_argument('--model',choices=['classical','signet','dinov2'],default='classical')
    p.add_argument('--config',type=Path);p.add_argument('--output',type=Path,default=ROOT/'artifacts/m04_b/evaluation')
    p.add_argument('--max-candidates',type=int,default=96);p.add_argument('--max-match-ms',type=int,default=5000);args=p.parse_args()
    manifest=json.loads(args.manifest.read_text());matcher=SimilarityMatcher(args.model,args.config)
    limits=SearchLimits(max_candidates=args.max_candidates,max_match_ms=args.max_match_ms)
    args.output.mkdir(parents=True,exist_ok=True);rows=[]
    for scene in manifest['scenes']:
        started=perf_counter()
        reference=cv2.imread(str(ROOT/scene['reference']));target=cv2.imread(str(ROOT/scene['target']))
        if reference is None or target is None:raise ValueError('missing local input image')
        if scene.get('reference_edit'):
            from sigmatch.web.app import edit_reference
            reference=edit_reference(reference,scene['reference_edit'])
        registered,hit=matcher.register(reference);result=search(matcher,registered,target,limits)
        row=evaluate_scene(result,scene['annotations'],manifest.get('iou_threshold',.5))
        row.update(id=scene['id'],category=scene['category'],total_ms=(perf_counter()-started)*1000,
                   cache_hit=hit,reference_sha256=hashlib.sha256(reference.tobytes()).hexdigest(),
                   target_sha256=hashlib.sha256(target.tobytes()).hexdigest())
        rows.append(row)
        for candidate in result['detections']:
            x,y,w,h=candidate['bbox'];color=(50,140,20) if candidate['decision']=='SIMILAR' else (0,140,220)
            cv2.rectangle(target,(x,y),(x+w,y+h),color,2)
        cv2.imwrite(str(args.output/(scene['id']+'.jpg')),target)
    categories=sorted({r['category'] for r in rows})
    output=dict(model=args.model,model_identity=matcher.adapter.identity,thresholds=matcher.config['thresholds'][args.model],
                config_identity=matcher.config_identity,limits=limits.to_dict(),initialization_ms=matcher.initialization_ms,
                manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                iou_threshold=manifest.get('iou_threshold',.5),actual_photo_count=manifest.get('actual_photo_count'),
                metrics={c:summarize([r for r in rows if r['category']==c]) for c in categories},scenes=rows)
    (args.output/'results.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output['metrics'],indent=2))


if __name__=='__main__':main()
