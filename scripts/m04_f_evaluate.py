"""Two predeclared fusions, validation-only policy, saved-score evaluation."""
import csv
import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from m04_c_r1_model import ROOT, sha
from m04_c_r1_evaluate import assert_pairs, threshold, decide, metrics, paired_writer_bootstrap
from m04_c_r1_replay import CachedMatcher
from sigmatch.retrieval.pipeline import search
from sigmatch.retrieval.hybrid import fuse, finish
from sigmatch.retrieval.evaluation import evaluate_scene, summarize

OUT=ROOT/'artifacts/m04_f'

def read(p):
    return json.loads((ROOT/p).read_text())

def main():
    if (OUT/'policy.json').exists():
        raise FileExistsError('Preserve frozen policy; use a fresh output checkout')
    manifest=read('datasets/m04_a/manifest.json')
    cal={'r1':read('artifacts/m04_c_r1/calibration.json'),
         'enhanced':read('artifacts/m04_e/calibration.json'),
         'classical':[dict(r,similarity=r['score']) for r in read('artifacts/m04_a/classical-results.json')['rows']['calibration']]}
    for rows in cal.values():
        assert_pairs(rows,manifest['pairs']['calibration'])
    policy=dict(base_commit='bff7653',top_k=10,primary_target=.01,secondary_target=.05,
                normalization='strict empirical negative CDF; minimum of R1 and reviewer',
                selection='No test-driven promotion. Keep existing default unless all primary gates and positive bootstrap lower bound pass.',
                negative_scores={n:sorted(r['similarity'] for r in rows if not r['positive']) for n,rows in cal.items()},thresholds={},
                calibration_manifest_sha256=sha(ROOT/'datasets/m04_a/manifest.json'))
    validation={}
    for name,rows in cal.items():
        policy['thresholds'][name]={str(t):threshold(rows,t) for t in (.01,.05)}
        validation[name]=rows
    for reviewer in ('enhanced','classical'):
        name='r1+'+reviewer
        rows=[dict(a,similarity=fuse(a['similarity'],b['similarity'],policy,reviewer)) for a,b in zip(cal['r1'],cal[reviewer])]
        policy['thresholds'][name]={str(t):threshold(rows,t) for t in (.01,.05)}
        validation[name]=rows
    # Policy persisted before evaluation scores are opened.
    (OUT/'policy.json').write_text(json.dumps(policy,indent=2)+'\n')
    saved={n:read(p) for n,p in dict(r1='artifacts/m04_c_r1/transfer-evaluation.json',enhanced='artifacts/m04_e/enhanced-evaluation.json',classical='artifacts/m04_c_r1/classical-evaluation.json').items()}
    test={n:v['pairs'] for n,v in saved.items()}
    for rows in test.values():
        assert_pairs(rows,manifest['pairs']['evaluation'])
    for reviewer in ('enhanced','classical'):
        test['r1+'+reviewer]=[dict(a,similarity=fuse(a['similarity'],b['similarity'],policy,reviewer)) for a,b in zip(test['r1'],test[reviewer])]
    scenes={s['id']:s for s in read('datasets/m04_b/synthetic.manifest.json')['scenes']}
    results={}; exported={}
    for name, pairs in test.items():
        results[name]={}
        for t in ('0.01','0.05'):
            cut=policy['thresholds'][name][t]; rows=[]; predictions=[]
            for i,base in enumerate(saved['r1']['predictions']):
                source=base if '+' in name else saved[name]['predictions'][i]
                assert source['id']==base['id']
                assert not source['reasons'] and not source['failures'] and not source['unprocessed_count']
                candidates=source['candidates']
                reference_boxes={c['id']:c['bbox'] for c in base['candidates']}
                assert {c['id']:c['bbox'] for c in candidates}==reference_boxes
                matcher=CachedMatcher(name,candidates,cut)
                proposals=dict(candidates=[{k:c[k] for k in ('id','bbox')} for c in candidates],reasons=[],generated_count=len(candidates),generation_ms=0.)
                blank=np.zeros((max(c['bbox'][1]+c['bbox'][3] for c in candidates),max(c['bbox'][0]+c['bbox'][2] for c in candidates),3),np.uint8)
                with patch('sigmatch.retrieval.pipeline.generate',return_value=proposals):
                    result=search(matcher,SimpleNamespace(features=True),blank)
                if '+' in name:
                    reviewer=name.split('+')[1]
                    other=saved[reviewer]['predictions'][i]
                    assert other['id']==base['id']
                    assert {c['id']:c['bbox'] for c in other['candidates']}==reference_boxes
                    # Restore raw R1 scores before fusion; search preserves them.
                    result=finish(result,{c['id']:c['similarity'] for c in other['candidates']},policy,reviewer,t)
                row=evaluate_scene(result,scenes[base['id']]['annotations']);row.update(id=base['id'],total_ms=0.)
                rows.append(row)
                predictions.append(dict(id=base['id'],candidates=result['candidates'],detections=result['detections']))
            pair=decide(pairs,cut)
            summary={k:v for k,v in summarize(rows).items() if '_ms' not in k}
            results[name][t]=dict(validation=metrics(decide(validation[name],cut)),pair=metrics(pair),search=summary,
                                synthetic_scene_false_alarm_rate=sum(r['fp']>0 for r in rows)/len(rows),
                                scenes_with_false_alarm=sum(r['fp']>0 for r in rows),scene_count=len(rows),
                                real_photo_false_alarm_rate=None)
            if '+' in name and t=='0.01':
                results[name][t]['bootstrap_vs_r1']=paired_writer_bootstrap(pair,decide(test['r1'],policy['thresholds']['r1'][t]))
                exported[name]=predictions
    (OUT/'comparison.json').write_text(json.dumps(results,indent=2)+'\n')
    (OUT/'rankings.json').write_text(json.dumps(exported,indent=2)+'\n')
    with (OUT/'comparison.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['model','validation_fpr_budget','pair_recall','pair_fpr','pair_f1','search_recall','search_f1','synthetic_scene_false_alarm_rate'])
        for n,points in results.items():
            for t,r in points.items():
                w.writerow([n,t,r['pair']['recall'],r['pair']['fpr'],r['pair']['f1'],r['search']['recall'],r['search']['f1'],r['synthetic_scene_false_alarm_rate']])
    print(json.dumps(results,indent=2))

if __name__=='__main__':
    main()
