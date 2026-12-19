"""Freeze writer-based validation thresholds, then evaluate one trained M04-E model."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch

from sigmatch.similarity.engine import SimilarityMatcher, load_config
from sigmatch.retrieval.pipeline import search
from sigmatch.retrieval.evaluation import evaluate_scene, summarize
from m04_c_r1_model import ROOT, sha
from m04_c_r1_evaluate import threshold, decide, metrics, assert_pairs, score_pairs, read, paired_writer_bootstrap, distribution
from m04_c_r1_replay import CachedMatcher

OUT = ROOT / 'artifacts/m04_e'
BASELINES = ('classical', 'signet', 'dinov2', 'metric', 'r1')


def replay(name, saved, scenes, cuts):
    rows = []
    for prediction, old in zip(saved['predictions'], saved['scenes']):
        if prediction['reasons'] or prediction['failures'] or prediction['unprocessed_count']:
            raise ValueError('Cannot replay incomplete search as complete')
        candidates = prediction['candidates']
        cached = CachedMatcher(name, candidates, cuts)
        proposals = dict(candidates=[{k:r[k] for k in ('id','bbox')} for r in candidates],
                         reasons=[], generated_count=old['generated_count'], generation_ms=0.)
        width = max(c['bbox'][0]+c['bbox'][2] for c in candidates)
        height = max(c['bbox'][1]+c['bbox'][3] for c in candidates)
        blank = np.zeros((height,width,3), np.uint8)
        with patch('sigmatch.retrieval.pipeline.generate', return_value=proposals):
            found = search(cached, SimpleNamespace(features=True), blank)
        row = evaluate_scene(found, scenes[old['id']]['annotations'])
        row.update(id=old['id'], total_ms=0.)
        rows.append(row)
    summary = {k:v for k,v in summarize(rows).items() if '_ms' not in k}
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', action='store_true', help='Reuse immutable thresholds after an interrupted evaluation')
    args = parser.parse_args()
    if (OUT / 'comparison.json').exists() or ((OUT / 'thresholds.json').exists() and not args.resume):
        raise FileExistsError('Single evaluation already started; preserve outputs')
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    cfg = json.loads((ROOT / 'datasets/m04_e/train.json').read_text())
    training = json.loads((OUT / 'training.json').read_text())
    if sha(OUT / 'projection.safetensors') != training['weights_sha256']:
        raise ValueError('Trained checkpoint changed')
    manifest = json.loads((ROOT / 'datasets/m04_a/manifest.json').read_text())
    validation, evaluation = (manifest['pairs'][s] for s in ('calibration','evaluation'))
    saved, calibration, provenance = {}, {}, {}
    for name in BASELINES:
        original = 'transfer' if name == 'r1' else name
        path = ROOT / f'artifacts/m04_c_r1/{original}-evaluation.json'
        saved[name] = json.loads(path.read_text())
        assert_pairs(saved[name]['pairs'], evaluation)
        if name == 'r1':
            calpath = ROOT / 'artifacts/m04_c_r1/calibration.json'
            rows = json.loads(calpath.read_text())
        elif name == 'metric':
            calpath = ROOT / 'artifacts/m04_c/calibration.json'
            rows = json.loads(calpath.read_text())
        else:
            calpath = ROOT / f'artifacts/m04_a/{name}-results.json'
            rows = [dict(r, similarity=r['score']) for r in json.loads(calpath.read_text())['rows']['calibration']]
        assert_pairs(rows, validation)
        calibration[name] = rows
        provenance[name] = dict(evaluation=str(path.relative_to(ROOT)), evaluation_sha256=sha(path),
                                calibration=str(calpath.relative_to(ROOT)), calibration_sha256=sha(calpath))
    targets = [str(t) for t in cfg['validation_fpr_targets']]
    names = (*BASELINES, 'enhanced')
    primary = str(cfg['primary_validation_fpr'])
    path = OUT / 'frozen-config.json'
    if args.resume:
        frozen = json.loads((OUT / 'thresholds.json').read_text())
        if frozen['training_sha256'] != sha(OUT / 'training.json') or frozen['evaluation_manifest_sha256'] != sha(ROOT / 'datasets/m04_a/manifest.json'):
            raise ValueError('Cannot resume against changed training or evaluation')
        calibration['enhanced'] = json.loads((OUT / 'calibration.json').read_text())
        assert_pairs(calibration['enhanced'], validation)
        matcher = SimilarityMatcher('enhanced', path)
        if matcher.config['models']['enhanced']['sha256'] != training['weights_sha256'] or matcher.config['thresholds']['enhanced'] != frozen['models']['enhanced'][primary]:
            raise ValueError('Frozen research config changed')
    else:
        base = load_config()
        base['models']['enhanced'] = dict(weights=str(OUT / 'projection.safetensors'),sha256=training['weights_sha256'])
        base['thresholds']['enhanced'] = dict(not_similar_max=.1,similar_min=.9)
        staging = OUT / 'staging.json'
        staging.write_text(json.dumps(base,indent=2)+'\n')
        matcher = SimilarityMatcher('enhanced', staging)
        calibration['enhanced'] = score_pairs(matcher, validation)
        (OUT / 'calibration.json').write_text(json.dumps(calibration['enhanced'],indent=2)+'\n')
        frozen = dict(primary_target=cfg['primary_validation_fpr'],
                      policy='Weak writer labels; all cutoffs frozen on 372 historical validation pairs before M04-E test scoring.',
                      evaluation_manifest_sha256=sha(ROOT / 'datasets/m04_a/manifest.json'),
                      training_sha256=sha(OUT / 'training.json'), baseline_score_provenance=provenance,
                      models={name:{t:threshold(calibration[name], float(t)) for t in targets} for name in names})
        # Freeze before reading any new-model evaluation score.
        (OUT / 'thresholds.json').write_text(json.dumps(frozen,indent=2)+'\n')
        base['thresholds']['enhanced'] = frozen['models']['enhanced'][primary]
        base['models']['signet']['weights'] = '../../models/signet.safetensors'
        base['models']['dinov2']['directory'] = '../../models/dinov2-small'
        base['models']['metric']['weights'] = '../m04_c/metric.safetensors'
        base['models']['enhanced']['weights'] = 'projection.safetensors'
        path.write_text(json.dumps(base,indent=2)+'\n')
        staging.unlink()
    matcher.config = load_config(path)
    matcher.config_identity = hashlib.sha256(json.dumps(matcher.config,sort_keys=True).encode()).hexdigest()
    matcher.clear_cache()
    enhanced_pairs = score_pairs(matcher, evaluation)
    (OUT / 'test-pairs.json').write_text(json.dumps(enhanced_pairs,indent=2)+'\n')
    print(json.dumps(dict(stage='pair_evaluation_complete',pairs=len(enhanced_pairs))),flush=True)
    scenes = [s for s in json.loads((ROOT / 'datasets/m04_b/synthetic.manifest.json').read_text())['scenes']
              if s['category']=='synthetic_rewritten_scan_layout']
    scene_map = {s['id']:s for s in scenes}
    predictions, scene_rows = [], []
    baseline_predictions = {p['id']:p for p in saved['r1']['predictions']}
    for scene in scenes:
        ref, _ = matcher.register(read(scene['reference']))
        found = search(matcher, ref, read(scene['target']))
        row = evaluate_scene(found, scene['annotations'])
        row.update(id=scene['id'],total_ms=found['search_ms'])
        scene_rows.append(row)
        prediction = dict(id=scene['id'],reasons=found['reasons'],failures=found['failures'],
                          unprocessed_count=found['unprocessed_count'],
                          candidates=[{k:c[k] for k in ('id','bbox','similarity','decision')} for c in found['candidates']],
                          detections=[{k:c[k] for k in ('id','bbox','similarity','decision')} for c in found['detections']])
        expected = baseline_predictions[scene['id']]['candidates']
        if {c['id']:c['bbox'] for c in expected} != {c['id']:c['bbox'] for c in prediction['candidates']}:
            raise ValueError('Candidate set changed or search incomplete: ' + scene['id'])
        predictions.append(prediction)
        print(json.dumps(dict(scene=scene['id'],tp=row['tp'],fp=row['fp'],fn=row['fn'],complete=row['complete'])),flush=True)
    saved['enhanced'] = dict(pairs=enhanced_pairs,predictions=predictions,scenes=scene_rows,
                             summary=dict(retrieval=summarize(scene_rows)))
    summaries, primary_pairs = {}, {}
    for name in names:
        rows = saved[name]['pairs']
        cuts = frozen['models'][name]
        operating = {t:dict(threshold=cuts[t],validation=metrics(decide(calibration[name],cuts[t])),
                          evaluation=metrics(decide(rows,cuts[t])),
                          retrieval=replay(name,saved[name],scene_map,cuts[t])) for t in targets}
        # Primary replay must match the original live inference results exactly.
        for k in ('tp','fp','fn','recall','precision','f1'):
            if operating[primary]['retrieval'][k] != saved[name]['summary']['retrieval'][k]:
                raise ValueError('Primary replay mismatch: ' + name)
        summaries[name] = dict(operating_points=operating,
                               retrieval=operating[primary]['retrieval'],
                               score_distribution=dict(validation=distribution(calibration[name]),evaluation=distribution(rows)))
        primary_pairs[name] = decide(rows,cuts[primary])
    saved['enhanced']['summary'].update(summaries['enhanced'])
    saved['enhanced']['pairs'] = primary_pairs['enhanced']
    (OUT / 'enhanced-evaluation.json').write_text(json.dumps(saved['enhanced'],indent=2)+'\n')
    best = max(BASELINES,key=lambda n:metrics(primary_pairs[n])['f1'])
    bootstrap = paired_writer_bootstrap(primary_pairs['enhanced'],primary_pairs[best])
    m = metrics(primary_pairs['enhanced'])
    reference = metrics(primary_pairs['r1'])
    gates = dict(independent_pair_fpr_le_5_percent=m['fpr']<=.05,
                 pair_recall_exceeds_r1=m['recall']>reference['recall'],
                 f1_exceeds_best_baseline=m['f1']>metrics(primary_pairs[best])['f1'],
                 retrieval_recall_ge_75_percent=summaries['enhanced']['retrieval']['recall']>=.75,
                 f1_bootstrap_lower_bound_positive=bootstrap['percentile_95'][0]>0,
                 research_demo_authorized=True,production_approved=False)
    report = dict(label_policy=cfg['label_policy'],models=summaries,best_baseline=best,
                  paired_writer_bootstrap=bootstrap,gates=gates,
                  primary_target=cfg['primary_validation_fpr'],all_thresholds_frozen_before_new_test_scores=True,
                  all_primary_replays_match=True,baseline_model_inferences=0,
                  limitations=['Historical public evaluation was previously observed in M04-C/R1; not a fresh private final test.',
                               'Writer labels proxy form; false weak positives and false weak negatives can remain.',
                               'Search scenes are synthetic layouts of repeated scans, not real camera photos.',
                               'FPR budget is set on validation; actual evaluation FPR can exceed that budget.',
                               'Bootstrap is exploratory reference-writer clustering; negative candidate writers can recur.'])
    (OUT / 'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    with (OUT / 'comparison.csv').open('w',newline='') as handle:
        writer=csv.writer(handle)
        writer.writerow(['model','validation_fpr_target','validation_fpr','pair_recall','pair_precision','pair_f1','pair_fpr','search_recall','search_precision','search_f1'])
        for name in names:
            for t in targets:
                point=summaries[name]['operating_points'][t];v=point['validation'];m=point['evaluation'];s=point['retrieval']
                writer.writerow([name,t,v['fpr'],m['recall'],m['precision'],m['f1'],m['fpr'],s['recall'],s['precision'],s['f1']])
    with (OUT / 'weak-writer-failures.csv').open('w',newline='') as handle:
        fields=['reference','candidate','writer','candidate_writer','category','positive','similarity','decision']
        writer=csv.DictWriter(handle,fieldnames=fields,extrasaction='ignore');writer.writeheader()
        writer.writerows(r for r in primary_pairs['enhanced'] if r['positive'] != (r['decision']=='SIMILAR'))
    print(json.dumps(dict(gates=gates,paired_writer_bootstrap=bootstrap)),flush=True)


if __name__ == '__main__':
    main()
