"""Validation-only thresholds, then one frozen five-model comparison."""
import hashlib
import json
import math
from time import perf_counter
import cv2
import numpy as np
from sigmatch.similarity.engine import SimilarityMatcher, load_config
from sigmatch.retrieval.pipeline import search
from sigmatch.retrieval.candidates import overlap
from sigmatch.retrieval.evaluation import evaluate_scene, summarize
from m04_c_r1_model import ROOT, ExperimentalAdapter, sha

OUT = ROOT/'artifacts/m04_c_r1'
MODELS = ('classical', 'signet', 'dinov2', 'metric', 'transfer')


def threshold(rows, target):
    if not 0 <= target < 1:
        raise ValueError('invalid FPR target')
    if any(r['similarity'] is None or not np.isfinite(r['similarity']) for r in rows):
        raise ValueError('invalid calibration score; do not silently drop cases')
    negatives = sorted((r['similarity'] for r in rows if not r['positive']), reverse=True)
    positives = [r['similarity'] for r in rows if r['positive']]
    if not negatives or not positives:
        raise ValueError('both calibration classes required')
    budget = math.floor(len(negatives)*target)
    high = float(np.nextafter(negatives[budget], np.inf))
    if high > 1:
        raise ValueError('no valid threshold in [0,1] meets FPR target')
    low = max(0., min(float(np.quantile(positives, .1)), high-1e-6))
    return dict(similar_min=high, not_similar_max=low,
                validation_fpr_target=target, negative_budget=budget,
                policy='lowest attainable cutoff with validation FPR <= target; ties rejected conservatively')


def decide(rows, thresholds):
    output = []
    for row in rows:
        score = row['similarity']
        decision = ('UNCERTAIN' if score is None else 'SIMILAR' if score >= thresholds['similar_min'] else
                    'NOT_SIMILAR' if score <= thresholds['not_similar_max'] else 'UNCERTAIN')
        output.append(dict(row, decision=decision))
    return output


def metrics(rows):
    p = sum(bool(r['positive']) for r in rows)
    n = len(rows)-p
    tp = sum(r['positive'] and r['decision']=='SIMILAR' for r in rows)
    fp = sum(not r['positive'] and r['decision']=='SIMILAR' for r in rows)
    return dict(count=len(rows), positive=p, negative=n, tp=tp, fp=fp, fn=p-tp, tn=n-fp,
                recall=tp/p if p else None, fpr=fp/n if n else None,
                precision=tp/(tp+fp) if tp+fp else 0., f1=2*tp/(p+tp+fp) if p+tp+fp else 0.,
                uncertain=sum(r['decision']=='UNCERTAIN' for r in rows),
                null_scores=sum(r['similarity'] is None for r in rows))


def distribution(rows):
    result = {}
    for label, positive in [('positive', True), ('negative', False)]:
        values = [r['similarity'] for r in rows if r['positive']==positive and r['similarity'] is not None]
        result[label] = dict(count=len(values), quantiles=dict(zip(['min','p10','median','p90','max'],
                            [float(v) for v in np.quantile(values, [0,.1,.5,.9,1])])) )
    return result


def key(row):
    return row['reference'], row['candidate'], row['positive'], row['category']


def assert_pairs(rows, expected):
    if [key(r) for r in rows] != [key(r) for r in expected]:
        raise ValueError('cached score pair order or labels differ from frozen manifest')


def read(path):
    image = cv2.imread(str(ROOT/path))
    if image is None:
        raise ValueError('missing image: '+str(path))
    return image


def score_pairs(matcher, pairs):
    output = []
    for pair in pairs:
        ref, _ = matcher.register(read(pair['reference']))
        result = matcher.compare(ref, read(pair['candidate']))
        output.append(dict(pair, similarity=result['similarity'], decision=result['decision'], inference_ms=result['inference_ms']))
    return output


def make_matcher(name, config_path):
    if name != 'transfer':
        return SimilarityMatcher(name, config_path)
    matcher = SimilarityMatcher('classical', config_path)
    start = perf_counter()
    settings = matcher.config['models']['transfer']
    matcher.adapter = ExperimentalAdapter(matcher.config['models']['dinov2'], settings['weights'], settings['sha256'])
    matcher.model_name = 'transfer'
    matcher.initialization_ms = (perf_counter()-start)*1000
    return matcher


def paired_writer_bootstrap(new, old, samples=2000):
    assert_pairs(new, old)
    writers = sorted({r['writer'] for r in new})
    rng = np.random.default_rng(20261219)
    groups = {w: [i for i, r in enumerate(new) if r['writer']==w] for w in writers}
    deltas = []
    for _ in range(samples):
        ids = [i for w in rng.choice(writers, len(writers), replace=True) for i in groups[w]]
        deltas.append(metrics([new[i] for i in ids])['f1']-metrics([old[i] for i in ids])['f1'])
    return dict(delta_f1=metrics(new)['f1']-metrics(old)['f1'],
                percentile_95=[float(v) for v in np.quantile(deltas, [.025,.975])],
                samples=samples, unit='reference writer block; negative candidate writers can recur across blocks; exploratory only')


def main():
    if (OUT/'comparison.json').exists():
        raise FileExistsError('evaluation already completed; use a separate checkout')
    cv2.setNumThreads(1)
    cfg = json.loads((ROOT/'datasets/m04_c_r1/train.json').read_text())
    training = json.loads((OUT/'training.json').read_text())
    manifest = json.loads((ROOT/'datasets/m04_a/manifest.json').read_text())
    validation = manifest['pairs']['calibration']
    evaluation = manifest['pairs']['evaluation']
    base = load_config()
    base['models']['transfer'] = dict(weights=str(OUT/'projection.safetensors'), sha256=training['weights_sha256'])
    base['thresholds']['transfer'] = dict(not_similar_max=.1, similar_min=.9)
    staging = OUT/'staging.json'
    staging.write_text(json.dumps(base, indent=2)+'\n')
    calibration, cached_test, cached_crops, provenance = {}, {}, {}, {}
    for name in MODELS[:-1]:
        path = ROOT/f'artifacts/m04_c/{name}-evaluation.json'
        saved = json.loads(path.read_text())
        rows = saved['pairs']
        assert_pairs(rows, evaluation)
        cached_test[name] = rows
        cached_crops[name] = saved['crops']
        if name == 'metric':
            calpath = ROOT/'artifacts/m04_c/calibration.json'
            cal = json.loads(calpath.read_text())
        else:
            calpath = ROOT/f'artifacts/m04_a/{name}-results.json'
            cal = [dict(r, similarity=r['score']) for r in json.loads(calpath.read_text())['rows']['calibration']]
        assert_pairs(cal, validation)
        calibration[name] = cal
        provenance[name] = dict(evaluation=str(path.relative_to(ROOT)), evaluation_sha256=sha(path),
                                calibration=str(calpath.relative_to(ROOT)), calibration_sha256=sha(calpath))
    # Validation only. No transfer test scores exist yet.
    matcher = make_matcher('transfer', staging)
    calibration['transfer'] = score_pairs(matcher, validation)
    (OUT/'calibration.json').write_text(json.dumps(calibration['transfer'], indent=2)+'\n')
    frozen = dict(policy='all cutoffs fixed using validation only, before transfer test scoring',
                  primary_target=cfg['primary_validation_fpr'],
                  manifest_sha256=sha(ROOT/'datasets/m04_a/manifest.json'),
                  training_sha256=sha(OUT/'training.json'), score_cache_provenance=provenance, models={})
    for name in MODELS:
        frozen['models'][name] = {str(target): threshold(calibration[name], target) for target in cfg['validation_fpr_targets']}
        base['thresholds'][name] = frozen['models'][name][str(cfg['primary_validation_fpr'])]
    (OUT/'thresholds.json').write_text(json.dumps(frozen, indent=2)+'\n')
    # Store portable experiment-only config; production default.json is untouched.
    # Keep repository-local paths even when this run reuses symlinked weights.
    base['models']['signet']['weights'] = '../../models/signet.safetensors'
    base['models']['dinov2']['directory'] = '../../models/dinov2-small'
    base['models']['metric']['weights'] = '../m04_c/metric.safetensors'
    base['models']['transfer']['weights'] = 'projection.safetensors'
    config_path = OUT/'frozen-config.json'
    config_path.write_text(json.dumps(base, indent=2)+'\n')
    staging.unlink()
    matcher.config['thresholds']['transfer'] = base['thresholds']['transfer']
    cached_test['transfer'] = score_pairs(matcher, evaluation)
    scenes = [s for s in json.loads((ROOT/'datasets/m04_b/synthetic.manifest.json').read_text())['scenes']
              if s['category']=='synthetic_rewritten_scan_layout']
    results, primary_pairs = {}, {}
    for name in MODELS:
        if name != 'transfer':
            active = make_matcher(name, config_path)
        else:
            # reuse the already loaded frozen encoder, replacing experiment config identity
            active = matcher
            active.config = load_config(config_path)
            active.config_identity = hashlib.sha256(json.dumps(active.config, sort_keys=True).encode()).hexdigest()
            active.clear_cache()
        cuts = frozen['models'][name]
        operating = {target: dict(threshold=t, validation=metrics(decide(calibration[name], t)),
                                 evaluation=metrics(decide(cached_test[name], t))) for target, t in cuts.items()}
        primary_pairs[name] = decide(cached_test[name], cuts[str(cfg['primary_validation_fpr'])])
        scene_rows, predictions, crops = [], [], []
        for scene in scenes:
            ref, _ = active.register(read(scene['reference']))
            target = read(scene['target'])
            found = search(active, ref, target)
            row = evaluate_scene(found, scene['annotations'])
            row.update(id=scene['id'], total_ms=found['search_ms'])
            scene_rows.append(row)
            predictions.append(dict(id=scene['id'], reasons=found['reasons'], failures=found['failures'],
                                    unprocessed_count=found['unprocessed_count'],
                                    candidates=[{k: c[k] for k in ('id','bbox','similarity','decision')} for c in found['candidates']],
                                    detections=[{k: c[k] for k in ('id','bbox','similarity','decision')} for c in found['detections']]))
            if name == 'transfer':
                for ann in scene['annotations']:
                    x,y,w,h = ann['bbox']
                    oracle = active.compare(ref, target[y:y+h, x:x+w])
                    proposal = max(found['candidates'], key=lambda c: overlap(c['bbox'], ann['bbox']))
                    crops.append(dict(scene=scene['id'], positive=ann['similar'], bbox=ann['bbox'],
                                      oracle=dict(similarity=oracle['similarity']),
                                      proposal=dict(similarity=proposal['similarity']), iou=overlap(proposal['bbox'], ann['bbox'])))
        if name != 'transfer':
            crops = cached_crops[name]
        t = cuts[str(cfg['primary_validation_fpr'])]
        crop_metrics = {kind: metrics(decide([dict(positive=c['positive'], similarity=c[kind]['similarity']) for c in crops], t))
                        for kind in ('oracle', 'proposal')}
        summary = dict(operating_points=operating, retrieval=summarize(scene_rows), crops=crop_metrics,
                       score_distribution=dict(validation=distribution(calibration[name]), evaluation=distribution(cached_test[name])),
                       model_bytes=active.adapter.model_bytes)
        results[name] = summary
        (OUT/f'{name}-evaluation.json').write_text(json.dumps(dict(summary=summary,pairs=primary_pairs[name],scenes=scene_rows,predictions=predictions,crops=crops),indent=2)+'\n')
        print(json.dumps({name: summary}), flush=True)
    reference = max(MODELS[:-1], key=lambda n: metrics(primary_pairs[n])['f1'])
    bootstrap = paired_writer_bootstrap(primary_pairs['transfer'], primary_pairs[reference])
    candidate = results['transfer']
    m = metrics(primary_pairs['transfer'])
    # Conservative gate decided before examining transfer test results.
    integration = dict(best_baseline=reference, paired_writer_bootstrap=bootstrap,
                       eligible=(bootstrap['percentile_95'][0] > 0 and m['fpr'] <= .05 and
                                 candidate['retrieval']['recall'] > max(results[n]['retrieval']['recall'] for n in MODELS[:-1]) and
                                 candidate['retrieval']['incomplete_images']==0),
                       policy='F1 difference bootstrap lower bound > 0, Pair FPR <= 5%, retrieval Recall exceeds all baselines, no incomplete images; PM approval still required')
    (OUT/'comparison.json').write_text(json.dumps(dict(models=results,integration=integration),indent=2)+'\n')
    print(json.dumps(dict(integration=integration)), flush=True)

if __name__ == '__main__':
    main()
