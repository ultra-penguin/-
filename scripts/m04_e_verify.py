"""Verify immutable research artifacts and the single weak-supervision run."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INTEGRATION_FILES = {
    'src/sigmatch/similarity/adapters.py',
    'src/sigmatch/similarity/engine.py',
    'src/sigmatch/similarity/web.py',
    'src/sigmatch/retrieval/web.py',
    'src/sigmatch/retrieval/pipeline.py',
    'src/sigmatch/web/static/similarity.html',
    'src/sigmatch/web/static/similarity.js',
    'src/sigmatch/web/static/retrieval.html',
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def main():
    out = ROOT / 'artifacts/m04_e'
    before = read(out / 'preservation.json')
    unchanged, changes = {}, {}
    for name, digest in before['sha256'].items():
        now = sha(ROOT / name)
        if now == digest:
            unchanged[name] = now
        elif name in INTEGRATION_FILES:
            changes[name] = dict(before=digest, after=now)
        else:
            raise ValueError('Unexpected baseline modification: ' + name)
    weights = read(out / 'weights-preservation.json')
    for name, digest in weights.items():
        if sha(ROOT / name) != digest:
            raise ValueError('Existing weight modified: ' + name)
    training = read(out / 'training.json')
    started = read(out / 'run-started.json')
    cfg_path = ROOT / 'datasets/m04_e/train.json'
    if sha(cfg_path) != training['config_sha256'] or sha(cfg_path) != started['config_sha256']:
        raise ValueError('Preregistered config changed')
    if training['training_runs'] != 1 or len(training['history']) > started['config']['max_epochs']:
        raise ValueError('Bounded run policy violated')
    if sha(out / 'projection.safetensors') != training['weights_sha256']:
        raise ValueError('New checkpoint checksum mismatch')
    if sha(ROOT / 'datasets/m04_e/training_manifest.json') != training['manifest_sha256']:
        raise ValueError('Training manifest changed')
    frozen = read(out / 'thresholds.json')
    comparison = read(out / 'comparison.json')
    evaluation = read(out / 'enhanced-evaluation.json')
    if frozen['training_sha256'] != sha(out / 'training.json'):
        raise ValueError('Evaluation refers to different training run')
    if frozen['evaluation_manifest_sha256'] != sha(ROOT / 'datasets/m04_a/manifest.json'):
        raise ValueError('Historical evaluation changed')
    for name, info in frozen['baseline_score_provenance'].items():
        for kind in ('evaluation','calibration'):
            if sha(ROOT / info[kind]) != info[kind+'_sha256']:
                raise ValueError('Baseline cache changed: ' + name)
    expected = read(ROOT / 'datasets/m04_a/manifest.json')['pairs']['evaluation']
    for a, b in zip(evaluation['pairs'], expected, strict=True):
        if any(a[k] != b[k] for k in ('reference','candidate','writer','candidate_writer','positive','category')):
            raise ValueError('Evaluation pair labels or ordering changed')
    if not comparison['all_thresholds_frozen_before_new_test_scores'] or not comparison['all_primary_replays_match']:
        raise ValueError('Evaluation policy failed')
    result = dict(base_commit=before['base_commit'], unchanged_baseline_files=len(unchanged),
                  intended_research_integration_changes=changes, existing_weights=weights,
                  new_weights_sha256=training['weights_sha256'],training_runs=1,
                  selected_epoch=training['selected_epoch'],same_evaluation_pairs=len(expected),
                  baseline_score_cache_hashes_verified=True,
                  exact_matcher_and_candidate_generator_unchanged=True,
                  effective_training_policy='PM-approved weak writer supervision; previous audit gate superseded',
                  all_checks_passed=True)
    (out / 'final-verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
