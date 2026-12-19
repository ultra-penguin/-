"""One PM-approved weak-writer retraining run; test scores are never read here."""
from collections import defaultdict
import json
from pathlib import Path
import platform
from time import perf_counter

import cv2
import numpy as np
import torch
from safetensors.torch import load_file, save_file

from sigmatch.similarity.engine import load_config
from sigmatch.similarity.preprocess import prepare
from m04_c_r1_model import ROOT, Projection, encode, load_encoder, loss_terms, sha
from m04_c_r1_train import augment

OUT = ROOT / 'artifacts/m04_e'


def choose_writers(old, new, forbidden, rng, old_count=4, new_count=4):
    for _ in range(200):
        selected = list(rng.choice(old, old_count, replace=False)) + list(rng.choice(new, new_count, replace=False))
        if not any(frozenset((a, b)) in forbidden for i, a in enumerate(selected) for b in selected[i+1:]):
            return selected
    raise ValueError('Cannot form a balanced batch without excluded writer relations')


def load_data(settings):
    source = json.loads((ROOT / 'datasets/m04_e/source_verified_manifest.json').read_text())
    train = [dict(r, writer_id=f'mendeley-v1:{r["writer"]}', origin='existing')
             for r in source['previously_selected_training_files']]
    train += [dict(r, origin='new') for r in source['new_source_verified'] if r['split'] == 'train']
    validation = [r for r in source['new_source_verified'] if r['split'] == 'validation']
    lookup = {r['path']: r for r in json.loads((ROOT / 'datasets/m04_d/manifest.json').read_text())['records']}
    forbidden = {frozenset((lookup[p['reference']]['writer_id'], lookup[p['candidate']]['writer_id']))
                 for p in source['exclusions']['hard_negative_pairs']}
    if {r['writer_id'] for r in train} & {r['writer_id'] for r in validation}:
        raise ValueError('Training / early-stopping writer leakage')
    historical = json.loads((ROOT / 'datasets/m04_a/manifest.json').read_text())
    heldout = {f'mendeley-v1:{p[k]}' for split in ('calibration', 'evaluation')
               for p in historical['pairs'][split] for k in ('writer', 'candidate_writer')}
    if heldout & {r['writer_id'] for r in train}:
        raise ValueError('Training / historical evaluation writer leakage')
    excluded_paths = set(source['exclusions']['candidate_crops'])
    if any(r['path'] in excluded_paths for r in train + validation):
        raise ValueError('Unreviewed crop included')
    canvases = []
    for record in train + validation:
        path = ROOT / record['path']
        if sha(path) != record['sha256']:
            raise ValueError('Source checksum mismatch: ' + record['path'])
        image = cv2.imread(str(path))
        prepared = prepare(image, settings['preprocessing'])
        if not prepared.quality['usable']:
            raise ValueError('Previously verified input is unusable')
        canvases.append(prepared.canvas)
    return train, validation, canvases[:len(train)], canvases[len(train):], forbidden


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg_path = ROOT / 'datasets/m04_e/train.json'
    cfg = json.loads(cfg_path.read_text())
    if sha(ROOT / cfg['initial_checkpoint']) != cfg['initial_sha256']:
        raise ValueError('Initial checkpoint changed')
    if (OUT / 'projection.safetensors').exists():
        raise FileExistsError('Training output already exists')
    torch.manual_seed(cfg['seed'])
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    rng = np.random.default_rng(cfg['seed'])
    settings = load_config()
    train, validation, base, val_canvases, forbidden = load_data(settings)
    manifest = dict(policy=cfg['label_policy'], train=train, early_stopping_validation=validation,
                    source_manifest_sha256=sha(ROOT / 'datasets/m04_e/source_verified_manifest.json'),
                    historical_evaluation_manifest_sha256=sha(ROOT / 'datasets/m04_a/manifest.json'),
                    counts=dict(existing=sum(r['origin']=='existing' for r in train),
                                new=sum(r['origin']=='new' for r in train), total=len(train), validation=len(validation)),
                    excluded_candidate_crops=1824, excluded_writer_relations=[sorted(pair) for pair in sorted(forbidden, key=lambda p: sorted(p))],
                    weak_positive='same writer; may contain multiple visual forms',
                    weak_negative='different writers; may share visual forms',
                    weak_hard_negative='most similar different writer in a permitted training batch; not reviewed shape truth')
    # Exclusive marker prevents a second run, including after an interrupted fit.
    with (OUT / 'run-started.json').open('x') as handle:
        json.dump(dict(config=cfg, config_sha256=sha(cfg_path), max_training_runs=1), handle, indent=2)
    (ROOT / 'datasets/m04_e/training_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    start = perf_counter()
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    encoder = load_encoder(settings['models']['dinov2'], device)
    cache = []
    for view in range(cfg['views']):
        canvases = base if view == 0 else [augment(c, rng) for c in base]
        cache.append(encode(encoder, canvases, device))
        print(json.dumps(dict(feature_view=view, images=len(base), seconds=perf_counter()-start)), flush=True)
    features = torch.stack(cache)
    val_features = encode(encoder, val_canvases, device)
    del encoder
    feature_seconds = perf_counter()-start
    head = Projection()
    head.load_state_dict(load_file(str(ROOT / cfg['initial_checkpoint'])))
    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    index = defaultdict(list)
    for i, r in enumerate(train):
        index[r['writer_id']].append(i)
    old = sorted({r['writer_id'] for r in train if r['origin']=='existing'})
    new = sorted({r['writer_id'] for r in train if r['origin']=='new'})
    val_writers = sorted({r['writer_id'] for r in validation})
    val_labels = torch.tensor([val_writers.index(r['writer_id']) for r in validation])
    history, best_state, best_loss, best_epoch, stale = [], None, float('inf'), 0, 0
    for epoch in range(cfg['max_epochs']):
        head.train()
        losses, contrasts, triplets = [], [], []
        for _ in range(cfg['steps_per_epoch']):
            selected = choose_writers(old, new, forbidden, rng,
                                      cfg['old_writers_per_batch'], cfg['new_writers_per_batch'])
            ids = [i for writer in selected for i in rng.choice(index[writer], cfg['repetitions_per_writer'], replace=False)]
            views = rng.integers(cfg['views'], size=len(ids))
            labels = torch.arange(len(selected)).repeat_interleave(cfg['repetitions_per_writer'])
            contrast, triplet = loss_terms(head(features[views, ids]), labels, cfg['temperature'], cfg['triplet_margin'])
            loss = contrast + cfg['triplet_weight'] * triplet
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach())); contrasts.append(float(contrast.detach())); triplets.append(float(triplet.detach()))
        head.eval()
        with torch.no_grad():
            contrast, triplet = loss_terms(head(val_features), val_labels, cfg['temperature'], cfg['triplet_margin'])
            val_loss = float(contrast + cfg['triplet_weight'] * triplet)
        if val_loss < best_loss - cfg['early_stopping']['min_delta']:
            best_loss, best_epoch, stale = val_loss, epoch+1, 0
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
        else:
            stale += 1
        row = dict(epoch=epoch+1, loss=float(np.mean(losses)), contrastive=float(np.mean(contrasts)),
                   weak_batch_hard_triplet=float(np.mean(triplets)), validation_weak_writer_loss=val_loss,
                   best_epoch=best_epoch, patience_used=stale)
        history.append(row)
        print(json.dumps(row), flush=True)
        if stale >= cfg['early_stopping']['patience']:
            break
    head.load_state_dict(best_state)
    save_file(head.cpu().eval().state_dict(), str(OUT / 'projection.safetensors'),
              metadata={'architecture': cfg['architecture'], 'label_policy': 'weak-writer-supervision',
                        'data_license': 'CC-BY-4.0', 'purpose': 'research-only'})
    report = dict(config=cfg, config_sha256=sha(cfg_path), training_runs=1, history=history,
                  selected_epoch=best_epoch, selected_validation_loss=best_loss,
                  stopped_early=len(history)<cfg['max_epochs'], feature_seconds=feature_seconds,
                  total_seconds=perf_counter()-start, feature_device=device, training_device='cpu',
                  encoder_trainable_parameters=0, head_parameters=sum(p.numel() for p in head.parameters()),
                  encoder_sha256=settings['models']['dinov2']['sha256'],
                  weights_sha256=sha(OUT / 'projection.safetensors'),
                  manifest_sha256=sha(ROOT / 'datasets/m04_e/training_manifest.json'),
                  counts=manifest['counts'], weak_negative_mining='batch-hard, permitted training writers only',
                  excluded_writer_relations=len(forbidden), balanced_source_samples_per_step=dict(existing=16,new=16),
                  no_test_scores_used=True,
                  environment=dict(python=platform.python_version(),torch=torch.__version__,platform=platform.platform()))
    (OUT / 'training.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
