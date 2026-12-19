"""One bounded frozen-encoder run. Never reads evaluation scores or changes M04-C."""
import json
import platform
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
import torch
from safetensors.torch import save_file
from sigmatch.similarity.engine import load_config
from sigmatch.similarity.preprocess import prepare
from m04_c_r1_model import ROOT, Projection, encode, load_encoder, loss_terms, sha

OUT = ROOT / 'artifacts/m04_c_r1'


def augment(canvas, rng):
    h, w = canvas.shape
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-5, 5), rng.uniform(.92, 1.06))
    matrix[:, 2] += rng.uniform(-3, 3, 2)
    result = cv2.warpAffine(canvas, matrix, (w, h), borderValue=255)
    # Mild perspective and smooth local handwriting variation, no mirror or deletion.
    source = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    destination = source + rng.uniform(-2, 2, (4, 2)).astype(np.float32)
    result = cv2.warpPerspective(result, cv2.getPerspectiveTransform(source, destination), (w, h), borderValue=255)
    if rng.random() < .35:
        dx = cv2.resize(rng.normal(0, .6, (4, 6)).astype('float32'), (w, h))
        dy = cv2.resize(rng.normal(0, .6, (4, 6)).astype('float32'), (w, h))
        xx, yy = np.meshgrid(np.arange(w, dtype='float32'), np.arange(h, dtype='float32'))
        result = cv2.remap(result, xx + dx, yy + dy, cv2.INTER_LINEAR, borderValue=255)
    if rng.random() < .2:
        result = (cv2.erode if rng.random() < .5 else cv2.dilate)(result, np.ones((2, 2), np.uint8))
    # Resampling matches camera resolution changes without changing writer labels.
    scale = rng.uniform(.65, 1)
    result = cv2.resize(cv2.resize(result, (int(w*scale), int(h*scale))), (w, h))
    if rng.random() < .3:
        result = cv2.GaussianBlur(result, (3, 3), .6)
    background = cv2.resize(rng.uniform(-10, 5, (3, 4)).astype('float32'), (w, h))
    result = np.clip(result.astype(float)*rng.uniform(.85, 1) + rng.uniform(0, 12) + background, 0, 255).astype('uint8')
    if rng.random() < .3:
        result = cv2.imdecode(cv2.imencode('.jpg', result, [cv2.IMWRITE_JPEG_QUALITY, 80])[1], 0)
    return result


def audit_data(config):
    manifest = json.loads((ROOT / 'datasets/m04_c/manifest.json').read_text())
    if sha(ROOT / 'data/m04_a/1-100.rar') != manifest['archive_sha256']:
        raise ValueError('archive checksum mismatch')
    splits = manifest['splits']
    if any(set(splits[a]) & set(splits[b]) for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]):
        raise ValueError('writer leakage')
    hashes = {split: set() for split in splits}
    images, records, seen = {}, [], set()
    # Recheck all 3,000 source records, not just the selected training images.
    for record in manifest['files']:
        path = ROOT / record['path']
        image = cv2.imread(str(path))
        if image is None or sha(path) != record['sha256']:
            raise ValueError('source checksum mismatch: ' + str(path))
        import hashlib
        pixel_hash = hashlib.sha256(image.tobytes()).hexdigest()
        if pixel_hash != record['pixel_sha256']:
            raise ValueError('decoded pixel checksum mismatch')
        for split, writers in splits.items():
            if record['writer'] in writers:
                hashes[split].add(pixel_hash)
        if record['writer'] not in splits['train'] or pixel_hash in seen:
            continue
        prepared = prepare(image, config['preprocessing'])
        if prepared.quality['usable']:
            images.setdefault(record['writer'], []).append(prepared.canvas)
            records.append(record)
            seen.add(pixel_hash)
    if any(hashes[a] & hashes[b] for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]):
        raise ValueError('cross-split duplicate leakage')
    audit = dict(parent_manifest='datasets/m04_c/manifest.json', parent_sha256=sha(ROOT/'datasets/m04_c/manifest.json'),
                 splits=splits, quarantined_cross_label_writers=manifest['quarantined_cross_label_writers'],
                 selected_training_files=records, counts={str(w): len(v) for w, v in images.items()},
                 source_files_verified=len(manifest['files']), cross_split_pixel_overlap=0,
                 attribution=manifest['attribution'], label_status='writer labels are shape proxies; independent shape review unavailable')
    return images, audit


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    weight = OUT/'projection.safetensors'
    if weight.exists():
        raise FileExistsError('bounded run already exists; use a separate checkout for reproduction')
    config_path = ROOT/'datasets/m04_c_r1/train.json'
    cfg = json.loads(config_path.read_text())
    torch.manual_seed(cfg['seed'])
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    rng = np.random.default_rng(cfg['seed'])
    settings = load_config()
    images, audit = audit_data(settings)
    (ROOT/'datasets/m04_c_r1/manifest.json').write_text(json.dumps(audit, indent=2)+'\n')
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    encoder = load_encoder(settings['models']['dinov2'], device)
    start = perf_counter()
    cache, base, index = [], [], {}
    for writer, canvases in images.items():
        index[writer] = []
        for canvas in canvases:
            index[writer].append(len(base))
            base.append(canvas)
    # Original plus two fixed, seeded augmented views; frozen features cached once.
    for view in range(cfg['views']):
        canvases = base if view == 0 else [augment(c, rng) for c in base]
        cache.append(encode(encoder, canvases, device))
        print(json.dumps(dict(feature_view=view, images=len(base), seconds=perf_counter()-start)), flush=True)
    features = torch.stack(cache)
    feature_seconds = perf_counter()-start
    del encoder
    head = Projection()
    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    writers = sorted(images)
    history = []
    for epoch in range(cfg['epochs']):
        head.train()
        losses, contrasts, triplets = [], [], []
        for step in range(cfg['steps_per_epoch']):
            selected = rng.choice(writers, cfg['writers_per_batch'], replace=False)
            ids = [i for writer in selected for i in rng.choice(index[writer], cfg['repetitions_per_writer'], replace=False)]
            views = rng.integers(cfg['views'], size=len(ids))
            labels = torch.arange(len(selected)).repeat_interleave(cfg['repetitions_per_writer'])
            embedding = head(features[views, ids])
            contrast, triplet = loss_terms(embedding, labels, cfg['temperature'], cfg['triplet_margin'])
            loss = contrast + cfg['triplet_weight'] * triplet
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach())); contrasts.append(float(contrast.detach())); triplets.append(float(triplet.detach()))
        row = dict(epoch=epoch+1, loss=float(np.mean(losses)), contrastive=float(np.mean(contrasts)), batch_hard_triplet=float(np.mean(triplets)))
        history.append(row)
        print(json.dumps(row), flush=True)
    save_file(head.cpu().eval().state_dict(), str(weight), metadata={'architecture': 'dinov2-small-frozen-grid-projection-v1', 'data_license': 'CC-BY-4.0'})
    report = dict(config=cfg, config_sha256=sha(config_path), encoder_sha256=settings['models']['dinov2']['sha256'],
                  weights_sha256=sha(weight), manifest_sha256=sha(ROOT/'datasets/m04_c_r1/manifest.json'),
                  feature_device=device, training_device='cpu', encoder_trainable_parameters=0,
                  head_parameters=sum(p.numel() for p in head.parameters()), feature_seconds=feature_seconds,
                  total_seconds=perf_counter()-start, history=history,
                  environment=dict(python=platform.python_version(), torch=torch.__version__, platform=platform.platform()),
                  selected_checkpoint='final epoch', training_runs=1)
    (OUT/'training.json').write_text(json.dumps(report, indent=2)+'\n')

if __name__ == '__main__':
    main()
