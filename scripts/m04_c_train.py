"""One bounded, writer-disjoint metric learning run. Run from repository root."""
import hashlib
import json
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
import torch
from safetensors.torch import save_file
from sigmatch.similarity.engine import load_config
from sigmatch.similarity.preprocess import prepare
from sigmatch.similarity.metric_model import MetricEncoder, pixels

ROOT = Path(__file__).resolve().parents[1]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    config = json.loads((ROOT/'datasets/m04_c/train.json').read_text())
    seed = config['seed']
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    rng = np.random.default_rng(seed)
    previous = json.loads((ROOT/'datasets/m04_a/manifest.json').read_text())
    if digest(ROOT/'data/m04_a/1-100.rar') != previous['archive_sha256']:
        raise ValueError('source archive checksum mismatch')
    for record in previous['files']:
        if digest(ROOT/record['path']) != record['sha256']:
            raise ValueError('frozen evaluation source checksum mismatch')
    reserved = set(sum(previous['selected_splits'].values(), []))
    splits = dict(train=[w for w in range(1,101) if w not in reserved],
                  validation=previous['splits']['calibration'], test=previous['splits']['evaluation'])
    records = []
    groups = {}
    for path in sorted((ROOT/'data/m04_a/source').glob('*/*.png')):
        writer = int(path.parent.name[3:-1])
        image = cv2.imread(str(path))
        pixel_hash = hashlib.sha256(image.tobytes()).hexdigest()
        record = dict(path=str(path.relative_to(ROOT)), writer=writer, sha256=digest(path), pixel_sha256=pixel_hash)
        records.append(record)
        groups.setdefault(pixel_hash, set()).add(writer)
    # Quarantine every training/validation label sharing any pixels with another label.
    # Existing test stays frozen; never train on its aliases or source pages/repetitions.
    aliases = set().union(*(g for g in groups.values() if len(g)>1))
    excluded = sorted(aliases)
    splits['train'] = [w for w in splits['train'] if w not in aliases]
    splits['validation'] = [w for w in splits['validation'] if w not in aliases]
    settings = load_config()['preprocessing']
    images = {}
    seen = set()
    for record in records:
        if record['writer'] not in splits['train'] or record['pixel_sha256'] in seen:
            continue
        prepared = prepare(cv2.imread(str(ROOT/record['path'])), settings)
        if prepared.quality['usable']:
            images.setdefault(record['writer'], []).append(prepared.canvas)
            seen.add(record['pixel_sha256'])
    splits['train'] = [w for w in splits['train'] if len(images.get(w, []))>=4]
    manifest = dict(splits=splits, quarantined_cross_label_writers=excluded, files=records,
                    attribution={k:previous[k] for k in ('dataset','doi','license','authors','source')},
                    archive_sha256=digest(ROOT/'data/m04_a/1-100.rar'),
                    train_counts={w:len(images[w]) for w in splits['train']},
                    note='All repetitions of each writer belong to one split. Test is frozen M04-A. Same-label shape proxy.')
    (ROOT/'datasets/m04_c/manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    device = config['device']
    model = MetricEncoder().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=.0001)
    def augment(canvas):
        canvas = canvas.copy()
        h,w = canvas.shape
        matrix = cv2.getRotationMatrix2D((w/2,h/2), rng.uniform(-6,6), rng.uniform(.92,1.06))
        matrix[:,2] += rng.uniform(-3,3,2)
        canvas = cv2.warpAffine(canvas,matrix,(w,h),borderValue=255)
        if rng.random()<.25:
            # Less than 2px smooth elastic displacement on the shared canvas.
            dx = cv2.resize(rng.normal(0,.7,(4,6)).astype('float32'),(w,h))
            dy = cv2.resize(rng.normal(0,.7,(4,6)).astype('float32'),(w,h))
            xx,yy = np.meshgrid(np.arange(w,dtype='float32'),np.arange(h,dtype='float32'))
            canvas = cv2.remap(canvas,xx+dx,yy+dy,cv2.INTER_LINEAR,borderValue=255)
        if rng.random()<.2:
            canvas = (cv2.erode if rng.random()<.5 else cv2.dilate)(canvas,np.ones((2,2),np.uint8))
        if rng.random()<.2:
            canvas = cv2.GaussianBlur(canvas,(3,3),.6)
        if rng.random()<.2:
            canvas = cv2.imdecode(cv2.imencode('.jpg',canvas,[cv2.IMWRITE_JPEG_QUALITY,75])[1],0)
        canvas = np.clip(canvas*rng.uniform(.85,1.0)+rng.uniform(0,15),0,255).astype('uint8')
        return pixels(canvas)
    history = []
    start = perf_counter()
    for epoch in range(config['epochs']):
        model.train()
        losses = []
        for _ in range(config['steps_per_epoch']):
            writers = rng.choice(splits['train'],config['writers_per_batch'],replace=False)
            batch = [augment(images[w][i]) for w in writers for i in rng.choice(len(images[w]),4,replace=False)]
            labels = torch.arange(len(writers),device=device).repeat_interleave(4)
            embeddings = model(torch.from_numpy(np.stack(batch)).to(device))
            same = labels[:,None] == labels[None,:]
            diagonal = torch.eye(len(labels), dtype=torch.bool, device=device)
            same = same & ~diagonal
            logits = embeddings @ embeddings.T / config['temperature']
            logits = logits.masked_fill(diagonal, -1e4)
            log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
            loss = -(log_prob * same).sum(1).div(same.sum(1)).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        history.append(dict(epoch=epoch+1,loss=float(np.mean(losses))))
        print(json.dumps(history[-1]),flush=True)
    model = model.cpu().eval()
    output = ROOT/'artifacts/m04_c/metric.safetensors'
    save_file(model.state_dict(),str(output),metadata={'architecture':'metric-cnn-v1','data_license':'CC-BY-4.0','purpose':'shape similarity'})
    report = dict(config=config,device=device,seconds=perf_counter()-start,history=history,
                  weights_sha256=digest(output),manifest_sha256=digest(ROOT/'datasets/m04_c/manifest.json'),
                  parameters=sum(p.numel() for p in model.parameters()))
    (ROOT/'artifacts/m04_c/training.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    main()
