"""Data audit and review queues only; never fits models or alters prior results."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'artifacts/m04_d'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    old=json.loads((ROOT/'datasets/m04_c/manifest.json').read_text())
    fixed={str(w):s for s, writers in old['splits'].items() for w in writers}
    quarantine=set(map(str,old['quarantined_cross_label_writers']))
    rows=[]
    for base,source in [('data/m04_a/source','mendeley-v1'),('data/m04_d/source','mendeley-v1')]:
        for path in sorted((ROOT/base).rglob('*.png')):
            writer=path.parent.name.removeprefix('a_(').removesuffix(')')
            image=cv2.imread(str(path),0)
            if image is None: raise ValueError(f'unreadable {path}')
            ink=image < min(220, float(np.percentile(image,90))*.85)
            ys,xs=np.nonzero(ink)
            if not len(xs): continue
            aspect=float((xs.max()-xs.min()+1)/(ys.max()-ys.min()+1))
            density=float(ink.mean())
            components=cv2.connectedComponents(ink.astype('uint8'))[0]-1
            # Original page identity is unavailable: group all writer crops conservatively.
            rows.append(dict(id=f'{source}:{writer}:{path.stem}',path=str(path.relative_to(ROOT)),
                writer_id=f'{source}:{writer}',source_id=f'{source}:unknown-page:{writer}',
                sha256=sha(path),pixel_sha256=hashlib.sha256(image.tobytes()+str(image.shape).encode()).hexdigest(),
                split=fixed.get(writer,'pending'),
                original_writer=writer,quarantined=writer in quarantine,license='CC-BY-4.0',
                capture='scan',review_status='proxy_writer_label',aspect=aspect,ink_density=density,components=int(components),
                shape_bin=('wide' if aspect>3 else 'compact' if aspect<1.5 else 'medium')+(' sparse' if density<.08 else ' dense')))
    # Reserve unseen writers deterministically; do not change historical evaluation assignments.
    for r in rows:
        if r['split']=='pending':
            bucket=int(hashlib.sha256(r['writer_id'].encode()).hexdigest()[:8],16)%10
            r['split']='train' if bucket<7 else 'validation' if bucket<9 else 'test'
    # Repeated pixels or identical files with inconsistent writers are quarantined in full.
    for key in ('sha256','pixel_sha256'):
        groups=defaultdict(list)
        for r in rows: groups[r[key]].append(r)
        bad={r['writer_id'] for group in groups.values() if len({r['writer_id'] for r in group})>1 for r in group}
        for r in rows:
            if r['writer_id'] in bad: r['quarantined']=True
    dedup=set()
    for r in rows:
        key=(r['writer_id'],r['pixel_sha256'])
        r['duplicate']=key in dedup
        dedup.add(key)
    eligible=[r for r in rows if not r['quarantined'] and not r['duplicate']]
    for key in ('writer_id','source_id','sha256','pixel_sha256'):
        groups=defaultdict(set)
        for r in eligible: groups[r[key]].add(r['split'])
        assert all(len(splits)==1 for splits in groups.values())
    def summary(items):
        counts=Counter(r['writer_id'] for r in items)
        return dict(images=len(items),writers=len(counts),writer_counts=dict(counts),shape_bins=dict(Counter(r['shape_bin'] for r in items)),capture=dict(Counter(r['capture'] for r in items)))
    report=dict(existing=summary([r for r in eligible if r['original_writer'].isdigit() and int(r['original_writer'])<=100]),
                new=summary([r for r in eligible if r['original_writer'].isdigit() and int(r['original_writer'])>100]),
                splits={s:summary([r for r in eligible if r['split']==s]) for s in ('train','validation','test')},
                limitations=['Morphology bins are descriptive pixel proxies, not independently reviewed shape labels.',
                'Single dataset and two institutions; demographics unavailable.', 'Original pages unavailable; writer-level grouping substitutes conservatively.',
                'Public test is reserved but not a private final benchmark.'],
                training_gate={'ready':False,'reason':'Independent hard-negative review and consented real-photo coverage are pending; no training authorized by data readiness.'})
    (OUT/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    (ROOT/'datasets/m04_d/manifest.json').write_text(json.dumps({'source':'https://data.mendeley.com/datasets/ghvhwcpkbg/1','license':'CC-BY-4.0','records':rows},indent=2)+'\n')
    # Similar morphology across different writers: review suggestions, never automatic negative labels.
    representatives={r['writer_id']:r for r in reversed(eligible) if r['split']=='train'}
    reps=list(representatives.values()); pairs=[]
    for i,a in enumerate(reps):
        others=[b for b in reps[i+1:] if b['writer_id']!=a['writer_id']]
        if not others: continue
        b=min(others,key=lambda b:abs(np.log(a['aspect']/b['aspect']))+abs(a['ink_density']-b['ink_density'])*10)
        pairs.append(dict(reference=a['path'],candidate=b['path'],split='train',review_status='pending',
                          label=None,reason='similar aspect and ink density; independent shape review required'))
    (OUT/'hard_negative_review.json').write_text(json.dumps(pairs,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k in ('new','training_gate')},indent=2))

if __name__=='__main__': main()
