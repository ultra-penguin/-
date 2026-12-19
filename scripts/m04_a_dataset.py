"""Freeze writer-disjoint repeated-writing pairs before model inference."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import subprocess
import cv2
import numpy as np
from sigmatch.similarity.engine import SimilarityMatcher

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/m04_a'
DEST=ROOT/'datasets/m04_a'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    archive=DATA/'1-100.rar'
    if sha(archive)!='8a62f95bd80a90399ddd7d23e3d63f665c69db1afe0c37dfd52a55ea537ddde6':raise ValueError('archive checksum mismatch')
    ids=np.random.default_rng(20261219).permutation(np.arange(1,101))[:40].tolist()
    splits=dict(calibration=ids[:20],evaluation=ids[20:])
    source=DATA/'source';source.mkdir(exist_ok=True)
    # Only selected writers, all 30 repetitions retained for source-side visual review.
    members=subprocess.check_output(['tar','-tf',str(archive)],text=True).splitlines()
    selected=[m for m in members if (match:=re.match(r'a_\((\d+)\)/',m)) and int(match.group(1)) in ids]
    if not selected:raise ValueError('unexpected archive layout')
    subprocess.run(['tar','-xf',str(archive),'-C',str(source),*selected],check=True)
    def path(writer,sample):return str((source/f'a_({writer})/{sample}.png').relative_to(ROOT))
    files={};pairs={};matcher=SimilarityMatcher();vectors={}
    for writer in ids:
        for sample in range(1,11):
            p=path(writer,sample);files[p]=dict(path=p,writer=writer,sample=sample,sha256=sha(ROOT/p),pixel_sha256=hashlib.sha256(cv2.imread(str(ROOT/p)).tobytes()).hexdigest())
        reference,_=matcher.register(cv2.imread(str(ROOT/path(writer,1))))
        if reference.features is None:raise ValueError(f'unusable mining reference: {writer}')
        vectors[writer]=reference.features.vector
    pixel_groups=defaultdict(list)
    for record in files.values():pixel_groups[record['pixel_sha256']].append(record)
    cross_writer_duplicates=[group for group in pixel_groups.values() if len({r['writer'] for r in group})>1]
    # Keep the lowest dataset label and quarantine aliases. This is content grouping, not identity inference.
    quarantined=sorted({writer for group in cross_writer_duplicates for writer in sorted({r['writer'] for r in group})[1:]})
    selected_splits={k:list(v) for k,v in splits.items()}
    splits={k:[w for w in v if w not in quarantined] for k,v in splits.items()}
    duplicates=[]
    for split,writers in splits.items():
        rows=[]
        for i,writer in enumerate(writers):
            reference=path(writer,1)
            seen={files[reference]['pixel_sha256']}
            other=writers[(i+1)%len(writers)]
            for sample in range(2,11):
                candidate=path(writer,sample)
                if files[candidate]['pixel_sha256'] in seen:
                    duplicates.append(candidate);continue
                seen.add(files[candidate]['pixel_sha256'])
                rows.append(dict(reference=reference,candidate=candidate,writer=writer,candidate_writer=writer,
                                 positive=True,category='repeated_genuine'))
                rows.append(dict(reference=reference,candidate=path(other,sample),writer=writer,candidate_writer=other,
                                 positive=False,category='random_other_writer'))
            hard=max((w for w in writers if w!=writer),key=lambda w:float(vectors[writer]@vectors[w]))
            rows.append(dict(reference=reference,candidate=path(hard,1),writer=writer,candidate_writer=hard,
                             positive=False,category='hard_other_writer'))
        pairs[split]=rows
    pairs['synthetic']=[]
    for writer in splits['evaluation']:
        for transform in ('rotation','resolution','illumination','partial','handwriting'):
            pairs['synthetic'].append(dict(reference=path(writer,1),candidate=path(writer,1),writer=writer,candidate_writer=writer,
                                           positive=transform in ('rotation','resolution','illumination'),category='synthetic',transform=transform))
    calhash={r['pixel_sha256'] for r in files.values() if r['writer'] in splits['calibration']}
    testhash={r['pixel_sha256'] for r in files.values() if r['writer'] in splits['evaluation']}
    if calhash&testhash:raise ValueError('identical image across writer splits')
    manifest=dict(schema_version='m04-a-real/2',selected_splits=selected_splits,quarantined_writer_labels=quarantined,cross_writer_pixel_duplicates=[[r['path'] for r in group] for group in cross_writer_duplicates],dataset='Offline Handwriting Signature',doi='10.17632/ghvhwcpkbg.1',license='CC BY 4.0',
                  source='https://data.mendeley.com/datasets/ghvhwcpkbg/1',archive_sha256=sha(archive),
                  authors=['jafar majidpour','Fatih Özyurt','mohammed Hussein Abdalla','Tarik A. Rashid'],
                  seed=20261219,splits=splits,reference_sample=1,candidate_samples=list(range(2,11)),
                  label_scope='same-writer repeated genuine is a proxy for morphological similarity; no identity/authenticity claims',
                  hard_mining='max classical HOG cosine among other writers reference images within the same split; no neural mining',
                  excluded_byte_identical_repeats=duplicates,files=list(files.values()),pairs=pairs)
    DEST.mkdir(parents=True,exist_ok=True)
    (DEST/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(splits=splits,pairs={k:len(v) for k,v in pairs.items()},duplicates=duplicates)),flush=True)
    # Contact sheets of sample 1/2/10, independent of model predictions.
    out=ROOT/'artifacts/m04_a';out.mkdir(parents=True,exist_ok=True)
    for split,writers in splits.items():
        sheet=np.full((5*130,4*540,3),255,np.uint8)
        for index,writer in enumerate(writers):
            x=(index%4)*540;y=(index//4)*130
            cv2.putText(sheet,f'writer {writer}: 1 / 2 / 10',(x+4,y+16),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),1)
            for j,sample in enumerate((1,2,10)):
                image=cv2.imread(str(ROOT/path(writer,sample)))
                # Crop whitespace for readable review, using the fixed preprocessing.
                from sigmatch.similarity.preprocess import prepare
                canvas=prepare(image,matcher.config['preprocessing']).canvas
                thumb=cv2.resize(canvas,(170,110))
                sheet[y+20:y+130,x+j*180:x+j*180+170]=cv2.cvtColor(thumb,cv2.COLOR_GRAY2BGR)
        cv2.imwrite(str(out/f'{split}-contact.png'),sheet)


if __name__=='__main__':main()
