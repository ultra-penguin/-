"""Deterministic synthetic layouts from frozen M04-A evaluation scans; NOT real photos."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from sigmatch.similarity.engine import load_config
from sigmatch.similarity.preprocess import prepare

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--source-root',type=Path,default=ROOT/'data/m04_a/source');args=parser.parse_args()
    previous=json.loads((ROOT/'datasets/m04_a/manifest.json').read_text())
    records={r['path']:r for r in previous['files']}
    writers=previous['splits']['evaluation']
    settings=load_config()['preprocessing'];rows=[]
    directory=ROOT/'data/m04_b';directory.mkdir(parents=True,exist_ok=True)
    def read(writer,sample):
        path=args.source_root/f'a_({writer})/{sample}.png'
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        original=f'data/m04_a/source/a_({writer})/{sample}.png'
        if digest!=records[original]['sha256']:raise ValueError('M04-A source hash mismatch')
        return cv2.imread(str(path)),dict(path=original,sha256=digest)
    for index,writer in enumerate(writers):
        ref,ref_source=read(writer,1)
        cv2.imwrite(str(directory/f'{writer}-reference.png'),ref)
        pairs=[p for p in previous['pairs']['evaluation'] if p['writer']==writer and p['positive']][:2]
        for category in ('synthetic_same_signature_layout','synthetic_rewritten_scan_layout'):
            target=np.full((1000,1400,3),255,np.uint8)
            cv2.putText(target,'LOCAL DOCUMENT / SIGNATURE REVIEW',(70,80),cv2.FONT_HERSHEY_SIMPLEX,1,(80,80,80),2)
            cv2.line(target,(70,110),(1300,110),(150,150,150),1)
            annotations=[];sources=[]
            entries=[(writer,1),(writer,1)] if category=='synthetic_same_signature_layout' else [(writer,int(Path(p['candidate']).stem)) for p in pairs]
            entries.append((writers[(index+1)%len(writers)],1))
            for slot,((who,sample),(x,y,w,h)) in enumerate(zip(entries,[(120,200,340,190),(830,570,420,235),(130,650,340,190)])):
                image,source=read(who,sample);canvas=prepare(image,settings).canvas
                stamp=cv2.resize(canvas,(w,h),interpolation=cv2.INTER_AREA if w<242 else cv2.INTER_LINEAR)
                if category=='synthetic_same_signature_layout' and slot==1:
                    # Resampling/brightness simulation only; never labelled a camera recapture.
                    stamp=cv2.resize(cv2.resize(stamp,(w//2,h//2)),(w,h))
                    stamp=np.clip(stamp.astype(float)*.85+30,0,255).astype(np.uint8)
                target[y:y+h,x:x+w]=cv2.cvtColor(stamp,cv2.COLOR_GRAY2BGR)
                ys,xs=np.nonzero(stamp<180)
                box=[x+int(xs.min())-5,y+int(ys.min())-5,int(xs.max()-xs.min()+1)+10,int(ys.max()-ys.min()+1)+10]
                annotations.append(dict(bbox=box,similar=slot<2));sources.append(source)
            key=f'{writer}-{category}';cv2.imwrite(str(directory/f'{key}.png'),target)
            rows.append(dict(id=key,category=category,reference=f'data/m04_b/{writer}-reference.png',
                             target=f'data/m04_b/{key}.png',annotations=annotations,sources=sources,reference_source=ref_source))
    manifest=dict(schema_version='m04-b-evaluation/1',iou_threshold=.5,actual_photo_count=0,
                  scope='Synthetic document layouts of real scans; same-label rewritten samples are a shape proxy, not identity ground truth.',
                  attribution={k:previous[k] for k in ('dataset','doi','license','authors')},scenes=rows)
    dest=ROOT/'datasets/m04_b';dest.mkdir(parents=True,exist_ok=True)
    (dest/'synthetic.manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'{len(rows)} synthetic layouts; real camera captures: 0')


if __name__=='__main__':main()
