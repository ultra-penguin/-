"""Combine consented captures with frozen corpus for leakage-safe review/export."""
import hashlib
import json
from pathlib import Path
import cv2
from sigmatch.data.splits import grouped_split

ROOT=Path(__file__).resolve().parents[1]


def main():
    corpus=json.loads((ROOT/'datasets/m04_d/manifest.json').read_text())['records']
    rows=list(corpus)
    for path in sorted((ROOT/'data/m04_d/consented').glob('*/record.json')):
        r=json.loads(path.read_text());image_path=path.parent/'image.png'
        if r.get('consent') is not True or r.get('policy')!='m04-d-v1': continue
        image=cv2.imread(str(image_path),0)
        digest=hashlib.sha256(image_path.read_bytes()).hexdigest()
        if digest!=r['sha256']: raise ValueError('collected file hash mismatch')
        # Prefix arbitrary UI IDs consistently; original document links remain global within collection.
        rows.append(dict(id=r['id'],path=str(image_path.relative_to(ROOT)),writer_id='collection:'+r['writer_id'],
                         source_id='collection:'+r['source_id'],sha256=digest,
                         pixel_sha256=hashlib.sha256(image.tobytes()+str(image.shape).encode()).hexdigest(),
                         bbox=r['bbox'],label=r['label'],capture=r['capture'],review_status=r['review_status']))
    result=grouped_split(rows)
    for r in result:
        r['training_eligible']=(r['assigned_split']=='train' and not r.get('quarantined') and not r.get('duplicate') and r.get('review_status')=='approved')
    (ROOT/'datasets/m04_d/collection_split.json').write_text(json.dumps(result,indent=2)+'\n')
    print('records:',len(result),'approved train:',sum(r['training_eligible'] for r in result))

if __name__=='__main__': main()
