"""Build explicitly synthetic camera-like layouts and actual generator crop variants."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from sigmatch.retrieval.candidates import generate, overlap

ROOT=Path(__file__).resolve().parents[1]


def main():
    manifest=json.loads((ROOT/'datasets/m04_d/manifest.json').read_text())
    rows=[r for r in manifest['records'] if int(r['original_writer'])>100 and not r['quarantined'] and not r['duplicate']]
    counts={}; selected=[]
    for row in rows:
        writer=row['writer_id']; counts[writer]=counts.get(writer,0)+1
        if counts[writer]<=3: selected.append(row)
    out=ROOT/'data/m04_d/crops';out.mkdir(parents=True,exist_ok=True)
    results=[]
    for index,r in enumerate(selected):
        canvas=np.full((800,1100,3),248,np.uint8)
        cv2.putText(canvas,'DOCUMENT / RESEARCH SAMPLE',(65,80),cv2.FONT_HERSHEY_SIMPLEX,.9,(60,60,60),2)
        cv2.line(canvas,(70,520),(990,520),(100,100,100),1)
        signature=cv2.imread(str(ROOT/r['path']))
        signature=cv2.resize(signature,(360,220))
        canvas[270:490,360:720]=signature
        matrix=cv2.getRotationMatrix2D((550,400),(-5,0,6)[index%3],1)
        canvas=cv2.warpAffine(canvas,matrix,(1100,800),borderValue=(248,248,248))
        corners=np.array([[360,270,1],[720,270,1],[720,490,1],[360,490,1]])@matrix.T
        lo=np.floor(corners.min(0)).astype(int);hi=np.ceil(corners.max(0)).astype(int)
        truth=[int(lo[0]),int(lo[1]),int(hi[0]-lo[0]),int(hi[1]-lo[1])]
        shadow=np.linspace(.65,1,1100)[None,:,None]
        canvas=np.clip(canvas*shadow,0,255).astype('uint8')
        if index%3==0: canvas=cv2.GaussianBlur(canvas,(3,3),.8)
        canvas=cv2.imdecode(cv2.imencode('.jpg',canvas,[cv2.IMWRITE_JPEG_QUALITY,65])[1],1)
        scene=out/f'{index}.jpg';cv2.imwrite(str(scene),canvas)
        proposals=generate(canvas)
        crops=[]
        for c in proposals['candidates']:
            x,y,w,h=c['bbox']; path=out/f'{index}-candidate-{c["id"]}.png'
            cv2.imwrite(str(path),canvas[y:y+h,x:x+w])
            crops.append(dict(path=str(path.relative_to(ROOT)),bbox=c['bbox'],iou=overlap(c['bbox'],truth),
                              label=None,review_status='pending'))
        results.append(dict(scene=str(scene.relative_to(ROOT)),source=r['path'],writer_id=r['writer_id'],
                            source_id=r['source_id'],split=r['split'],capture='synthetic_camera_like',
                            real_photo=False,truth_bbox=truth,candidates=crops,
                            generator={k:v for k,v in proposals.items() if k!='candidates'}))
    (ROOT/'datasets/m04_d/crops.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(dict(scenes=len(results),crops=sum(len(r['candidates']) for r in results),real_photos=0)))

if __name__=='__main__': main()
