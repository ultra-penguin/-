"""Frozen new source-disjoint synthetic holdout. No parameter tuning on its results."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from sigmatch.evaluation.dataset import signature, place, handwriting

out=Path('data/m02_r1/holdout'); out.mkdir(parents=True,exist_ok=True)
cases=[]
seeds=[19301,19302,19303,19304]
positives=['perspective','rotation','blur','document','shadow','low_resolution','compression','thickness']
negatives=['similar','missing','added','partial','region_only','handwriting','dark_line','faint_line']
for seed in seeds:
    ref=signature(seed); name=f'reference_{seed}.png'; cv2.imwrite(str(out/name),ref)
    for kind in positives+negatives:
        strokes=ref.copy()
        if kind=='similar': strokes[:125,170:]=signature(seed+100)[:125,170:]
        if kind=='missing': strokes[50:100,200:250]=255
        if kind=='added': cv2.line(strokes,(250,30),(300,160),25,3)
        if kind=='partial': strokes[:,240:]=255
        if kind=='region_only': strokes[:,110:370]=255
        if kind=='handwriting': strokes=handwriting(seed)
        if kind in ['dark_line','faint_line']: cv2.line(strokes,(30,40),(450,40),25 if kind=='dark_line' else 180,1)
        if kind=='thickness': strokes=cv2.erode(strokes,np.ones((2,2),np.uint8))
        scene,quad=place(strokes,kind)
        if kind=='shadow':
            _,xx=np.indices(scene.shape); scene=np.uint8(scene*(1-.45*np.exp(-((xx-500)/140)**2)))
        if kind=='low_resolution': scene=cv2.resize(cv2.resize(scene,(400,304)),(1000,760))
        if kind=='compression':
            _,buf=cv2.imencode('.jpg',scene,[cv2.IMWRITE_JPEG_QUALITY,12]);scene=cv2.imdecode(buf,0)
        target=f'{seed}_{kind}.png';cv2.imwrite(str(out/target),scene)
        cases.append(dict(id=f'{seed}_{kind}',reference=name,target=target,positive=kind in positives,
            polygon=quad if kind in positives else None,category=kind,source='synthetic',split='holdout',source_id=seed))
for previous in ['data/m02/calibration/manifest.json','data/m02/evaluation/manifest.json']:
    assert not set(seeds)&{c['source_id'] for c in json.loads(Path(previous).read_text())['cases']}
manifest=dict(real_capture_count=0,source_seeds=seeds,policy='Frozen before first holdout inference; no real captures',cases=cases,
    files_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob('*.png'))})
(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
