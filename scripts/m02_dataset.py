"""Rebuild preserved M01 and source-disjoint synthetic M02 datasets."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from sigmatch.evaluation.dataset import generate, signature, handwriting, place

root = Path('data/m02')
generate('data/synthetic')
for split, seeds in [('calibration', [4101, 4102, 4103]), ('evaluation', [8201, 8202, 8203])]:
    out = root / split
    out.mkdir(parents=True, exist_ok=True)
    cases = []
    for seed in seeds:
        ref = signature(seed)
        name = f'reference_{seed}.png'
        cv2.imwrite(str(out/name), ref)
        for kind in ['perspective','illumination','shadow','low_resolution','compression','document',
                     'similar','missing','added','partial','handwriting','region_only']:
            strokes = ref.copy()
            positive = kind in ['perspective','illumination','shadow','low_resolution','compression','document']
            if kind == 'similar': strokes[:125,170:] = signature(seed+100)[:125,170:]
            if kind == 'missing': strokes[50:100,200:250] = 255
            if kind == 'added': cv2.line(strokes,(250,30),(300,160),25,3)
            if kind == 'partial': strokes[:,240:] = 255
            if kind == 'region_only': strokes[:,110:370] = 255
            if kind == 'handwriting': strokes = handwriting(seed)
            scene, quad = place(strokes, kind)
            if kind in ['illumination','shadow']:
                yy,xx = np.indices(scene.shape)
                factor = .55+.45*xx/scene.shape[1] if kind == 'illumination' else 1-.45*np.exp(-((xx-500)/140)**2)
                scene = np.uint8(scene*factor)
            if kind == 'low_resolution': scene = cv2.resize(cv2.resize(scene,(400,304)),(1000,760))
            if kind == 'compression':
                _, buf = cv2.imencode('.jpg',scene,[cv2.IMWRITE_JPEG_QUALITY,12])
                scene = cv2.imdecode(buf,0)
            target = f'{seed}_{kind}.png'
            cv2.imwrite(str(out/target),scene)
            cases.append(dict(id=f'{seed}_{kind}',reference=name,target=target,positive=positive,
                              polygon=quad if positive else None,category=kind,source='synthetic',split=split,source_id=seed))
    manifest = dict(seed_policy='disjoint procedural source seeds per split',real_capture_count=0,cases=cases,
                    files_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob('*.png'))})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
