"""One reproducible pass. Run with PYTHONPATH pointing to baseline or current src."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from sigmatch.core.image import load_image
from sigmatch.core.pipeline import Matcher

parser=argparse.ArgumentParser()
parser.add_argument('--output',required=True)
args=parser.parse_args()
matcher=Matcher()
rows=[]
for seed in (19301,19302,19303,19304):
    root=Path('data/m02_r1/holdout')
    reference=load_image(root/f'reference_{seed}.png')
    target=load_image(root/f'{seed}_document.png')
    wide=cv2.copyMakeBorder(reference,400,400,700,700,cv2.BORDER_CONSTANT,value=(255,255,255))
    refs=[('wide',wide),('crop',reference)]+[(f'rot{k*90}',np.ascontiguousarray(np.rot90(reference,k))) for k in (1,2,3)]
    for name,image in refs:
        result=matcher.match(matcher.register(image),target)
        rows.append(dict(id=f'{seed}_{name}',positive=True,result=result))
    registered=matcher.register(reference)
    for path in sorted(root.glob(f'{seed}_*.png')):
        kind=path.stem.split('_',1)[1]
        positive=kind not in ('added','handwriting','missing','partial','region_only','similar')
        result=matcher.match(registered,load_image(path))
        rows.append(dict(id=path.stem,positive=positive,result=result))
Path(args.output).parent.mkdir(parents=True,exist_ok=True)
Path(args.output).write_text(json.dumps(rows,indent=2)+'\n')
print(json.dumps(dict(cases=len(rows),positive_match=sum(r['positive'] and r['result']['matched'] for r in rows),false_match=sum(not r['positive'] and r['result']['matched'] for r in rows))))
