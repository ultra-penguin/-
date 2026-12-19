"""Live hybrid, cache and unchanged Exact API checks."""
import json
from pathlib import Path
import cv2
import requests
ROOT=Path(__file__).resolve().parents[1]
url='http://127.0.0.1:8010'
report=dict(url=url,pages={})
for page in ('/','/retrieval','/similarity'):
    r=requests.get(url+page);r.raise_for_status();report['pages'][page]=r.status_code
scene=next(s for s in json.loads((ROOT/'datasets/m04_b/synthetic.manifest.json').read_text())['scenes'] if s['category']=='synthetic_rewritten_scan_layout')
ref=ROOT/scene['reference'];h,w=cv2.imread(str(ref)).shape[:2]
for model in ('hybrid-enhanced','hybrid-classical'):
    for attempt in range(2):
        r=requests.post(url+'/api/similarity/search',data=dict(model=model,reference_edit=json.dumps(dict(x=0,y=0,width=w,height=h,rotation=0))),files=dict(reference=('ref.png',ref.read_bytes(),'image/png'),target=('target.png',(ROOT/scene['target']).read_bytes(),'image/png')),timeout=120)
        r.raise_for_status();v=r.json()
        assert v['model']==model and len(v['top_k'])<=10
        assert v['complete'] and v['reranked_count']==len(v['top_k'])
        if attempt: assert v['cache_hit']
        report.setdefault(model,[]).append({k:v[k] for k in ('complete','decision','cache_hit','reranked_count','search_ms','config_identity')})
for name,expected in [('19301_document.png','MATCH'),('19301_added.png','NO_MATCH')]:
    d=ROOT/'data/m02_r1/holdout'
    r=requests.post(url+'/api/match',data=dict(backend='sift'),files=dict(reference=('ref.png',(d/'reference_19301.png').read_bytes(),'image/png'),target=('target.png',(d/name).read_bytes(),'image/png')),timeout=60)
    r.raise_for_status();assert r.json()['result']['decision']==expected
    report.setdefault('exact',[]).append(expected)
(ROOT/'artifacts/m04_f/web-smoke.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
