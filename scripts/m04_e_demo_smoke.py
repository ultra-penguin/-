"""Live optional-model API checks. Uploads stay inference-only; no collection calls."""
import argparse
import json
from pathlib import Path

import cv2
import requests

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', default='http://127.0.0.1:8008')
    args = parser.parse_args()
    url = args.url.rstrip('/')
    session = requests.Session()
    report = dict(url=url, pages={}, research_only=True)
    for path in ('/', '/similarity', '/retrieval', '/collection'):
        response = session.get(url+path, timeout=10)
        response.raise_for_status()
        report['pages'][path] = response.status_code
        if path in ('/similarity','/retrieval'):
            assert response.text.index('value="classical"') < response.text.index('value="enhanced"')
            assert '작성자 약지도' in response.text
    health = session.get(url+'/api/similarity/health',timeout=10).json()
    assert 'enhanced' in health['models']
    report['health'] = health
    image = ROOT / 'data/m04_d/source/a_(417)/1.png'
    h, w = cv2.imread(str(image)).shape[:2]
    edit = dict(x=0,y=0,width=w,height=h,rotation=0)
    data = dict(model='enhanced',edits=json.dumps(dict(reference=edit,target=edit)))
    uploads = {k:('signature.png',image.read_bytes(),'image/png') for k in ('reference','target')}
    scores = []
    for _ in range(2):
        response = session.post(url+'/api/similarity/compare',data=data,files=uploads,timeout=60)
        response.raise_for_status()
        result = response.json()
        assert result['model']=='enhanced' and result['similarity']>.999
        assert 'weak writer' in result['score_semantics']
        scores.append({k:result[k] for k in ('model','model_identity','similarity','decision','cache_hit','score_semantics')})
    assert scores[1]['cache_hit']
    report['enhanced_compare'] = scores
    scene = next(s for s in json.loads((ROOT/'datasets/m04_b/synthetic.manifest.json').read_text())['scenes']
                 if s['category']=='synthetic_rewritten_scan_layout')
    reference = ROOT / scene['reference']
    h,w = cv2.imread(str(reference)).shape[:2]
    response = session.post(url+'/api/similarity/search',
                            data=dict(model='enhanced',reference_edit=json.dumps(dict(x=0,y=0,width=w,height=h,rotation=0))),
                            files=dict(reference=('reference.png',reference.read_bytes(),'image/png'),
                                       target=('document.png',(ROOT/scene['target']).read_bytes(),'image/png')),timeout=60)
    response.raise_for_status()
    found = response.json()
    assert found['model']=='enhanced' and found['complete'] and found['unprocessed_count']==0
    assert 'weak writer' in found['score_semantics']
    report['enhanced_search'] = {k:found[k] for k in ('model','complete','evaluated_count','unprocessed_count','score_semantics')}
    for name, expected in [('19301_document.png','MATCH'),('19301_added.png','NO_MATCH')]:
        directory = ROOT / 'data/m02_r1/holdout'
        response = session.post(url+'/api/match',data=dict(backend='sift'),
                                files=dict(reference=('reference.png',(directory/'reference_19301.png').read_bytes(),'image/png'),
                                           target=('target.png',(directory/name).read_bytes(),'image/png')),timeout=30)
        response.raise_for_status()
        assert response.json()['result']['decision']==expected
        report.setdefault('exact_regression',[]).append(dict(fixture=name,decision=expected))
    (ROOT/'artifacts/m04_e/web-final-smoke.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(report,indent=2,ensure_ascii=False))


if __name__=='__main__':
    main()
