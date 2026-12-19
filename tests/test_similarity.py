"""Behavioral checks for the isolated shape comparison API and reference lifecycle."""
import json
from pathlib import Path
import subprocess
import sys
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sigmatch.similarity.engine import DEFAULT_CONFIG, SimilarityMatcher
from sigmatch.similarity.preprocess import prepare
from sigmatch.web.app import app


def signature(text='Sample'):
    image=np.full((160,400,3),255,np.uint8)
    cv2.putText(image,text,(20,110),cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,2,(0,0,0),2)
    return image


def config_file(tmp_path, **changes):
    config=json.loads(DEFAULT_CONFIG.read_text())
    config.update(changes)
    path=tmp_path/'similarity.json';path.write_text(json.dumps(config));return path


def test_reference_cache_and_multiple_references(tmp_path):
    matcher=SimilarityMatcher(config_path=config_file(tmp_path,cache_capacity=2))
    a=signature();ref,hit=matcher.register(a)
    assert not hit
    again,hit=matcher.register(a.copy())
    assert hit and again is ref
    other,_=matcher.register(signature('Other'))
    result=matcher.compare([ref,other],a)
    assert result['decision']=='SIMILAR' and result['selected_reference']==ref.key
    assert result['reference_count']==2 and result['similarity']>.99
    matcher.register(signature('Third'))
    assert len(matcher.cache)==2
    matcher.clear_cache();assert not matcher.cache


def test_empty_ink_is_uncertain_without_fabricated_score():
    matcher=SimilarityMatcher();ref,_=matcher.register(signature())
    result=matcher.compare(ref,np.full((100,200,3),255,np.uint8))
    assert result['decision']=='UNCERTAIN' and result['similarity'] is None
    blank,_=matcher.register(np.zeros((100,200,3),np.uint8))
    assert matcher.compare(blank,signature())['decision']=='UNCERTAIN'


def test_normalization_preserves_aspect_and_padding_invariance():
    matcher=SimilarityMatcher();a=signature()
    padded=cv2.copyMakeBorder(a,90,50,100,120,cv2.BORDER_CONSTANT,value=(255,255,255))
    before=a.copy()
    ref,_=matcher.register(a)
    assert matcher.compare(ref,padded)['similarity']>.98
    assert np.array_equal(a,before)
    p=prepare(a,matcher.config['preprocessing'])
    assert p.canvas.shape==(170,242)


def test_cross_config_reference_rejected(tmp_path):
    first=SimilarityMatcher();ref,_=first.register(signature())
    second=SimilarityMatcher(config_path=config_file(tmp_path,cache_capacity=1))
    with pytest.raises(ValueError,match='another model/config'):second.compare(ref,signature())
    bad=json.loads(DEFAULT_CONFIG.read_text());bad['thresholds']['classical']['similar_min']=.1
    path=tmp_path/'bad.json';path.write_text(json.dumps(bad))
    with pytest.raises(ValueError,match='thresholds'):SimilarityMatcher(config_path=path)


def test_three_state_policy_is_external(tmp_path):
    a=signature();b=signature('Other')
    for low,high,expected in [(0.01,0.02,'SIMILAR'),(.99,.9999,'NOT_SIMILAR'),(.01,.9999,'UNCERTAIN')]:
        config=json.loads(DEFAULT_CONFIG.read_text())
        config['thresholds']['classical'].update(not_similar_max=low,similar_min=high)
        path=tmp_path/'policy.json';path.write_text(json.dumps(config))
        matcher=SimilarityMatcher(config_path=path);ref,_=matcher.register(a)
        assert matcher.compare(ref,b)['decision']==expected


def upload(image):return ('signature.png',cv2.imencode('.png',image)[1].tobytes(),'image/png')


def test_web_two_regions_and_cache_and_invalid_target():
    with TestClient(app) as client:
        image=signature();edits={k:dict(x=0,y=0,width=400,height=160,rotation=0) for k in ('reference','target')}
        def call():return client.post('/api/similarity/compare',files={'reference':upload(image),'target':upload(image)},data={'model':'classical','edits':json.dumps(edits)})
        client.delete('/api/similarity/cache')
        response=call();assert response.status_code==200,response.text
        assert response.json()['decision']=='SIMILAR'
        assert not response.json()['cache_hit']
        assert call().json()['cache_hit']
        edits['target']['width']=500
        assert call().status_code==422
        edits['target']['width']=True
        assert call().status_code==422
        assert client.post('/api/similarity/compare',json={}).status_code==415


def test_disabled_route_and_lazy_imports(monkeypatch):
    monkeypatch.setenv('SIGMATCH_SIMILARITY_ENABLED','0')
    with TestClient(app) as client:
        assert client.get('/similarity').status_code==404
        assert client.post('/api/similarity/compare').status_code==404
        assert not client.get('/api/similarity/health').json()['enabled']
    result=subprocess.run([sys.executable,'-c',"import sys;from sigmatch.web.app import app;assert 'torch' not in sys.modules;assert 'transformers' not in sys.modules"],capture_output=True,text=True)
    assert result.returncode==0,result.stderr


@pytest.mark.parametrize('model',['signet','dinov2'])
def test_provisioned_cpu_adapters(model):
    config=json.loads(DEFAULT_CONFIG.read_text())
    entry=config['models'][model]
    path=DEFAULT_CONFIG.parent/entry.get('weights',entry.get('directory'))
    if not path.exists():pytest.skip('explicit model provisioning required')
    matcher=SimilarityMatcher(model);a=signature();ref,_=matcher.register(a)
    result=matcher.compare(ref,a)
    assert result['similarity']>.999 and result['model_bytes']>0
    assert str(next(matcher.adapter.model.parameters()).device)=='cpu'
