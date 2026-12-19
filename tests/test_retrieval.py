"""Behavioral contracts: multiple locations, rejection, caps and local web integration."""
import json
import subprocess
import sys
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sigmatch.web.app import app
from sigmatch.similarity.engine import SimilarityMatcher
from sigmatch.retrieval.candidates import SearchLimits, generate, overlap
from sigmatch.retrieval.pipeline import search


def scene():
    reference=np.full((160,400,3),255,np.uint8)
    cv2.putText(reference,'Sample',(20,110),cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,2,(0,0,0),2)
    target=np.full((900,1100,3),255,np.uint8)
    target[80:240,60:460]=reference;target[480:640,620:1020]=reference
    cv2.putText(target,'ZZZZ',(100,750),cv2.FONT_HERSHEY_SIMPLEX,2,(0,0,0),3)
    return reference,target


def test_multiple_similar_locations_and_rejection_without_exact_changes():
    reference,target=scene();before=target.copy()
    matcher=SimilarityMatcher();ref,_=matcher.register(reference)
    result=search(matcher,ref,target)
    hits=[c for c in result['detections'] if c['decision']=='SIMILAR']
    assert len(hits)==2,result['detections']
    assert min(c['bbox'][1] for c in hits)<300 and max(c['bbox'][1] for c in hits)>400
    assert any(c['decision']=='NOT_SIMILAR' for c in result['candidates'])
    assert result['suppressed'] and result['complete']
    assert np.array_equal(target,before)
    scores=[c['similarity'] for c in result['candidates'] if c['similarity'] is not None]
    assert scores==sorted(scores,reverse=True)


def test_no_candidates_and_limits_are_not_definite_mismatch():
    r,t=scene();m=SimilarityMatcher();ref,_=m.register(r)
    blank=search(m,ref,np.full_like(t,255))
    assert blank['decision']=='UNCERTAIN' and 'no_candidates' in blank['reasons']
    capped=search(m,ref,t,SearchLimits(max_candidates=1))
    assert not capped['complete'] and 'candidate_limit' in capped['reasons']
    assert capped['candidate_generation']['omitted_count']>0
    unusable,_=m.register(np.full_like(r,255))
    assert search(m,unusable,t)['decision']=='UNCERTAIN'


def test_matching_budget_and_failure_reporting(monkeypatch):
    from time import sleep
    r,t=scene();m=SimilarityMatcher();ref,_=m.register(r);original=m.compare
    def slow(*args):sleep(.005);return original(*args)
    monkeypatch.setattr(m,'compare',slow)
    result=search(m,ref,t,SearchLimits(max_match_ms=1))
    assert 'matching_time_limit' in result['reasons'] and result['unprocessed_count']>0
    def broken(*args):raise RuntimeError('local failure')
    monkeypatch.setattr(m,'compare',broken)
    result=search(m,ref,t)
    assert result['decision']=='UNCERTAIN' and result['failures']
    assert 'candidate_matching_failed' in result['reasons']


def test_top_candidate_is_not_forced_positive(monkeypatch):
    r,t=scene();m=SimilarityMatcher();ref,_=m.register(r);original=m.compare
    def reject(*args):
        value=original(*args);value.update(decision='NOT_SIMILAR',similarity=.01);return value
    monkeypatch.setattr(m,'compare',reject)
    result=search(m,ref,t)
    assert result['decision']=='NOT_SIMILAR' and not result['detections']


def test_disconnected_strokes_and_dots_and_original_coordinates():
    image=np.full((1800,2400,3),255,np.uint8)
    cv2.line(image,(600,700),(720,840),(0,0,0),5)
    cv2.line(image,(780,820),(900,700),(0,0,0),5)
    cv2.circle(image,(840,660),7,(0,0,0),-1)
    proposals=generate(image)
    assert any(overlap(c['bbox'],[590,650,325,205])>.6 for c in proposals['candidates'])
    for c in proposals['candidates']:
        x,y,w,h=c['bbox'];assert 0<=x<x+w<=2400 and 0<=y<y+h<=1800


@pytest.mark.parametrize('settings',[dict(max_candidates=True),dict(max_match_ms=0),dict(max_side=9999),dict(max_components=0)])
def test_invalid_limits(settings):
    with pytest.raises(ValueError):SearchLimits(**settings)


def upload(image):return ('image.png',cv2.imencode('.png',image)[1].tobytes(),'image/png')


def test_web_roi_cache_limits_disabled_and_lazy(monkeypatch):
    r,t=scene();edit=dict(x=0,y=0,width=400,height=160,rotation=0)
    with TestClient(app) as client:
        data=dict(model='classical',reference_edit=json.dumps(edit))
        def call():return client.post('/api/similarity/search',files={'reference':upload(r),'target':upload(t)},data=data)
        client.delete('/api/similarity/cache')
        response=call();assert response.status_code==200,response.text
        payload=response.json();assert len([p for p in payload['detections'] if p['decision']=='SIMILAR'])==2
        assert not payload['cache_hit'] and call().json()['cache_hit']
        assert payload['images']['reference'].startswith('data:image/png')
        assert set(payload['images']['candidates'])=={str(c['id']) for c in payload['candidates']}
        data['limits']='{"max_candidates":true}';assert call().status_code==422
        data.pop('limits');edit['width']=401;data['reference_edit']=json.dumps(edit);assert call().status_code==422
        assert client.post('/api/similarity/search',json={}).status_code==415
        for url in ('/','/similarity','/retrieval'):assert client.get(url).status_code==200
        monkeypatch.setenv('SIGMATCH_SIMILARITY_ENABLED','0')
        assert client.get('/retrieval').status_code==404 and call().status_code==404
    result=subprocess.run([sys.executable,'-c',"import sys;from sigmatch.web.app import app;assert 'torch' not in sys.modules;assert 'transformers' not in sys.modules"],capture_output=True,text=True)
    assert result.returncode==0,result.stderr


def test_evaluation_distinguishes_detection_matching_and_unprocessed_failures():
    from sigmatch.retrieval.evaluation import evaluate_scene,summarize
    truth=[dict(bbox=[10,10,50,30],similar=True),dict(bbox=[100,10,50,30],similar=True)]
    p=dict(id=1,bbox=[100,10,50,30],decision='UNCERTAIN')
    result=dict(candidate_generation=dict(candidates=[p],generated_count=1,generation_ms=1),
                detections=[p],candidates=[p],matching_ms=2,search_ms=3,complete=True)
    row=evaluate_scene(result,truth)
    assert row['tp']==0 and row['fn']==2 and row['covered_count']==1
    assert {m['cause'] for m in row['misses']}=={'candidate_detection_failed','similarity_rejected_or_uncertain'}
    row['total_ms']=4;summary=summarize([row]);assert summary['candidate_recall']==.5 and summary['recall']==0
    result['candidates']=[]
    assert evaluate_scene(result,truth)['misses'][1]['cause']=='candidate_not_evaluated'
    # Duplicate predictions at the same location count as an FP, not a second TP.
    p['decision']='SIMILAR';result['detections']=[p,p];result['candidates']=[p]
    row=evaluate_scene(result,truth);assert row['tp']==1 and row['fp']==1 and row['fn']==1


def test_component_cap_is_explicit():
    image=np.full((500,500,3),255,np.uint8)
    for y in range(15,480,20):
        for x in range(15,480,20):cv2.circle(image,(x,y),2,(0,0,0),-1)
    result=generate(image,SearchLimits(max_components=100))
    assert not result['complete'] and 'component_limit' in result['reasons']
    assert result['component_count']>100


def test_tiny_target_returns_actionable_validation_error():
    r,_=scene()
    with TestClient(app) as client:
        response=client.post('/api/similarity/search',files={'reference':upload(r),'target':upload(np.full((8,8,3),255,np.uint8))},
                    data=dict(model='classical',reference_edit=json.dumps(dict(x=0,y=0,width=400,height=160,rotation=0))))
        assert response.status_code==422
