from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import pytest
from sigmatch.retrieval.hybrid import normalize, fuse, finish


def policy():
    return dict(top_k=2,negative_scores={'r1':[.1,.3,.5,.7], 'classical':[.1,.3,.5,.7]},
                thresholds={'r1+classical':{'0.01':dict(similar_min=.9,not_similar_max=.5)}})


def test_normalization_ties_null_and_scale():
    assert normalize(.5,[.1,.3,.5,.7])==.5
    assert normalize(None,[.1]) is None
    assert normalize(float('nan'),[.1]) is None
    assert fuse(.9,.4,policy(),'classical')==.5


def test_ranking_top_k_review_and_nms():
    result=dict(complete=True,candidates=[dict(id=3,bbox=[30,0,10,10],similarity=.75),
                 dict(id=2,bbox=[0,0,10,10],similarity=.8),dict(id=1,bbox=[0,0,10,10],similarity=.9)])
    found=finish(result,{1:.9,2:None,3:.9},policy(),'classical')
    assert [c['id'] for c in found['top_k']]==[1,2]
    assert found['confirmed_candidates'][0]['id']==1
    assert found['suppressed']==[dict(id=2,by=1)]
    assert found['candidates'][2]['review_status']=='outside_top_k'
    assert found['candidates'][1]['decision']=='UNCERTAIN'


def test_unreviewed_candidate_never_confirmed():
    result=dict(complete=False,candidates=[dict(id=1,bbox=[0,0,10,10],similarity=1.)])
    found=finish(result,{},policy(),'classical')
    assert found['decision']=='UNCERTAIN'
    assert not found['confirmed_candidates']
    assert found['review_candidates'][0]['id']==1
