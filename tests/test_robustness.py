"""ROI inference and foreground coordinates, including insufficient evidence."""
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sigmatch.core.pipeline import Matcher
from sigmatch.evaluation.dataset import signature
from sigmatch.web.app import app, edit_reference


def test_roi_pixels_rotation_and_original_unchanged():
    original=np.arange(120*160*3,dtype=np.uint8).reshape(120,160,3)
    backup=original.copy()
    edit=dict(x=30,y=20,width=80,height=60,rotation=90)
    assert np.array_equal(edit_reference(original,edit),np.rot90(original[20:80,30:110],-1))
    assert np.array_equal(original,backup)


def test_api_roi_used_and_bad_roi_rejected():
    client=TestClient(app)
    ref=signature(77)
    wide=cv2.copyMakeBorder(ref,100,100,200,200,cv2.BORDER_CONSTANT,value=255)
    def raw(a):return cv2.imencode('.png',a)[1].tobytes()
    files={'reference':('r.png',raw(wide)),'target':('t.png',raw(ref))}
    import json
    edit=dict(x=200,y=100,width=480,height=200,rotation=90)
    response=client.post('/api/match',files=files,data={'reference_edit':json.dumps(edit)})
    assert response.status_code==200,response.text
    data=response.json()
    assert data['result']['matched'],data['result']['rejection_reasons']
    assert data['reference_edit']==edit
    assert data['effective_reference_size']==[200,480]
    edit['x']=-1
    assert client.post('/api/match',files=files,data={'reference_edit':json.dumps(edit)}).status_code==422


@pytest.mark.parametrize('k',[0,1,2,3])
def test_wide_rotated_reference_coordinates(k):
    ref=signature(77)
    wide=cv2.copyMakeBorder(ref,400,400,700,700,cv2.BORDER_CONSTANT,value=255)
    rotated=np.ascontiguousarray(np.rot90(wide,k))
    target=np.full((700,1000),255,np.uint8);target[300:500,250:730]=ref
    matcher=Matcher();registered=matcher.register(rotated);result=matcher.match(registered,target)
    assert result['matched'],result['rejection_reasons']
    # Mapping the original reference ink through the returned H must locate target ink.
    points=np.float32([[[700+100,400+100]]])
    h,w=wide.shape
    for _ in range(k):
        points=np.stack([points[...,1],w-1-points[...,0]],axis=-1);h,w=w,h
    mapped=cv2.perspectiveTransform(points,np.array(result['homography']))[0,0]
    assert mapped==pytest.approx([350,400],abs=3)
    assert 240<result['bbox_xyxy'][0]<350


@pytest.mark.parametrize('seed',[0,1,2])
def test_distributed_partial_regression(seed):
    from sigmatch.core.image import load_image
    matcher=Matcher()
    reference=matcher.register(load_image(f'data/synthetic/reference_{seed}.png'))
    result=matcher.match(reference,load_image(f'data/synthetic/ref{seed}_partial_distributed.png'))
    assert not result['matched']
