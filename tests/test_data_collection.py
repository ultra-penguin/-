import io
import json
from pathlib import Path
from PIL import Image
from fastapi.testclient import TestClient
from sigmatch.web.app import app


def upload():
    buf=io.BytesIO();Image.new('RGB',(100,60),'white').save(buf,format='PNG')
    return {'image':('test.png',buf.getvalue(),'image/png')}


def fields():
    return dict(consent='yes',policy='m04-d-v1',writer_id='w1',shape_id='s1',source_id='p1',capture='real_photo',label='signature',bbox='[0,0,100,60]')


def test_consent_and_withdrawal(tmp_path,monkeypatch):
    monkeypatch.setenv('SIGMATCH_COLLECTION_DIR',str(tmp_path))
    client=TestClient(app)
    data=fields();data['consent']='no'
    assert client.post('/api/collection',data=data,files=upload()).status_code==422
    assert list(tmp_path.iterdir())==[]
    response=client.post('/api/collection',data=fields(),files=upload())
    assert response.status_code==200
    value=response.json(); directory=tmp_path/value['id']
    record=json.loads((directory/'record.json').read_text())
    assert record['review_status']=='pending' and record['consent'] is True
    assert value['withdrawal_token'] not in (directory/'record.json').read_text()
    assert client.delete('/api/collection/'+value['id']).status_code==403
    assert client.delete('/api/collection/'+value['id'],headers={'X-Withdrawal-Token':value['withdrawal_token']}).status_code==200
    assert not directory.exists()


def test_invalid_region_origin(tmp_path,monkeypatch):
    monkeypatch.setenv('SIGMATCH_COLLECTION_DIR',str(tmp_path))
    client=TestClient(app);data=fields();data['bbox']='[-1,0,100,60]'
    assert client.post('/api/collection',data=data,files=upload()).status_code==422
    assert client.post('/api/collection',data=fields(),files=upload(),headers={'Origin':'https://example.com'}).status_code==403
    assert list(tmp_path.iterdir())==[]
