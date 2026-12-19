"""Explicit local research opt-in. Separate from inference uploads."""
import hashlib
import json
import os
import re
import secrets
import shutil
from datetime import datetime, timezone
from pathlib import Path

import cv2
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

router = APIRouter()
POLICY = 'm04-d-v1'


def store():
    return Path(os.environ.get('SIGMATCH_COLLECTION_DIR', 'data/m04_d/consented'))


@router.get('/collection')
def page():
    return FileResponse(Path(__file__).parent/'static/collection.html')


@router.post('/api/collection')
async def collect(request: Request):
    from .app import decode, MAX_BODY, MAX_FILE
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > MAX_BODY:
            raise HTTPException(413, '요청이 너무 큽니다.')
    async def receive():
        return {'type':'http.request', 'body':bytes(body), 'more_body':False}
    parsed = Request(request.scope, receive)
    async with parsed.form(max_files=1, max_fields=10, max_part_size=MAX_FILE) as form:
        fields = {'image','consent','policy','writer_id','shape_id','source_id','capture','label','bbox'}
        if set(form) != fields or len(form.multi_items()) != len(fields):
            raise HTTPException(422, '필수 입력을 각각 한 번 지정하세요.')
        if form['consent'] != 'yes' or form['policy'] != POLICY:
            raise HTTPException(422, '현재 안내에 대한 명시적 동의가 필요합니다.')
        for field in ('writer_id','shape_id','source_id'):
            if not isinstance(form[field], str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', form[field]):
                raise HTTPException(422, '식별자는 영문·숫자·밑줄·하이픈 1–80자로 입력하세요.')
        if form['capture'] not in ('real_photo','scan') or form['label'] not in ('signature','partial_signature','handwriting','no_signature'):
            raise HTTPException(422, '촬영 방식 또는 라벨이 잘못되었습니다.')
        upload = form['image']
        if not hasattr(upload, 'read'):
            raise HTTPException(422, '이미지가 필요합니다.')
        image = decode(await upload.read(MAX_FILE+1))
        try:
            bbox = json.loads(form['bbox'])
            if not isinstance(bbox,list) or len(bbox)!=4 or any(type(v) is not int for v in bbox):
                raise ValueError()
            x,y,w,h = bbox
            if min(x,y)<0 or min(w,h)<=0 or x+w>image.shape[1] or y+h>image.shape[0]:
                raise ValueError()
        except (ValueError, TypeError):
            raise HTTPException(422, '영역은 이미지 안의 [x,y,width,height] 정수여야 합니다.')
        sample_id = secrets.token_hex(16)
        token = secrets.token_urlsafe(32)
        record = {k:form[k] for k in ('writer_id','shape_id','source_id','capture','label')}
        record.update(id=sample_id, bbox=bbox, review_status='pending', policy=POLICY,
                      consent=True, created_at=datetime.now(timezone.utc).isoformat(),
                      withdrawal_sha256=hashlib.sha256(token.encode()).hexdigest(),
                      purpose='local signature shape research; no identity verification',
                      retention='until withdrawal or research completion; delete before sharing')
        directory = store()/sample_id
        directory.mkdir(parents=True, mode=0o700)
        try:
            ok, encoded = cv2.imencode('.png', image)
            if not ok:
                raise ValueError('encoding failed')
            raw = encoded.tobytes()
            record['sha256'] = hashlib.sha256(raw).hexdigest()
            (directory/'image.png').write_bytes(raw)
            (directory/'record.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
        except Exception:
            shutil.rmtree(directory)
            raise
    return {'id':sample_id,'withdrawal_token':token,'review_status':'pending'}


@router.delete('/api/collection/{sample_id}')
def withdraw(sample_id: str, request: Request):
    if not re.fullmatch(r'[a-f0-9]{32}', sample_id):
        raise HTTPException(404, '자료가 없습니다.')
    path = store()/sample_id
    if not (path/'record.json').is_file():
        raise HTTPException(404, '자료가 없습니다.')
    token = request.headers.get('X-Withdrawal-Token','')
    record = json.loads((path/'record.json').read_text())
    if not secrets.compare_digest(hashlib.sha256(token.encode()).hexdigest(),record['withdrawal_sha256']):
        raise HTTPException(403, '철회 토큰이 일치하지 않습니다.')
    shutil.rmtree(path)
    return {'deleted':True}
