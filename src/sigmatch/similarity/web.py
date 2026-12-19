"""Manual two-region comparison routes; independent from the Exact API."""
import json
import os
from pathlib import Path
from time import perf_counter
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

router = APIRouter()
_matchers = {}


def enabled():
    return os.environ.get('SIGMATCH_SIMILARITY_ENABLED', '1') == '1'


@router.get('/similarity')
def page():
    if not enabled():
        raise HTTPException(404, '유사도 비교가 비활성화되어 있습니다.')
    return FileResponse(Path(__file__).parents[1]/'web/static/similarity.html')


@router.get('/api/similarity/health')
def health():
    return dict(enabled=enabled(), loaded_models=list(_matchers) if enabled() else [],
                models=['classical','signet','dinov2','metric','enhanced'], external_inference=False,
                research_model='enhanced: 작성자 약지도 연구용; 시각적 형태 정답·신원·진위 보장 없음')


def infer(reference_raw, target_raw, model, edits):
    from sigmatch.web.app import decode, edit_reference, _lock, png
    from .engine import SimilarityMatcher
    from .preprocess import prepare
    start = perf_counter()
    reference, candidate = decode(reference_raw), decode(target_raw)
    reference = edit_reference(reference, edits['reference'])
    candidate = edit_reference(candidate, edits['target'])
    if not _lock.acquire(blocking=False):
        raise HTTPException(429, '다른 추론이 진행 중입니다. 완료 후 다시 비교하세요.')
    try:
        cold = model not in _matchers
        if cold:
            try:
                _matchers[model] = SimilarityMatcher(model, os.environ.get('SIGMATCH_SIMILARITY_CONFIG'))
            except (ImportError, OSError, ValueError, RuntimeError) as exc:
                raise HTTPException(503, '모델을 준비하지 못했습니다. 서버의 가중치·설정·설치 상태를 확인하세요.') from exc
        matcher = _matchers[model]
        registration = perf_counter()
        registered, hit = matcher.register(reference)
        registration_ms = (perf_counter()-registration)*1000
        result = matcher.compare(registered, candidate)
        result.update(cache_hit=hit, registration_ms=registration_ms,
                      initialization_ms=matcher.initialization_ms if cold else 0)
        result['images'] = dict(reference=png(prepare(reference, matcher.config['preprocessing']).canvas),
                                target=png(prepare(candidate, matcher.config['preprocessing']).canvas))
        result['edits'] = edits
        result['request_ms'] = (perf_counter()-start)*1000
        return result
    finally:
        _lock.release()


@router.post('/api/similarity/compare')
async def compare(request: Request):
    from sigmatch.web.app import MAX_BODY, MAX_FILE
    if not enabled():
        raise HTTPException(404, '유사도 비교가 비활성화되어 있습니다.')
    if request.headers.get('content-type','').split(';')[0] != 'multipart/form-data':
        raise HTTPException(415, 'multipart/form-data가 필요합니다.')
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > MAX_BODY:
            raise HTTPException(413, '요청 크기가 제한을 초과했습니다.')
    async def receive():
        return dict(type='http.request',body=bytes(body),more_body=False)
    parsed = Request(request.scope, receive)
    async with parsed.form(max_files=2,max_fields=2,max_part_size=MAX_FILE) as form:
        if set(form) != {'reference','target','model','edits'} or len(form.multi_items()) != 4:
            raise HTTPException(422, 'reference, target, model, edits를 각각 한 번 지정하세요.')
        model = form['model']
        if model not in ('classical','signet','dinov2','metric','enhanced'):
            raise HTTPException(422, '지원하지 않는 모델입니다.')
        try:
            edits = json.loads(form['edits'])
            if not isinstance(edits,dict) or set(edits) != {'reference','target'}:
                raise ValueError()
        except (ValueError,TypeError):
            raise HTTPException(422, '두 이미지의 선택 영역 JSON이 필요합니다.')
        raws=[]
        for key in ('reference','target'):
            if not hasattr(form[key],'read'):
                raise HTTPException(422, '이미지 파일이 필요합니다.')
            raws.append(await form[key].read(MAX_FILE+1))
    return await run_in_threadpool(infer,*raws,model,edits)


@router.delete('/api/similarity/cache')
def clear():
    from sigmatch.web.app import _lock
    if not enabled():
        raise HTTPException(404, '유사도 비교가 비활성화되어 있습니다.')
    if not _lock.acquire(blocking=False):
        raise HTTPException(429, '추론 완료 후 다시 시도하세요.')
    try:
        for matcher in _matchers.values():
            matcher.clear_cache()
    finally:
        _lock.release()
    return dict(cleared=True)
