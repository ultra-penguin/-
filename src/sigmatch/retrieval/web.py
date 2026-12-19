"""Local upload routes for automatic retrieval; share M04-A's lazy matcher pool."""
import json
import os
from pathlib import Path
from time import perf_counter
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool
from sigmatch.similarity.web import enabled, _matchers
from .candidates import SearchLimits

router = APIRouter()


@router.get('/retrieval')
def page():
    if not enabled():
        raise HTTPException(404,'유사 서명 검색이 비활성화되어 있습니다.')
    return FileResponse(Path(__file__).parents[1]/'web/static/retrieval.html')


def infer(reference_raw,target_raw,model,edit,limits):
    from sigmatch.web.app import decode, edit_reference, png, _lock
    from sigmatch.similarity.engine import SimilarityMatcher
    from sigmatch.similarity.preprocess import prepare
    from .pipeline import search
    started = perf_counter()
    reference,target = decode(reference_raw),decode(target_raw)
    reference = edit_reference(reference,edit)
    if min(target.shape[:2])<16:
        raise HTTPException(422,'대상 사진은 각 변이 16px 이상이어야 합니다.')
    if not _lock.acquire(blocking=False):
        raise HTTPException(429,'다른 추론이 진행 중입니다. 완료 후 다시 검색하세요.')
    try:
        cold = model not in _matchers
        if cold:
            try:
                if model.startswith('hybrid-'):
                    from .hybrid import HybridMatcher
                    _matchers[model] = HybridMatcher(model.split('-',1)[1])
                else:
                    _matchers[model] = SimilarityMatcher(model,os.environ.get('SIGMATCH_SIMILARITY_CONFIG'))
            except (ImportError,OSError,ValueError,RuntimeError) as exc:
                raise HTTPException(503,'선택 모델의 로컬 가중치·설정·설치 상태를 확인하세요.') from exc
        matcher = _matchers[model]
        registration = perf_counter()
        registered,hit = matcher.register(reference)
        registration_ms = (perf_counter()-registration)*1000
        result = (matcher.search(registered,target,limits) if model.startswith('hybrid-')
                  else search(matcher,registered,target,limits))
        # Bounded previews for every evaluated proposal, including debug-only rejected regions.
        previews = {}
        for candidate in result['candidates']:
            x,y,w,h = candidate['bbox']
            previews[str(candidate['id'])] = png(prepare(target[y:y+h,x:x+w],matcher.config['preprocessing']).canvas)
        result.update(images=dict(reference=png(prepare(reference,matcher.config['preprocessing']).canvas),candidates=previews),
                      reference_edit=edit,cache_hit=hit,registration_ms=registration_ms,
                      initialization_ms=matcher.initialization_ms if cold else 0,
                      request_ms=(perf_counter()-started)*1000)
        return result
    finally:
        _lock.release()


@router.post('/api/similarity/search')
async def retrieve(request: Request):
    from sigmatch.web.app import MAX_BODY, MAX_FILE
    if not enabled():
        raise HTTPException(404,'유사 서명 검색이 비활성화되어 있습니다.')
    if request.headers.get('content-type','').split(';')[0]!='multipart/form-data':
        raise HTTPException(415,'multipart/form-data가 필요합니다.')
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body)>MAX_BODY:
            raise HTTPException(413,'요청 크기가 제한을 초과했습니다.')
    async def receive():
        return dict(type='http.request',body=bytes(body),more_body=False)
    parsed = Request(request.scope,receive)
    async with parsed.form(max_files=2,max_fields=3,max_part_size=MAX_FILE) as form:
        required = {'reference','target','model','reference_edit'}
        if not required <= set(form) or set(form)-required-{'limits'} or len(form.multi_items())!=len(form):
            raise HTTPException(422,'reference, target, model, reference_edit와 선택적인 limits를 각각 한 번 지정하세요.')
        model = form['model']
        if model not in ('classical','signet','dinov2','metric','enhanced','hybrid-enhanced','hybrid-classical'):
            raise HTTPException(422,'지원하지 않는 모델입니다.')
        try:
            edit = json.loads(form['reference_edit'])
            settings = json.loads(form.get('limits','{}'))
            if not isinstance(settings,dict):
                raise ValueError()
            limits = SearchLimits(**settings)
        except (ValueError,TypeError):
            raise HTTPException(422,'기준 ROI 또는 검색 제한 JSON이 올바르지 않습니다.')
        raws = []
        for key in ('reference','target'):
            if not hasattr(form[key],'read'):
                raise HTTPException(422,'이미지 파일이 필요합니다.')
            raws.append(await form[key].read(MAX_FILE+1))
    return await run_in_threadpool(infer,*raws,model,edit,limits)
