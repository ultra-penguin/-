"""Local bounded uploads with explicit reference ROI editing."""
import argparse
import base64
from datetime import datetime, timezone
import hashlib
import io
import json
import logging
from pathlib import Path
from threading import Lock
from time import perf_counter

import cv2
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from sigmatch.core.config import Config
from sigmatch.core.image import prepare
from sigmatch.core.pipeline import Matcher
from sigmatch.verification.strokes import compare

STATIC = Path(__file__).parent / "static"
MAX_FILE = 15 * 1024 * 1024
MAX_BODY = 2 * MAX_FILE + 64 * 1024
MAX_PIXELS = 24_000_000
MAX_SIDE = 12000
CONFIG = Config()
app = FastAPI(title="Signature Matching · M03-C", docs_url=None, redoc_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "[::1]", "testserver"])
_lock = Lock()  # OpenCV RNG and Matcher instances are sequential, including visualization.
_matchers = {}


@app.middleware("http")
async def local_requests(request, call_next):
    origin = request.headers.get("origin")
    if origin and origin != f"{request.url.scheme}://{request.headers.get('host')}":
        return JSONResponse({"detail": "다른 출처의 요청은 허용하지 않습니다."}, status_code=403)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' data: blob:; script-src 'self'; style-src 'self'; object-src 'none'; frame-ancestors 'none'"
    return response


def png(image):
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def decode(raw):
    if not raw or len(raw) > MAX_FILE:
        raise HTTPException(413, "각 이미지는 비어 있지 않은 15 MiB 이하 파일이어야 합니다.")
    try:
        with Image.open(io.BytesIO(raw)) as header:
            w, h = header.size
            if w * h > MAX_PIXELS or max(w, h) > MAX_SIDE:
                raise HTTPException(413, "이미지는 24 MP, 한 변 12,000 px 이하여야 합니다.")
            if header.format not in {"JPEG", "PNG", "WEBP"}:
                raise HTTPException(415, "JPEG, PNG, WebP 이미지를 사용하세요.")
            header.verify()
        # Identical to CLI load_image: IMREAD_COLOR applies EXIF orientation.
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("decode failed")
        return image
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError, cv2.error) as exc:
        raise HTTPException(415, "이미지를 읽을 수 없습니다. 정상 JPEG, PNG, WebP 파일로 교체하세요.") from exc


def visuals(reference, target, registered, result):
    output = dict(reference=png(reference), target=png(target), candidate=None,
                  aligned_reference=None, aligned_candidate=None, stroke_difference=None)
    quad = result["candidate_polygon"]
    if quad is not None:
        points = np.asarray(quad)
        lo = np.maximum(np.floor(points.min(0)), 0).astype(int)
        hi = np.minimum(np.ceil(points.max(0)) + 1, target.shape[1::-1]).astype(int)
        if (hi > lo).all():
            output["candidate"] = png(target[lo[1]:hi[1], lo[0]:hi[0]])
    # The core skips stroke comparison for invalid geometry; the demo does too.
    if "stroke_f1" in result["metrics"]:
        gray, transform = prepare(target, CONFIG.max_image_side)
        H = transform @ np.asarray(result["homography"]) @ np.linalg.inv(registered.transform)
        comparison_reference = registered.gray
        k = result.get("reference_rotation_degrees", 0) // 90
        if k:
            h, w = comparison_reference.shape
            rotations = {1: [[0,1,0],[-1,0,w-1],[0,0,1]],
                         2: [[-1,0,w-1],[0,-1,h-1],[0,0,1]],
                         3: [[0,-1,h-1],[1,0,0],[0,0,1]]}
            rotation = np.asarray(rotations[k], dtype=float)
            comparison_reference = np.ascontiguousarray(np.rot90(comparison_reference, k))
            H = H @ np.linalg.inv(rotation)
        _, _, layers = compare(comparison_reference, gray, H, CONFIG.verification)
        diff = np.full((*comparison_reference.shape, 3), 255, np.uint8)
        diff[layers["reference_mask"] | layers["target_mask"]] = (85, 85, 85)
        diff[layers["missing"]] = (50, 75, 210)  # red = missing
        diff[layers["extra"]] = (205, 110, 15)  # blue = extra
        output.update(aligned_reference=png(comparison_reference), aligned_candidate=png(layers["aligned"]),
                      stroke_difference=png(diff))
    return output


def edit_reference(image, edit):
    h, w = image.shape[:2]
    if not isinstance(edit, dict) or set(edit) != {'x', 'y', 'width', 'height', 'rotation'}:
        raise HTTPException(422, "ROI 형식이 올바르지 않습니다.")
    if any(type(v) is not int for v in edit.values()):
        raise HTTPException(422, "ROI는 정수 픽셀 좌표여야 합니다.")
    x, y, rw, rh, rotation = (edit[k] for k in ('x','y','width','height','rotation'))
    if x < 0 or y < 0 or rw < 16 or rh < 16 or x+rw > w or y+rh > h or rotation not in (0,90,180,270):
        raise HTTPException(422, "원본 내부의 16px 이상 ROI와 90도 단위 회전을 지정하세요.")
    return np.ascontiguousarray(np.rot90(image[y:y+rh, x:x+rw], -rotation//90))


def infer(reference_raw, target_raw, backend, edit=None):
    started = perf_counter()
    reference, target = decode(reference_raw), decode(target_raw)
    original_reference = reference
    if edit is not None:
        reference = edit_reference(reference, edit)
    if not _lock.acquire(blocking=False):
        raise HTTPException(429, "다른 추론이 진행 중입니다. 완료 후 다시 검색하세요.")
    try:
        try:
            if backend not in _matchers:
                _matchers[backend] = Matcher(backend, CONFIG)
            matcher = _matchers[backend]
            registered = matcher.register(reference)
            result = matcher.match(registered, target)
            images = visuals(reference, target, registered, result)
        except Exception as exc:
            logging.getLogger(__name__).exception("Local signature inference failed")
            detail = ("선택 모델을 불러오지 못했거나 추론에 실패했습니다. SIFT로 재시도하거나 서버 로그를 확인하세요."
                      if backend == "sift-lightglue" else "추론에 실패했습니다. 이미지를 교체하고 서버 로그를 확인하세요.")
            raise HTTPException(503 if backend == "sift-lightglue" else 500, detail) from exc
    finally:
        _lock.release()
    def metadata(raw, image):
        return dict(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw), width=image.shape[1], height=image.shape[0])
    return dict(schema_version="m03-c/1", reference_edit=edit,
                effective_reference_size=list(reference.shape[1::-1]), executed_at=datetime.now(timezone.utc).isoformat(),
                result=result, config=CONFIG.to_dict(), images=images,
                inputs=dict(reference=metadata(reference_raw, original_reference), target=metadata(target_raw, target)),
                coordinate_system="EXIF-oriented decoded original pixels; x right, y down",
                request_ms=(perf_counter() - started) * 1000)


@app.post("/api/match")
async def match(request: Request):
    if request.headers.get("content-type", "").split(";")[0] != "multipart/form-data":
        raise HTTPException(415, "multipart/form-data로 reference와 target 이미지를 전송하세요.")
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > MAX_BODY:
            raise HTTPException(413, "전체 요청은 30 MiB + 64 KiB 이하여야 합니다.")
    async def receive():
        return {"type": "http.request", "body": bytes(body), "more_body": False}
    parsed = Request(request.scope, receive)
    async with parsed.form(max_files=2, max_fields=2, max_part_size=MAX_FILE) as form:
        if not {"reference", "target"} <= set(form) or set(form) - {"reference", "target", "backend", "reference_edit"} or len(form.multi_items()) != len(form):
            raise HTTPException(422, "reference, target 및 선택적인 backend, reference_edit를 각각 한 번 지정하세요.")
        edit = None
        if 'reference_edit' in form:
            try:
                edit = json.loads(form['reference_edit'])
                if edit is None:
                    raise ValueError()
            except (ValueError, TypeError):
                raise HTTPException(422, "reference_edit JSON이 올바르지 않습니다.")
        backend = form.get("backend", "sift")
        if backend not in ("sift", "sift-lightglue"):
            raise HTTPException(422, "backend는 sift 또는 sift-lightglue여야 합니다.")
        raws = []
        for key in ("reference", "target"):
            upload = form.get(key)
            if not hasattr(upload, "read"):
                raise HTTPException(422, "reference와 target은 이미지 파일이어야 합니다.")
            raws.append(await upload.read(MAX_FILE + 1))
    return await run_in_threadpool(infer, *raws, backend, edit)


@app.get("/api/health")
def health():
    return dict(status="ok", default_backend="sift", loaded_backends=list(_matchers),
                busy=_lock.locked(), limits=dict(file_bytes=MAX_FILE, pixels=MAX_PIXELS, side=MAX_SIDE),
                optional_backend="sift-lightglue: 선택 시 로드; .[lightglue] 및 공식 가중치 필요")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


from sigmatch.similarity.web import router as similarity_router
app.include_router(similarity_router)
from sigmatch.retrieval.web import router as retrieval_router
app.include_router(retrieval_router)

from sigmatch.web.collection import router as collection_router
app.include_router(collection_router)

app.mount("/static", StaticFiles(directory=STATIC), name="static")


def main():
    parser = argparse.ArgumentParser(description="로컬 서명 분석 웹 데모")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    import uvicorn
    uvicorn.run("sigmatch.web.app:app", host="127.0.0.1", port=args.port, workers=1)


if __name__ == "__main__":
    main()
