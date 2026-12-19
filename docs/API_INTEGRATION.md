# API 통합 명세 — 인계 v1

기본 URL `http://127.0.0.1:8010`. 인증 없는 로컬 데모 API다. 경로 버전 접두사는 없고 응답의 `schema_version`으로 형식을 구분한다. `/docs`와 `/redoc`은 비활성화되어 있다. `/openapi.json`은 존재하지만 수동 multipart 파싱으로 요청 필드가 충분히 표현되지 않으므로 이 문서를 요청 명세로 사용한다.

## 공통 입력·판정

POST 추론은 `multipart/form-data`이며 같은 필드를 중복해서 보내면 안 된다. `reference`, `target`은 JPEG·PNG·WebP 파일이다. 각각 0보다 크고 15 MiB 이하, 24 MP 이하, 한 변 12,000px 이하이며 전체 본문은 `30 MiB + 64 KiB` 이하다. ROI는 다음 JSON을 **문자열 form 필드**로 전달한다.

```json
{"x":0,"y":0,"width":480,"height":200,"rotation":0}
```

ROI 값은 모두 정수(bool·실수 불가), `x,y>=0`, `width,height>=16`, 원본 범위 안이어야 한다. `rotation`은 시계방향 0/90/180/270이다. ROI 좌표는 EXIF 방향이 적용된 디코딩 이미지 기준이다. Exact의 선택적 `reference_edit`만 생략 가능하다. 두 Similarity 요청에서는 ROI를 반드시 지정한다.

HTTP 200은 요청 처리 성공이다. 일치 판정을 의미하지 않으며 `decision`을 읽어야 한다. `UNCERTAIN`은 검토/재입력 대상으로 처리한다. 점수는 확률이 아니며 모델별로 척도가 다르다. null 점수를 0이나 자동 불일치로 변환하지 않는다.

## 상태·캐시

| 메서드·경로 | 응답 |
|---|---|
| `GET /api/health` | `status`, `default_backend=sift`, `loaded_backends`, `busy`, 업로드 `limits` |
| `GET /api/similarity/health` | `enabled`, `loaded_models`, `models`, `external_inference=false`, 연구 모델 안내 |
| `DELETE /api/similarity/cache` | `{"cleared":true}`. 비교·검색용 등록 특징 캐시를 비움. 모델을 unload하지 않음 |

health는 lazy 상태 조회이며 모델 파일 존재·해시·선택 모델의 추론 성공을 보증하지 않는다. Similarity health의 `models`는 직접 비교 목록이며 검색 전용 Hybrid는 포함하지 않는다. 캐시 키는 이미지·편집 후 픽셀·모델·설정에 종속된다. 등록 ID만 받아 재사용하는 HTTP API는 없으므로 매 요청 파일을 전송한다.

## Exact: `POST /api/match`

| 필드 | 필수 | 값 |
|---|---|---|
| `reference`, `target` | 예 | 기준 파일, 대상 전체 이미지 파일 |
| `backend` | 아니요 | `sift`(기본), `sift-lightglue` |
| `reference_edit` | 아니요 | 기준 ROI JSON 문자열; 생략하면 기준 전체 |

```sh
curl --fail-with-body http://127.0.0.1:8010/api/match \
  -F 'reference=@reference.png' -F 'target=@document.jpg' \
  -F 'backend=sift' \
  -F 'reference_edit={"x":0,"y":0,"width":480,"height":200,"rotation":0}'
```

응답 최상위 `schema_version="m03-c/1"`, `result`, `config`, `images`, `inputs`, `reference_edit`, `effective_reference_size=[width,height]`, `executed_at`(UTC), `coordinate_system`, `request_ms`가 있다.

| `result` 필드 | 형식·해석 |
|---|---|
| `schema_version` | 정수 `2` |
| `decision`, `matched` | `MATCH`/`NO_MATCH`/`UNCERTAIN`; `matched`는 MATCH에서만 true |
| `polygon` | MATCH에서만 대상 원본 좌표의 4개 `[x,y]`. 거부 시 null |
| `bbox_xyxy` | MATCH에서만 `[xmin,ymin,xmax,ymax]`. 거부 시 null |
| `candidate_polygon`, `homography` | 진단용 후보·3×3 변환 또는 null. 승인 좌표로 사용하지 않음 |
| `metrics` | 특징점·대응점·inlier·획 일치·기하 지표. 실패 단계에 따라 키가 생략됨 |
| `rejection_reasons`, `decision_reasons` | 사유 문자열 배열 |
| `rotation_attempts`, `reference_rotation_degrees` | 내부 회전 재시도와 선택 방향 |
| `timings_ms`, `backend`, `score_semantics` | 세부 시간·백엔드·점수 의미 |

`images`는 `reference`, `target`, `candidate`, `aligned_reference`, `aligned_candidate`, `stroke_difference`의 PNG data URL 또는 null이다. `inputs`는 원본 파일별 SHA-256·바이트·방향 보정 후 너비·높이다. HTTP 응답에는 시각화가 포함되며 이를 끄는 매개변수는 없다. 기준 ROI 회전·잘림을 적용해도 결과 위치는 대상 전체 이미지 좌표다. Exact는 가장 좋은 단일 후보를 반환하며 모든 중복 인스턴스 열거 기능은 아니다.

## 직접 비교: `POST /api/similarity/compare`

필수 필드는 정확히 `reference`, `target`, `model`, `edits` 네 개다. `model`은 `classical`, `signet`, `dinov2`, `metric`, `enhanced`. `edits`는 `reference`와 `target` ROI를 담은 JSON 문자열이다.

```sh
curl --fail-with-body http://127.0.0.1:8010/api/similarity/compare \
  -F 'reference=@reference.png' -F 'target=@candidate.png' -F 'model=classical' \
  -F 'edits={"reference":{"x":0,"y":0,"width":480,"height":200,"rotation":0},"target":{"x":0,"y":0,"width":480,"height":200,"rotation":0}}'
```

응답은 최상위 `schema_version="m04-a/1"`, `decision=SIMILAR|NOT_SIMILAR|UNCERTAIN`, `similarity=number|null`, `model`, `model_identity`, `config_identity`, `thresholds`, `reasons`, `metrics`, `reference_quality`, `candidate_quality`, `preprocessing`, `selected_reference`, `reference_count`, `aggregation`, 캐시·시간·메모리 지표, `images.reference/target`, `edits`다. `selected_reference`는 서버 등록 특징의 해시이며 작성자 ID가 아니다. 위치 검출 결과는 없다.

`similarity >= thresholds.similar_min`이면 SIMILAR, `<= not_similar_max`이면 NOT_SIMILAR, 사이·잉크 부족은 UNCERTAIN이다. 모델 가중치가 없어도 Classical은 동작한다. Hybrid는 이 직접 비교 API에서 지원하지 않는다.

## 자동 검색: `POST /api/similarity/search`

| 필드 | 필수 | 값 |
|---|---|---|
| `reference`, `target` | 예 | 기준 파일, 대상 전체 문서/사진 |
| `model` | 예 | 직접 비교의 5개 모델 + `hybrid-enhanced`, `hybrid-classical` |
| `reference_edit` | 예 | 기준 ROI JSON 문자열 |
| `limits` | 아니요 | 아래 제한 JSON 문자열. 생략 시 기본값 |

| 제한 키 | 기본 | 허용 정수 범위 |
|---|---:|---:|
| `max_side` | 1800 | 256–2400 |
| `max_components` | 6000 | 100–12000 |
| `max_candidates` | 96 | 1–256 |
| `max_match_ms` | 5000 | 1–30000 |

```sh
curl --fail-with-body http://127.0.0.1:8010/api/similarity/search \
  -F 'reference=@reference.png' -F 'target=@document.jpg' -F 'model=classical' \
  -F 'reference_edit={"x":0,"y":0,"width":480,"height":200,"rotation":0}' \
  -F 'limits={"max_candidates":96,"max_match_ms":5000}'
```

`schema_version="m04-b/1"`이며 판정과 좌표는 아래와 같다.

| 응답 필드 | 해석 |
|---|---|
| `decision` | SIMILAR/NOT_SIMILAR/UNCERTAIN. 확정 후보가 있으면 불완전 검색이어도 SIMILAR일 수 있음 |
| `complete`, `reasons` | 생성·비교 제한/오류 여부. 전체 사진을 빠짐없이 탐색했다는 보증이 아님 |
| `candidate_generation` | 원래 생성된 후보, 생성 개수·시간·누락 개수·사유 |
| `candidates` | 검사된 후보 목록. `id`, `bbox=[x,y,width,height]`, `similarity`, `decision`, 추론 지표 포함 |
| `detections` | SIMILAR·UNCERTAIN 후보에 점수 순 NMS(IoU 0.35)를 적용한 결과 |
| `suppressed` | 중복 억제 관계 `{"id":후보,"by":선택후보}` |
| `failures`, `unprocessed_count`, `evaluated_count` | 오류 후보·미처리 개수·평가 개수 |
| `target_size`, `coordinate_system` | 대상 EXIF 보정 후 `[width,height]`, 원본 픽셀 좌표 |
| `model_identity`, `config_identity`, `thresholds`, `limits` | 재현용 모델·정책·리소스 제한 |
| `search_ms`, `matching_ms`, `registration_ms`, `initialization_ms`, `request_ms` | 검색·비교·등록·최초 로딩·전체 요청 시간 |
| `cache_hit`, `images`, `reference_edit`, `coverage_note`, `score_semantics` | 캐시·미리보기·입력 ROI·한계·점수 의미 |

`images.reference`와 `images.candidates[문자열 id]`는 정규화 PNG data URL이다. 생성되지 않거나 미처리된 영역에는 이미지·판정이 없을 수 있다. 시간 예산은 후보/배치 사이에 확인하므로 진행 중인 추론만큼 초과할 수 있고 초기 모델 로딩·등록·미리보기 시간은 전체 요청에 별도로 더해진다. 클라이언트 제한 시간을 `max_match_ms`와 같게 잡지 않는다.

Hybrid는 R1 고득점 Top-10만 재평가한다. `top_k`(결합 점수 순), `confirmed_candidates`, `review_candidates`, `reranked_count`가 추가된다. 각 후보에 `retrieval_rank`(R1 원순위), `r1_similarity`, `reviewer_similarity`, `normalized_r1`, `normalized_reviewer`, `review_status`가 추가된다. 정규화 점수는 검증 음성의 strict ECDF이며 결합 점수는 두 백분위의 최솟값이다.

- `confirmed_by_policy`: 정책상 SIMILAR. 검수된 형태 확정·진위 보증이 아님.
- `needs_review`: UNCERTAIN 또는 재평가 누락. 자동 확정하지 않음.
- `rejected`: 재평가 점수로 NOT_SIMILAR.
- `outside_top_k`: 자동 일치 대상 밖. 호환상 `decision=NOT_SIMILAR`, `similarity=null`이어도 형태 불일치 판단으로 해석하지 않음.

자동 처리에는 `detections`의 SIMILAR만 사용하고, 처리 누락·검토 필요 후보를 별도 표시한다. Top-K의 중복 후보는 NMS로 억제되어 `detections`에 없을 수 있다. 일반 단일 모델은 `top_k` 필드가 없고 `candidates`가 점수 순이다. R1 단독의 API 이름 `r1`/`transfer`는 지원하지 않는다.

## 오류와 호출측 처리

| HTTP | 상황·처리 |
|---|---|
| 400 | 허용되지 않은 Host, multipart 파서 오류 등. 요청 형식 확인 |
| 403 | 다른 Origin. 브라우저는 동일 출처 프록시 사용 |
| 404 | Similarity 기능 비활성 또는 없는 경로 |
| 413 | 빈/과대 파일, 본문·해상도 제한 초과 |
| 415 | multipart 아님, 미지원/손상 이미지 |
| 422 | 필수/중복/추가 필드·모델·ROI·limits 오류 |
| 429 | 다른 추론/캐시 조작 진행 중. 직렬화·제한된 backoff 재시도 |
| 503 | 선택 모델 초기화 실패/가중치 누락·해시 불일치; Exact LightGlue 로딩·추론 실패 |
| 500 | 예기치 않은 서버 오류. 서버 로그 조사; 자동 일치로 처리하지 않음 |

일반 오류 JSON은 `{"detail":"설명"}`이다. 예기치 않은 500은 JSON이 아닐 수도 있으므로 Content-Type 확인 후 파싱한다. 가중치 누락 시 다른 모델로 자동 대체하지 않는다. 성공 응답에는 가변 키·null이 있으므로 느슨한 객체 파싱 후 필수 필드와 enum을 검증한다. `inference_ms`는 Hybrid 후보에서 R1 단계 시간이며 재평가까지 포함한 후보별 시간으로 해석하지 않는다.

### Python 호출 예시

```python
import json
from pathlib import Path
import httpx

with httpx.Client(base_url="http://127.0.0.1:8010", timeout=120) as client:
    response = client.post(
        "/api/similarity/search",
        files={
            "reference": ("reference.png", Path("reference.png").read_bytes(), "image/png"),
            "target": ("document.jpg", Path("document.jpg").read_bytes(), "image/jpeg"),
        },
        data={"model": "classical", "reference_edit": json.dumps(
            {"x": 0, "y": 0, "width": 480, "height": 200, "rotation": 0})},
    )
    response.raise_for_status()
    result = response.json()
    accepted = [c for c in result["detections"] if c["decision"] == "SIMILAR"]
    review = [c for c in result["detections"] if c["decision"] == "UNCERTAIN"]
    incomplete = not result["complete"]
```

예시 ROI 크기는 실제 기준 파일에 맞게 바꾼다. 데이터 URI가 포함된 응답이나 입력 파일을 로그·오류 추적 서비스에 그대로 남기지 않는다. 기능 확인용 샘플은 `scripts/handoff_smoke.py`가 메모리에서 생성한다.
