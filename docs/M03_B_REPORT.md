# M03-B — 로컬 서명 매칭 웹 데모

## 구현 및 실행

승인된 `9bbe1fb`에서 독립 Worktree의 브랜치 `emdash/m03-b-web-demo`로 시작했다. M03-C 및 모델·임계값 개선은 수행하지 않았다.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e '.[web]'
sigmatch-web --port 8000
```

접속: **http://127.0.0.1:8000** (`http://localhost:8000`도 가능).
프론트엔드는 별도 빌드나 Node 서버 없이 FastAPI가 제공한다. 실행 명령은 항상 `127.0.0.1`에 단일 worker로 바인딩하며 Host와 Origin도 로컬 동일 출처로 제한한다.

선택 모델은 `pip install -e '.[web,lightglue]'` 설치 후 UI에서 SIFT + LightGlue를 선택한다. 선택한 모델의 첫 추론에서만 기존 Core가 모델을 로드한다. 공식 가중치가 로컬에 없으면 기존 Core의 다운로드가 발생할 수 있다. 이미지가 외부로 전송되지는 않는다. 설치·가중치 로드 실패는 503과 복구 안내로 표시한다. 이번 기본 동작 검증은 SIFT로 수행했으며 LightGlue 추론은 실행하지 않았다.

## 구성과 동일성

- `src/sigmatch/web/app.py`: 입력 제한, 디코딩, FastAPI, 순차 추론, 시각화.
- `src/sigmatch/web/static/`: HTML/CSS/JavaScript 한 화면. 파일·결과는 페이지 메모리에만 유지한다.
- CLI와 같은 `Matcher(backend, Config())`, `register`, `match`를 호출한다. 설정은 `configs/sift.json` 및 M03-A lock의 설정과 같다.
- 기존 Core, 검증 정책, 설정 파일, CLI, 평가 코드, 기존 lock 파일을 변경하지 않았다. `check_lock()` 통과.
- OpenCV RNG와 Matcher의 순차 실행 요구를 지키기 위해 추론 및 시각화를 전역 Lock으로 보호한다. 동시 추론은 429로 응답한다. 모델 인스턴스만 서버 메모리에 재사용하며 이미지·기준 특징은 서버에 캐시하지 않는다.
- 원본 좌표의 homography를 Core 전처리 좌표로 변환하여 기존 `strokes.compare`를 호출한다. 이 호출은 시각화만 생성하며 Core 판정에 영향을 주지 않는다.

## API

### `POST /api/match`

`multipart/form-data`: 필수 파일 `reference`, `target`; 선택 필드 `backend` (`sift` 기본, `sift-lightglue`). 중복·추가 필드와 잘못된 백엔드는 거부한다.

```bash
curl -s http://127.0.0.1:8000/api/match \
  -F reference=@data/m02_r1/holdout/reference_19301.png \
  -F target=@data/m02_r1/holdout/19301_document.png \
  -F backend=sift
```

응답 `m03-b/1`은 변경하지 않은 Core의 `result`, 실제 설정 `config`, 입력별 원본 바이트 SHA-256·용량·방향 처리 후 크기 `inputs`, PNG data URL 시각화 `images`, 실행 시각 및 `request_ms`를 포함한다. Core의 `result.timings_ms.total`은 Core 추론 시간이며 `request_ms`는 디코딩·등록·모델 초기화(최초 실행)·시각화까지 포함한다. 네트워크 업로드 시간은 포함하지 않는다.

파일당 15 MiB, 전체 multipart 요청은 30 MiB + 64 KiB, 이미지당 24,000,000 pixels 및 한 변 12,000 pixels 제한이다. 요청 스트림을 제한한 뒤 multipart를 파싱하며 Pillow로 형식·크기를 검사한 후 디코딩한다. JPEG/PNG/WebP만 허용하고 파일명·클라이언트 MIME을 신뢰하지 않는다. multipart의 임시 파일은 요청 종료 시 닫힌다. 영구 이미지 파일은 생성하지 않는다.

CLI `load_image`와 동일하게 `cv2.imdecode(..., IMREAD_COLOR)`를 사용하여 EXIF 방향을 처리한다. 서버에서 방향 처리한 원본을 브라우저에 다시 전달하므로 표시·검출 좌표가 일치한다. HEIC 등 지원하지 않는 형식은 변환 후 업로드해야 한다.

오류: 400 잘못된 multipart/Host, 403 다른 Origin, 413 용량·해상도, 415 형식·디코딩, 422 필수 입력·백엔드, 429 동시 추론, 500 추론/시각화 오류, 503 선택 모델 실패. 내부 예외는 서버 로그에 기록하고 UI에는 복구 안내를 표시한다. 오류를 매칭 판정으로 대체하지 않는다.

### `GET /api/health`

서버 상태, 기본 백엔드, 이미 로드한 백엔드, 추론 중 여부, 입력 제한을 제공한다. 이 요청은 모델을 로드하지 않는다. `/api/health`의 `ok`는 선택 모델 설치·가중치 준비 완료를 보장하지 않는다.

## 화면 및 좌표

기준 서명과 검사 사진은 각각 교체할 수 있다. 검사 사진만 제거하는 버튼과 전체 초기화를 제공한다. 입력 교체 시 기존 판정·후보·진단·내보내기 가능 상태를 제거한다. 백엔드 변경 시 재검색이 필요하며 동일 이미지 쌍에서 실행한 백엔드별 결과는 내보내기에 함께 남는다.

SVG의 `viewBox`는 EXIF 방향 처리된 원본의 너비·높이이고, SVG와 표시 이미지는 같은 영역을 점유한다. 엔진이 반환한 `candidate_polygon`만 그린다. 승인 후보는 초록 실선, 거부 후보는 빨강 점선으로 구분한다. `candidate_polygon=null`이면 영역을 그리지 않고 후보가 없다고 표시한다. 후보 확대는 원본 사진에서 후보를 둘러싼 사각형을 사진 경계로 잘라 표시한다. Core가 기하 검증 실패로 획 비교를 건너뛴 경우 정렬·차이 이미지를 생성하지 않는다.

획 차이는 기존 비교 함수가 반환한 누락(빨강), 추가(파랑), 나머지 획(회색) 마스크다. 기존 알고리즘의 허용 오차·배경 잉크 제거 정책을 그대로 적용하므로 색이 없는 영역도 완전한 픽셀 동일성을 뜻하지 않는다. 유사도는 구조 비교 지표이며 진위 확률이 아니다. 상세 진단에는 엔진이 실제 제공한 전체 지표·거부 사유·좌표·소요 시간을 표시한다. 없는 지표를 0으로 만들어 표시하지 않는다.

## 사례 내보내기와 M03-A 연결

사용자가 `결과 JSON 저장`을 누를 때만 브라우저가 `m03-b-capture/1` 파일 다운로드를 요청한다. `expected_decision`은 `MATCH`, `NO_MATCH`, `null`; `positive`는 각각 `true`, `false`, `null`이다. 실제 판정은 `results[backend].result.decision`에 별도로 보관한다. 메모, 각 이미지 원본 해시·파일명·크기, 모델별 지표·좌표·설정·실행 시각·시간을 포함한다. 이미지 data URL 및 이미지 바이트는 내보내지 않는다. 서버에 저장 API나 데이터베이스는 없다.

이 파일은 **수집 기록**이며 M03-A의 평가 준비 완료 Manifest로 가장하지 않는다. 연결 시 다음 매핑을 사용한다.

| 수집 기록 | M03-A 연결 |
| --- | --- |
| `inputs.reference.sha256` | 로컬 기준 원본을 식별하고 `references[].image`, `files_sha256`에 연결 |
| `inputs.target.sha256` | 로컬 검사 원본을 식별하고 `cases[].image`, `files_sha256`에 연결 |
| `expected_decision`, `positive`, `notes` | 해당 `cases[]` 필드에 연결. 정답 미지정은 평가에서 제외 |
| `results[backend].result` | M03-A 결과의 `rows[].result`와 동일한 Core schema 2 |
| `results[backend].config` | 평가 설정·정책 비교 |
| `manifest_mapping.required` | 평가 전 PM이 보완해야 하는 메타데이터 목록 |

PM이 로컬 원본 경로, 기준 ID·identity_group·split, source, 촬영 조건, content_kind 및 실촬영 provenance/기기/시간/세션을 확정해야 한다. Positive의 정답 다각형은 사람이 별도로 지정한다. **엔진 검출 좌표를 정답으로 복사하지 않는다.** 원본 해시는 업로드 파일 바이트 기준이며 좌표는 EXIF 처리 후 디코딩 좌표 기준이다. 작성한 `m03-a/1` Manifest를 기존 `sigmatch-real-world seal/validate/run` 흐름으로 검증한다. 실촬영 성능 수치는 PM 평가 전까지 보고하지 않는다.

## 검증 결과

```bash
pip install -e '.[web,web-test,test]'
python -m pytest -q
# 브라우저 검증은 선택 도구 설치 후, 위 서버가 실행 중일 때:
pip install playwright
playwright install chromium
python scripts/m03_b_browser_smoke.py
```

자동 테스트: **53 passed**, 4.14초. Starlette에서 TestClient의 httpx 사용에 대한 deprecation 경고 1건이 있으며 실패는 없다. `pip check` 통과.

| 기존 합성 입력 | 실제 웹 판정 | CLI 비교 |
| --- | --- | --- |
| reference_19301 + 19301_document | MATCH | 판정·지표·후보 좌표·homography·사유 동일 |
| reference_19301 + 19301_added | NO_MATCH | 판정·지표·후보 좌표·homography·사유 동일 |

추가 경계 검증: 빈 사진은 UNCERTAIN이며 후보·비교 이미지 없음, EXIF 방향과 CLI 디코딩 일치, 잘못된 형식·백엔드·필수 입력·용량·해상도·Origin·Host 거부, 동시 추론·내부 예외 처리, health의 선택 모델 지연 로딩.

브라우저 1회 검사: 실제 MATCH/NO_MATCH, 기준 유지 반복 검사, 이전 결과 제거, 예상 판정·메모 JSON 다운로드, 전체 초기화, JS 오류 없음. 1440/980/390px에서 사진과 SVG 경계 일치 및 가로 overflow 없음. 증거: `artifacts/m03_b/browser-check.json`, `desktop-match.png`, `desktop-no-match.png`, `mobile-match.png`. 브라우저 검증 도구의 초기 문자열 기반 대기는 CSP에 막혀 locator assertion으로 수정했으며 서비스 CSP는 유지했다.

디자인 정적 검사에서 동적 이미지 슬롯의 초기 `src` 부재 경고 6건을 확인했다. 모두 업로드·추론 전 숨겨지는 슬롯이며 실제 브라우저 로딩과 이미지 표시를 검증했다. 별도의 임의 샘플 이미지를 삽입하지 않았다.

## 범위 및 한계

이 검증은 기존 합성 입력의 기본 동작 확인이며 실제 촬영 성능 평가가 아니다. 입력당 단일 후보를 반환하는 기존 Core의 범위를 유지한다. HEIC, 반전·투명 서명, 복수 후보 탐색 개선 등은 이번 범위에 추가하지 않았다. 원본 방향 처리 미리보기와 PNG 시각화를 반환하므로 큰 사진에서는 응답 용량과 메모리 사용이 늘 수 있다. 예상 판정만 지정한 수집 기록에는 독립 평가에 필요한 정답 위치·촬영 메타데이터가 아직 없다.

독립 UI 검토 최종 판정: **승인**. 재검색 중 이전 판정이 남는 경미한 상태 표시 문제를 수정했다. 제출 즉시 `분석 중`으로 바뀌고 기존 영역·비교·진단을 제거한다. 별도의 짧은 브라우저 검사에서 요청을 일시 보류해 진행 상태·검색 비활성화·오버레이 제거를 확인한 뒤 요청을 중단했다. 추론 결과를 대체하거나 모의 결과를 반환하지 않았다. 증거: `artifacts/m03_b/desktop-busy.png`. 검토자의 최종 판정표는 다음과 같다.

| 발견 사항 | 최종 판정 |
| --- | --- |
| 재검색 중 이전 판정·오버레이 유지 | 해결됨 |
| 남은 주요 결함 | 없음 |

`requirements-web-lock.txt`는 이번 Python 3.11 환경의 웹·테스트·브라우저 검증 도구 버전을 기록한다. 기존 모델용 `requirements-lock.txt`는 유지했다. 동일 환경을 재현하려면 `pip install -r requirements-web-lock.txt` 후 `pip install -e '.[web,web-test,test]'`를 실행한다. 설치·업로드 방식은 [FastAPI 공식 파일 업로드 문서](https://fastapi.tiangolo.com/tutorial/request-files/)를 참조했다.
