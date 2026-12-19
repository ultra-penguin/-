# 서명 매칭 엔진 API·QA 인계

인계일: 2026-12-20. 저장소: https://github.com/ultra-penguin/- (비공개).
인계 브랜치: `handoff/api-qa-v1`. 실행 코드 기준: `e292253` (M04-F), 승인된 M04-E 기준: `bff7653`.
인계 브랜치의 실제 기준 SHA는 `git rev-parse HEAD`로 확인한다. 과거 실험 커밋에는 이미지·가중치가 있으므로 인계 브랜치는 부모 없는 배포 스냅샷으로 만들었다. 기존 실험 브랜치를 push하거나 merge하지 않는다.

## 바로 설치·실행

```sh
git clone --single-branch --branch handoff/api-qa-v1 https://github.com/ultra-penguin/-.git signature-engine
cd signature-engine
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[web,test,web-test]'
python -m sigmatch.web.app --port 8010
```

검증 환경은 macOS / Apple M5 / Python 3.11이다. 지원 선언은 Python 3.11–3.13이며 타 OS는 미검증이다. `requirements-web-lock.txt`는 기존 macOS 환경의 고정 버전 기록이다. 이 환경을 정확히 맞출 때는 `python -m pip install -r requirements-web-lock.txt` 후 `python -m pip install --no-deps -e .`를 사용한다. 일반 설치에서 해석된 버전은 `python -m pip freeze`로 QA 기록에 보관한다.

위 최소 설치로 Exact SIFT 및 Classical Similarity가 실행되며 별도 가중치·실제 서명 데이터가 필요 없다. 저장소 루트에서 editable 설치로 실행한다. 신경망 설정이 checkout 내부 상대 경로를 사용하므로 wheel 단독 배포는 이번 인계 범위가 아니다.

| 기능 | 화면 | API | 기본 선택 |
|---|---|---|---|
| 같은 서명 이미지/도안 위치 검색 | `/` | `POST /api/match` | `backend=sift` |
| 직접 지정한 두 영역의 유사도 | `/similarity` | `POST /api/similarity/compare` | `model=classical` |
| 문서 전체의 유사 서명 후보 검색 | `/retrieval` | `POST /api/similarity/search` | `model=classical` |

서버: http://127.0.0.1:8010 . 정확한 필드, 좌표, 판정, 오류 처리는 [API 통합 가이드](docs/API_INTEGRATION.md), 선택 모델 준비는 [모델 설치 가이드](docs/MODEL_INSTALLATION.md)를 따른다. Exact는 동일인이 다시 쓴 서명을 판별하는 기능이 아니다. Similarity도 동일인·진위·법적 유효성을 판정하지 않는다.

## 인수 QA

서버를 실행한 상태에서 별도 터미널로 실행한다.

```sh
source .venv/bin/activate
python scripts/handoff_smoke.py --url http://127.0.0.1:8010
python -m pytest -q tests/test_core.py tests/test_similarity.py tests/test_hybrid.py
```

Smoke는 메모리에서 생성한 가상 도안으로 Exact MATCH/NO_MATCH/UNCERTAIN, Classical 영역 비교·검색·캐시, 잘못된 모델·ROI·Content-Type·Origin을 확인한다. 실제 서명 입력, 수집 API 호출, 파일 영구 저장, 가중치 다운로드는 하지 않는다. 이는 통합 계약 점검이며 성능 평가를 대체하지 않는다. [인계 검증 기록](artifacts/handoff/qa.json), [새 환경 검증 기록](artifacts/handoff/snapshot-qa.json)을 참조한다. 이미지·가중치 없는 별도 디렉터리와 새 Python 3.11 가상환경에서 기본 설치 및 live smoke를 통과했고, 위 테스트는 **28 passed, 2 skipped**였다. 두 skip은 준비하지 않은 SigNet·DINOv2 모델의 선택적 검사다. 기존 자산이 있는 환경에서는 같은 테스트 30개가 모두 통과했다. 새 환경에서 Starlette TestClient의 httpx 사용에 대한 deprecation warning 1건이 있었으며 실행 실패는 없었다.

기존 전체 테스트는 원래 로컬 데이터·승인 가중치가 있는 실험 환경에서 **103 passed**였다. 인계 저장소에는 그 외부 파일을 포함하지 않으므로 `pytest` 전체 실행은 일부 파일 의존 검사에서 실패할 수 있다. 위 데이터 독립 테스트와 smoke를 먼저 사용하고, 전체 회귀는 별도 승인 자산을 준비한 환경에서 수행한다.

## 현재 성능과 채택 결정

Exact SIFT의 M03-C 합성 회귀: 양성 60/60 MATCH, 음성 오탐 0/24. 4개 가상 도안의 변형이므로 84개의 독립 실제 표본이 아니다. [M03-C 보고서](docs/M03_C_REPORT.md).

Similarity의 작성자 기반 Pair 353쌍(양성 167, 음성 186), 합성 문서 19장·정답 38영역에 대한 결과:

| 모델·평가점 | Pair Recall | Pair FPR | 자동 검색 Recall | 합성 문서 오탐 발생률 |
|---|---:|---:|---:|---:|
| Classical, 현 기본 임계값 | 23.35% | 1.61% | 23.68% | 1/19 (5.26%) |
| R1, 검증 FPR 예산 1% | 70.06% | 4.84% | 65.79% | 4/19 (21.05%) |
| M04-E, 현 모델 임계값(검증 예산 5%) | 76.65% | 7.53% | 78.95% | 3/19 (15.79%) |
| R1→M04-E, 데모 정책(검증 예산 1%) | 59.28% | 3.76% | 55.26% | 2/19 (10.53%) |
| R1→Classical, 데모 정책(검증 예산 1%) | 37.13% | 1.08% | 52.63% | 1/19 (5.26%) |

Classical 기본점은 검증 음성 최대값 초과 정책이며 M04-F 비교의 1% 예산점과 같은 수치다. M04-E 기본점과 Hybrid 기본점은 서로 다른 사전 고정 운영점이다. 동일 조건의 모델 비교는 [M04-F 전체 비교표](artifacts/m04_f/comparison.csv), 6개 단일 모델 비교는 [M04-E 비교표](artifacts/m04_e/comparison.csv)를 사용한다. R1 단독 모델은 웹/API 선택 목록에 노출하지 않는다.

Hybrid는 기존 단일 모델 대비 유의미한 향상을 입증하지 못했고 자동 검색 Recall 85%·Pair FPR 5%를 동시에 충족하지 못했다. 기본 Classical을 유지하며 Hybrid는 선택형 연구 데모다. 임계값·가중치는 인계 중 변경하지 않았다. [M04-F 보고서](docs/M04_F_REPORT.md).

실제 촬영 사진 단위 오탐률은 **미측정(null)**이다. 합성 문서 오탐 발생률은 FP가 하나 이상인 문서 / 전체 19장으로, 음성 사진만의 FPR과 다르다. 작성자 라벨은 시각적 형태 일치 정답이 아니며 검수된 형태 평가와 구분해야 한다. 후보 생성 누락, 부분 서명·유사 필기 오탐, 이미지 품질·도메인 변화, 작은 표본과 이미 관측된 holdout의 한계가 남는다.

## 배포 경계와 운영 주의점

- 인계 스냅샷에는 원본 서명·크롭·스크린샷·모델 바이너리를 포함하지 않는다. 라이선스가 명확한 외부 모델도 이 저장소에서는 별도로 설치한다. `data/`, `models/`는 Git 외부 로컬 자산이다.
- 학습 코드와 과거 보고서는 연구 기록으로 남긴다. 추가 학습·성능 조정·UI 개편은 승인 범위가 아니며 설치·QA 절차에 학습 명령을 포함하지 않는다. 과거 문서의 “가중치 포함”은 실험 브랜치 기준이며 인계 스냅샷에는 적용되지 않는다.
- 서버는 loopback·단일 worker를 기본으로 한다. 인증·테넌트 격리·작업 큐·영구 결과 저장 API는 없다. 다른 Origin은 403, 허용되지 않은 Host는 400이다. 브라우저 통합은 동일 출처 경유가 필요하다. 역방향 프록시·인증·TLS·외부 공개는 별도 통합 작업이다.
- 모든 추론은 공용 lock을 사용한다. 동시 요청은 429일 수 있으므로 호출측에서 직렬화하고 제한된 재시도를 한다. 이미지와 미리보기가 응답에 포함되므로 로그에 전체 응답을 남기지 않는다.
- 추론 업로드는 디스크에 영구 저장하지 않지만 기존 `/collection` 및 `POST /api/collection`은 명시적 동의 후 파일을 저장한다. 통합 QA에서는 수집 API를 호출하지 않는다. `/api/collection/*` 철회 API도 별도 기능이다.
- `SIGMATCH_SIMILARITY_ENABLED=0`이면 Similarity 페이지·비교·검색·캐시가 404가 된다. health는 계속 활성 여부를 반환한다. `SIGMATCH_SIMILARITY_CONFIG`는 선택적 설정 경로이며 이번 인계 정책을 재현할 때는 지정하지 않는다.

인계 검증·원본 기준·제외 파일 목록은 `artifacts/handoff/`에 기록한다. 저장소 소유권이 코드·데이터·외부 모델의 재배포 권한을 자동으로 부여하는 것은 아니며 외부 모델별 원문 조건과 프로젝트 소유자의 배포 승인을 별도로 따른다.
