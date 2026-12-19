# 서명 매칭 엔진

현재 API 통합·QA 인계 기준은 [HANDOFF.md](HANDOFF.md)다. 설치·실행, Exact/Similarity 모드, 모델 자산 준비, 성능과 제한을 해당 문서에서 확인한다. [API 명세](docs/API_INTEGRATION.md), [모델 설치](docs/MODEL_INSTALLATION.md)를 함께 제공한다. 인계 브랜치는 이미지·가중치와 기존 실험 이력을 제외한 스냅샷이다. 아래 내용은 단계별 과거 연구 기록이며 당시 로컬 자산·가중치 포함 설명을 현재 인계 저장소에 적용하지 않는다.

## 과거 기준 서명 이미지 매칭 — M03-C

기준 이미지와 **같은 서명 도안/이미지**를 문서 사진에서 찾아 원본 픽셀 좌표를 반환하는 독립 Python PoC입니다. 기준 서명 등록에는 특징점 추출만 필요하며 학습하지 않습니다. 동일인이 다시 작성한 서명 비교나 작성자 인증 기능은 없습니다.

**M03-C 업데이트:** 기준 ROI 선택·회전과 획 영역 검증을 추가했습니다. 웹 데모는 아래 명령으로 설치·실행하세요. 전후 비교와 한계는 [M03-C 보고서](docs/M03_C_REPORT.md)에 있습니다.

```bash
pip install -e '.[web]'
python -m sigmatch.web.app --port 8001
```

OpenCV SIFT + BFMatcher와 OpenCV SIFT + 공식 사전학습 LightGlue를 CPU에서 구현·실행했습니다. YOLO, DB, 외부 추론 API는 사용하지 않으며 웹 데모는 로컬 FastAPI 서버로 제공합니다.

**M01 당시 결과:** 합성 42건에서 두 방식 모두 Precision 0.8889, Recall 1.0, F1 0.9412입니다. 유사 서명 3건을 오탐했으며 실제 촬영/사람의 서명 데이터는 없습니다. 운영 성능이나 다른 서명에 대한 완전한 거부를 입증한 상태가 아닙니다. [실험 보고서](docs/M01_REPORT.md)를 확인하세요.

## 설치

검증 환경은 macOS 26.3 / Apple M5 / Python 3.11.15입니다. Python 3.11–3.13을 대상으로 하며 다른 OS에서는 실행 검증하지 않았습니다. Git과 Python, [uv](https://docs.astral.sh/uv/)가 필요합니다.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-lock.txt
uv pip install --python .venv/bin/python --no-deps -e .
```

`requirements-lock.txt`는 이번 macOS 환경에서 해석한 정확한 패키지 버전입니다. 다른 플랫폼의 PyTorch 휠 가용성이 다르면 다음처럼 의존성을 새로 해석하고 환경을 따로 기록하세요.

```bash
uv pip install --python .venv/bin/python -e '.[lightglue,test]'
```

LightGlue 없이 SIFT만 사용하려면 `uv pip install --python .venv/bin/python -e '.[test]'`로 설치합니다. `uv` 대신 `python3.11 -m venv .venv`와 `.venv/bin/python -m pip install ...`을 사용할 수도 있습니다.

LightGlue 최초 생성 시 공식 GitHub Release의 약 47.6 MB 가중치를 내려받습니다. 이후 PyTorch 캐시를 재사용합니다. 사용자 이미지를 전송하는 코드는 없습니다. 오프라인 환경에서는 사전에 가중치를 확보하고 `TORCH_HOME` 아래 `hub/checkpoints/sift_lightglue_v0-1_arxiv.pth`에 배치하세요. 출처·SHA-256은 [가중치 기록](artifacts/model_provenance.json), 라이선스는 [별도 문서](docs/MODELS_AND_LICENSES.md)에 있습니다.

## 데이터 생성과 CLI

```bash
.venv/bin/python -m sigmatch.evaluation.dataset --output data/synthetic --seed 20261218

.venv/bin/python -m sigmatch.cli \
  --reference data/synthetic/reference_0.png \
  --target data/synthetic/ref0_rotation.png \
  --backend sift-lightglue \
  --config configs/sift-lightglue.json \
  --output artifacts/cli/positive.json \
  --visualization artifacts/cli/positive.png

.venv/bin/python -m sigmatch.cli \
  --reference data/synthetic/reference_0.png \
  --target data/synthetic/ref0_different.png \
  --backend sift \
  --config configs/sift.json \
  --output artifacts/cli/negative.json \
  --visualization artifacts/cli/negative.png
```

설치 후 `sigmatch`, `sigmatch-generate`, `sigmatch-evaluate` 명령도 동일하게 사용할 수 있습니다. JSON은 stdout과 지정 파일에 출력됩니다. 정상 추론은 일치/거부 모두 종료 코드 0이며 잘못된 파일·설정·모델 로딩 오류는 stderr의 JSON과 종료 코드 2로 구분합니다. 딥러닝 백엔드 실패 시 SIFT로 자동 전환하지 않습니다.

주요 출력 필드:

| 필드 | 의미 |
|---|---|
| `matched` | 모든 검증 조건을 통과한 일치 여부 |
| `polygon` | 승인된 기준 이미지 전체 경계의 사각형, 좌상·우상·우하·좌하 순서의 `[x,y]` |
| `bbox_xyxy` | 승인 사각형의 축 정렬 경계 `[xmin,ymin,xmax,ymax]` |
| `candidate_polygon`, `homography` | 거부된 경우도 남길 수 있는 진단용 후보·변환. 승인 좌표로 사용하지 않음 |
| `metrics` | keypoint/match/inlier 수, 분포, 재투영 오차, 기하 조건, 획 precision/recall/F1 |
| `timings_ms` | CPU 처리 시간, 등록 및 모델 초기화 시간 |
| `rejection_reasons` | 거부 조건의 목록. 승인 시 빈 목록 |

좌표는 디코딩된 검사 이미지의 픽셀 좌표입니다. 자동 EXIF 회전은 OpenCV 디코더 동작을 따릅니다. 점수는 보정되지 않은 구조 유사도이며 일치 확률·진위 확률이 아닙니다. 녹색은 승인, 빨간색은 거부 후보이며 기하 후보가 없으면 문구만 표시합니다.

## 비교 평가 및 테스트

```bash
.venv/bin/python -m sigmatch.evaluation.evaluate \
  --manifest data/synthetic/manifest.json \
  --backends sift sift-lightglue \
  --config configs/sift.json \
  --output artifacts/evaluation

.venv/bin/python -m pytest -q
```

평가기는 파일 SHA-256을 검사하고, 두 백엔드에 같은 42개 사례와 검증 설정을 적용합니다. 전체 결과·환경·개별 사례·범주별/출처별 지표는 [results.json](artifacts/evaluation/results.json), 최종 테스트 결과는 [tests.txt](artifacts/tests.txt)에 기록했습니다. 모델을 로딩하지 못하면 `unavailable`과 사유를 기록하고 종료 코드 2를 반환합니다.

합성 이미지 원본은 Git에서 제외하며 생성기로 재현합니다. 생성 seed, 각 파일 해시, 정답 사각형은 [manifest 스냅샷](artifacts/dataset_manifest.json)에 보관했습니다. 평가 결과 84개 시각화와 CLI 예시는 `artifacts/`에 포함했습니다.

## 반복 추론 API

```python
from sigmatch.core.image import load_image
from sigmatch.core.pipeline import Matcher

matcher = Matcher("sift")
reference = matcher.register(load_image("reference.png"))
for path in ["photo1.jpg", "photo2.jpg"]:
    result = matcher.match(reference, load_image(path))
```

등록 객체는 해당 Matcher와 설정에 종속되며 메모리에서 특징점을 재사용합니다. 새로운 서명은 `register()`로 추가합니다. 병렬 호출과 디스크 캐시는 제공하지 않습니다.

구조와 검증 정책은 [기술 명세](docs/ARCHITECTURE.md), 실패 사례와 M02 추천은 [M01 보고서](docs/M01_REPORT.md)에 정리했습니다. M01 결과를 검토할 수 있도록 로컬 커밋까지만 생성하며 M02는 PM 승인 후 별도로 진행합니다.

### M02 정밀 검증

`decision`은 `MATCH`, `NO_MATCH`, `UNCERTAIN` 중 하나이며 `matched`는 MATCH일 때만 true입니다. 기존 CLI와 위치 시각화 옵션은 유지됩니다. 설정은 `configs/sift.json` 및 `configs/sift-lightglue.json`에서 관리합니다.

결과·잔여 한계·M01 비교는 [M02 보고서](docs/M02_REPORT.md)를 확인하세요. 모든 평가는 합성 데이터이며 기존 Positive Recall 유지 기준은 미달했습니다.

```sh
PYTHONPATH=src python scripts/m02_dataset.py
PYTHONPATH=src python -m sigmatch.evaluation.evaluate --manifest data/m02/evaluation/manifest.json --output artifacts/m02/evaluation --backends sift --config configs/sift.json
```

### M02-R1 Recall Recovery

배경 인쇄물 대비 분리와 겹친 국소 비교 창을 적용했습니다. 기존 42건 Recall은 100%로 회복했으며, 신규 Holdout에서는 FP 5건/FN 1건이 남았습니다. 상세 비교와 사례별 원인은 [M02-R1 보고서](docs/M02_R1_REPORT.md)를 확인하세요.

### M03-A 실제 촬영 벤치마크 도구

승인된 `cf6b47b`의 SIFT CPU 코드·설정·임계값을 고정하고 데이터 입력·검증·평가 도구를 추가했습니다. **실제 촬영 데이터는 아직 0건이며 실제 환경 성능은 미평가**입니다. 기존 합성 데이터 64건은 도구 동작 점검에만 재사용했습니다. 신규 Holdout 오탐과 실제 촬영 검증은 미해결입니다.

[데이터 입력 및 실행 가이드](docs/M03_A_DATASET_GUIDE.md), [실제 촬영 입력용 Manifest](datasets/m03_a/real_capture.manifest.json), [M03-A 보고서](docs/M03_A_REPORT.md)를 확인하세요. `python -m sigmatch.evaluation.real_world` 또는 설치 후 `sigmatch-real-world`로 검증·해시 봉인·벤치마크를 실행할 수 있습니다. 실제 서명 파일과 시각화 결과는 로컬에서 관리합니다. 로컬 커밋 후 PM 승인을 기다리며 M03-B는 진행하지 않습니다.

## M03-B 로컬 웹 데모

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e '.[web]'
sigmatch-web --port 8000
```

**http://127.0.0.1:8000**에서 기준 서명과 검사 사진을 업로드한다. 기본 SIFT는 기존 CLI와 동일한 Core·검증 정책을 사용한다. SIFT + LightGlue는 `.[web,lightglue]` 설치 후 선택한 경우에만 로드한다. 이미지를 자동 영구 저장하지 않으며, 예상 판정·메모·실제 모델별 지표를 명시적 JSON 다운로드로 남길 수 있다.

API·제한·좌표·수집 기록의 M03-A 연결·검증 결과는 [M03-B 보고서](docs/M03_B_REPORT.md)를 참고한다.

## M04-A 서명 형태 유사도 PoC

승인 기반 `390e4ee`에서 Exact 엔진과 독립된 형태 비교를 추가했습니다. 두 서명 영역을 직접 지정하는 데모는 `python -m sigmatch.web.app --port 8004`로 실행한 뒤 **http://127.0.0.1:8004/similarity** 에서 사용합니다. 기존 Exact 화면은 `/`입니다.

HOG+Chamfer, 연구용 SigNet, Apache-2.0 DINOv2-Small을 지원합니다. 신경망 준비는 `pip install -e '.[similarity,similarity-eval]'` 후 `python scripts/m04_a_models.py --research-signet`을 사용합니다. SigNet은 비상업 연구용 조건에 한정합니다. 웹 추론은 로컬 가중치만 사용하며 사용자 이미지를 외부로 전송하지 않습니다. `SIGMATCH_SIMILARITY_ENABLED=0`으로 비활성화할 수 있습니다.

실제 재작성 353쌍에서 SigNet Precision 98.0%, Recall 58.7%이며 Hard Negative 오탐과 부분 서명 수용이 남습니다. 유사도는 동일인·진위 확률이 아닙니다. [M04-A 결과·기존/신규 오탐·재현 안내](docs/M04_A_REPORT.md), [모델 및 데이터 이용 조건](docs/M04_A_MODEL_RESEARCH.md)을 참고하세요. 다음 개선은 PM 실제 이미지 검수 후 결정합니다.

## M04-B 자동 유사 서명 검색

M04-A `fc5cf82` 기반 독립 브랜치 `emdash/m04-b-automatic-retrieval`에서 기준 ROI와 대상 사진만으로 자동 검색합니다. `python -m sigmatch.web.app --port 8005` 실행 후 **http://127.0.0.1:8005/retrieval**을 엽니다. `/` Exact, `/similarity` 직접 비교도 유지합니다.

기본 Classical 및 기존 SigNet/DINOv2를 선택할 수 있으며, 후보 수·매칭 시간 제한과 전체 후보 디버그를 제공합니다. 누락/처리 제한은 확정 불일치로 취급하지 않습니다. 점수는 형태 유사도이며 작성자 동일성·진위 확률이 아닙니다. 합성 문서 38장에서는 후보 포함률 100%였지만 재작성 배치 Recall 23.68%로 한계가 있습니다. 실제 촬영 성능은 미평가입니다. [구현·평가·실행·PM 검수 보고서](docs/M04_B_REPORT.md)를 참고하세요.


## M04-C 서명 전용 Metric CNN

`e675c97` 기반 `emdash/m04-c-metric-learning`에서 신규 128차원 CNN을 학습하고 기존 두 웹 화면에 `metric` 모델 선택과 후보 배치 추론을 추가했습니다. 가중치는 `artifacts/m04_c/metric.safetensors`에 포함되어 있습니다. `PYTHONPATH=src python -m sigmatch.web.app --port 8006` 실행 후 http://127.0.0.1:8006/retrieval 에서 선택합니다.

신규 Pair Recall 40.72%, F1 0.5714, FPR 1.61%, 재작성 합성 문서 검색 Recall 34.21%입니다. Classical보다 개선했지만 SigNet Pair F1과 개발 Recall 목표에는 미달했습니다. 실제 촬영 성능은 미평가입니다. [학습·비교·이용 조건·한계 및 PM 요청](docs/M04_C_REPORT.md)을 확인하세요. M05는 진행하지 않았습니다.

## M04-C-R1 Transfer Learning 실험

`b565d3e` 기반 독립 Worktree에서 DINOv2-small을 고정하고 128차원 서명용 Projection Head를 한 번 학습했습니다. 주 평가점은 Pair Recall 85.03%, F1 0.8452이나 FPR 14.52%로 실패했습니다. 사전에 정한 보조 운영점에서는 Recall 70.06%, FPR 4.84%였지만 기존 최강 모델 대비 유의미한 개선은 확정하지 못했습니다. 신규 모델은 웹/기본 백엔드에 추가하지 않았으며 기존 Metric CNN과 데모를 유지합니다.

[평가·가중치·재현 방법 및 PM 승인 대기 보고서](docs/M04_C_R1_REPORT.md), [실험 모델 카드](artifacts/m04_c_r1/MODEL_CARD.md)를 참고하세요.

## M04-D 데이터 품질 개선

M04-C-R1 연구 결과·가중치는 보존하며 기본 모델 채택은 보류합니다. 신규 20명·600장(중복 제외 552장), 합성 문서 60장·자동 후보 크롭 1,824개, 형태 유사 쌍 검수 대기 65개를 추가했습니다. `/collection`에서 명시적 동의·영역 라벨·철회 기능을 제공합니다. 실제 촬영 자료와 독립 검수 부족으로 재학습은 대기합니다. [현황·수집·분할·검증·PM 검토 보고서](docs/M04_D_REPORT.md)를 확인하세요.
