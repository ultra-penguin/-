# M04-C — Signature Similarity Model Training

## 결과 및 완료 범위

승인된 **M04-B `e675c971d66eaf576ce0a1e1e866c2f582b1aac2`**에서 독립 Worktree의 브랜치 **`emdash/m04-c-metric-learning`**을 생성했다. 학습 코드·고정 설정·신규 가중치·Metric Adapter·배치 추론·웹 모델 선택을 구현했다. **모델 개발 목표는 미달**이며 신규 모델을 최우수 모델 또는 운영용 모델로 승인할 근거는 없다. 기존 기본 모델 Classical을 유지했다. M05는 진행하지 않았다.

신규 Metric CNN은 Classical 대비 독립 Pair F1 **0.3732 → 0.5714**, 재작성 자동 검색 Recall **23.68% → 34.21%**로 개선했다. 그러나 SigNet의 Pair F1 **0.7341**에는 못 미친다. 임계값을 완화하여 목표를 맞추거나 평가 사례별 분기·하드코딩을 추가하지 않았다.

| 개발 목표 | 신규 모델 결과 | 달성 |
| --- | ---: | --- |
| 독립 Pair Recall ≥80% | 40.72% | 미달 |
| 동일 조건 기존 모델 대비 F1 개선 | Classical 대비 개선, SigNet 대비 하락 | 부분 달성 |
| 재작성 자동 검색 Recall ≥75% | 34.21% | 미달 |
| Pair FPR ≤5% | 1.61% (3/186) | 이 평가에서 충족 |
| CPU 실시간 사용 가능성 | Pair 평균 6.65ms, 문서 검색 평균 132.19ms | 로컬 가능성 확인; 지연 보장 아님 |

전체 사진 단위 FPR ≤5%는 입증하지 않았다. 검색에서는 위치 예측의 FP를 별도 집계하며, 배경 전체의 true-negative 개수를 정의하지 않았다. 실제 서명 없는 사진 집합도 없다.

## 최소 병목 분리

M04-B의 **동일한 재작성 합성 문서 19장**, 양성 위치 38개·다른 형태 위치 19개에서 비교했다. 정답 bbox를 직접 크롭한 oracle과, 해당 정답에 **IoU가 가장 높은** 자동 후보를 입력한 결과를 비교한다. 후보 선택에 모델 점수를 사용하지 않았다. 자동 후보 포함률은 네 모델 모두 100%, 평균 최고 IoU는 0.9232다. 각 문서의 생성 후보·추론 결과를 한 번 계산하고 병목 비교에서 재사용했다.

| 모델 | 동일 38개 원본 스캔 Recall | 문서 정답 크롭 Recall | 최고 IoU 자동 후보 Recall | 전체 검색 Recall |
| --- | ---: | ---: | ---: | ---: |
| Classical | 21.05% (8/38) | 18.42% (7/38) | 18.42% (7/38) | 23.68% (9/38) |
| SigNet | 63.16% (24/38) | 15.79% (6/38) | 13.16% (5/38) | 15.79% (6/38) |
| DINOv2 | 13.16% (5/38) | 7.89% (3/38) | 7.89% (3/38) | 7.89% (3/38) |
| Metric CNN | 47.37% (18/38) | 34.21% (13/38) | 34.21% (13/38) | 34.21% (13/38) |

원본 스캔 수치는 이미 수행한 Pair 평가에서 **동일한 38개 양성만** 뽑아 계산했다. 새 추론이나 재평가는 하지 않았다. 문서 합성은 원본의 정규화 캔버스를 resize하여 배치하고, 비교 시 다시 정규화하는 과정이다. 특히 SigNet의 원본→문서 손실이 크다. 이는 **합성 재표본화·전처리 도메인 변화에 대한 민감성**을 보여주며, 자동 bbox만의 손실로 해석하면 안 된다. resize와 정규화 각각의 인과 기여를 별도 실험으로 분리하지는 않았다.

정답 크롭→최고 IoU 후보의 추가 손실은 작다. 반면 신규 모델도 원본 38개에서 이미 20개를 놓치고 문서 정답 크롭에서 25개를 놓친다. 따라서 이번 사례의 우선 병목은 **모델의 형태 일반화와 합성/정규화 변화**, 후보 누락은 아니다. 최고 IoU 한 후보의 결과와 전체 후보 검색은 서로 다르며, 전체 검색에서는 다른 크기 후보가 통과할 수 있다.

원시 결과: [comparison.json](../artifacts/m04_c/comparison.json), [failure-analysis.json](../artifacts/m04_c/failure-analysis.json), 모델별 `*-evaluation.json`의 `crops`와 `scenes`.

## 데이터 및 이용 조건

공식 [Offline Handwriting Signature v1](https://data.mendeley.com/datasets/ghvhwcpkbg/1), DOI **10.17632/ghvhwcpkbg.1**, 저자 **jafar majidpour, Fatih Özyurt, mohammed Hussein Abdalla, Tarik A. Rashid**, **CC BY 4.0**를 사용했다. 공식 페이지는 작성자별 같은 형태의 반복 서명 30장과 실제 종이 작성·스캔·크롭 절차를 설명한다. 신규 학습은 로컬의 `1-100.rar`만 사용했다. 전체 공개 데이터 420명 모두로 학습했다고 주장하지 않는다.

원본 아카이브 해시는 M04-A 고정 해시와 일치하고, 기존 Manifest의 400개 파일 해시도 대조했다. 100개 라벨의 3,000개 PNG 전체를 디코딩하여 픽셀 중복을 검사했다. 여러 라벨이 같은 픽셀을 공유하는 **1, 4, 13, 31, 32, 35, 37, 58**을 발견했다. 그 라벨이 학습에 배정되어 있으면 전부 격리했다. 같은 학습 작성자 내 중복도 제거했다. 고정 평가 데이터는 임의 변경하지 않았다. 라벨 간 이미지 동일성 검사는 작성자 신원 검증을 뜻하지 않는다.

| 분할 | 작성자 수 | 사용 |
| --- | ---: | --- |
| 학습 | 54 | 중복 제거 및 입력 품질 검사를 통과한 1,463장, 각 작성자의 전체 반복 이미지 |
| 검증/임계값 조정 | 20 | 기존 M04-A 조정 372쌍 |
| 고정 독립 평가 | 19 | 기존 M04-A 평가 353쌍: 양성 167, 음성 186 |

기존 조정·평가에 예약된 40개 라벨은 모두 학습에서 제외했다. 작성자별 모든 반복을 같은 분할에 두어 같은 원본 페이지에서 나온 반복도 학습과 평가로 나뉘지 않는다. 분할 간 디코딩 픽셀 해시 교집합이 없음을 테스트했다. 픽셀 해시로 탐지되지 않는 재인코딩·근접 중복 또는 원 데이터 작성자 오라벨까지 해결했다고 주장하지 않는다. 분할·전체 원본 파일/픽셀 해시·격리 라벨·출처는 [manifest.json](../datasets/m04_c/manifest.json)에 고정했다.

가중치는 무작위 초기화에서 신규 학습했다. **SigNet/GPDS·DINOv2 가중치를 초기화·교사·증류에 사용하지 않았다.** 신규 가중치에 외부 사전학습 가중치의 연구용 제한을 적용할 의존성은 없다. 데이터 출처·CC BY 4.0·변경 내역을 유지하며, 신규 코드/가중치의 별도 배포 라이선스는 프로젝트 소유자가 결정해야 한다. 기존 SigNet은 기존 비상업 연구 조건을 유지한다. 상세: [MODEL_CARD.md](../artifacts/m04_c/MODEL_CARD.md).

## 모델과 제한된 학습

공유 가중치 **MetricEncoder**는 Conv/BatchNorm/ReLU/MaxPool 4단(16/32/64/96채널), 4×8 공간 풀링, Linear 128차원과 L2 정규화를 사용한다. 공간 배치를 보존하기 위해 전역 평균만 사용하지 않았다. 입력은 기존 170×242 캔버스를 192×128로 resize한 잉크 강도다. 파라미터는 472,448개, 저장된 safetensors는 약 1.9MB다. 비교는 cosine이며 표시 점수는 기존 신경망과 같은 `(cosine+1)/2`다.

CPU에서 seed 20261219, AdamW lr 0.001, weight decay 0.0001, 8명×4개의 서로 다른 실제 반복 작성 이미지로 배치를 구성했다. **24 epoch ×20 step =480 step**으로 제한했고, 마지막 epoch를 사용했다. 평가 성능으로 checkpoint를 선택하지 않았다. 최종 학습은 약 59.2초다. 환경·라이브러리 버전은 [environment.json](../artifacts/m04_c/environment.json), 재현 설정은 [train.json](../datasets/m04_c/train.json), 학습 이력·가중치/Manifest 해시는 [training.json](../artifacts/m04_c/training.json)에 있다.

초기 batch-hard triplet 시도는 손실이 margin 0.2 부근에 정체하는 임베딩 붕괴 징후로 **8 epoch에서 중단**했다. 평가 집합을 확인하기 전에 Supervised Contrastive Loss(temperature 0.1)로 변경해 한 번 다시 학습했다. 첫 시도의 손실 기록은 `aborted-batch-hard.log`에 보존했다. 최종 손실은 2.8277→1.5265 수준으로 감소했다. 손실 감소 자체를 독립 평가 개선으로 간주하지 않는다. 최종 설정은 Supervised Contrastive 실행을 재현하며, 중단한 초기 실험의 별도 실행기는 제공하지 않는다.

양성은 같은 라벨의 실제 반복 서명이고, 음성은 배치 내 다른 라벨 서명이다. Supervised Contrastive의 softmax는 유사도가 높은 음성에 더 큰 기여를 준다. 전역 hard-negative 재마이닝이나 평가 작성자 기반 학습은 하지 않았다. 검증·평가의 HOG hard-negative 쌍은 기존 고정 정의를 유지한다. **검수된 유사 도안 음성과 실제 일반 손글씨 음성은 확보하지 못했다.** 같은 작성자라도 도안이 다른 경우에 대한 독립 형태 라벨도 없다.

증강은 ±6° 회전, 0.92–1.06 배율, ±3px 이동, 낮은 확률의 약한 smooth elastic displacement, 2×2 erosion/dilation, Gaussian blur, JPEG 품질 75, 밝기·대비 변화다. 과도한 획 제거와 좌우 반전은 없다. **약한 원근 왜곡과 공간적으로 변하는 배경 합성은 이번 학습에 적용하지 않았다.** 실제 촬영 자료로 강도를 검증하지 못한 한계다. 촬영 도메인 전체를 다룬 모델이라고 표현하지 않는다.

## 독립 Pair 비교

모든 모델은 같은 고정 353쌍, 단일 기준, 기존 전처리를 사용했다. 기존 모델의 임계값은 그대로 유지했다. 신규 모델도 기존과 같은 **검증 음성 최댓값 바로 위**를 SIMILAR 하한으로, 검증 양성 점수 10분위수를 NOT_SIMILAR 상한으로 정했다. 신규 하한 0.90655005, 상한 0.74741266이며 테스트 전에 동결했다. 신경망별 점수 숫자를 직접 비교할 수는 없다. 테스트를 이용한 임계값 재조정은 없다.

| 모델 | Precision | Recall | F1 | ROC-AUC | FPR | TP / FP / FN | UNCERTAIN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Classical | 92.86% | 23.35% | 0.3732 | 0.8579 | 1.61% | 39 / 3 / 128 | 192 |
| SigNet | 98.00% | 58.68% | 0.7341 | 0.9504 | 1.08% | 98 / 2 / 69 | 111 |
| DINOv2 | 100.00% | 11.98% | 0.2139 | 0.8955 | 0.00% | 20 / 0 / 147 | 168 |
| Metric CNN | 95.77% | 40.72% | 0.5714 | 0.9286 | 1.61% | 68 / 3 / 99 | 127 |

SIMILAR만 양성 예측이다. **양성 UNCERTAIN은 FN에 포함**한다. 점수 null도 양성에서 제외하지 않는다. 이번 Pair 입력에는 null이 없었다. 분할의 작성자는 독립이지만 각 쌍은 기준을 공유하므로 모든 쌍을 독립 표본으로 간주한 유의성·신뢰구간을 주장하지 않는다. 신규 학습은 있었으나 가장 강한 기존 모델보다 우수하다는 근거는 얻지 못했다.

## 자동 검색 결과 및 CPU 비용

19장 모두 실제 반복 작성 스캔을 합성 문서에 배치한 것이며, **실제 촬영 사진은 0장**이다. 기존 M04-B의 IoU≥0.5, 일대일 매칭·NMS·기본 후보 수 96·매칭 예산 5초를 유지했다. 동일 이미지 변형 배치 19장은 이번 평가에서 반복 실행하지 않았다.

| 모델 | 검색 Precision | 검색 Recall | 검색 F1 | TP / FP / FN | 검색 평균 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Classical | 90.00% | 23.68% | 0.3750 | 9 / 1 / 29 | 151.36ms |
| SigNet | 100.00% | 15.79% | 0.2727 | 6 / 0 / 32 | 288.87ms |
| DINOv2 | 100.00% | 7.89% | 0.1463 | 3 / 0 / 35 | 1162.02ms |
| Metric CNN | 86.67% | 34.21% | 0.4906 | 13 / 2 / 25 | 132.19ms |

신규 모델의 25개 미탐은 모두 `similarity_rejected_or_uncertain`이며 후보 누락이나 시간 제한 사례는 없었다. 두 양성 위치 모두 찾은 문서는 3/19다. Pair 평균은 Classical 7.90ms, SigNet 11.32ms, DINOv2 43.45ms, Metric CNN 6.65ms다. 신규 모델 파라미터 메모리는 약 1.80MiB이고 기준 임베딩은 512bytes다.

Apple M5/macOS 로컬 CPU, 모델별 1스레드 추론 경로에서 각 사례를 한 번 측정했다. 별도 반복 벤치마크가 아니며 테스트/호스트 부하가 일부 겹쳤다. p95나 엄밀한 모델 간 속도 우열·지연 보장을 주장하지 않는다. 검색 시간은 후보 생성·정규화·매칭·NMS를 포함하되 웹 디코딩·응답 이미지 생성·네트워크는 제외한다. 배치 후보의 `inference_ms`는 배치 전체 전처리/추론/비교 경과 시간을 후보 수로 나눈 값이다.

## 통합 및 검증

- `MetricAdapter`는 로컬 safetensors SHA-256을 검증하고 CPU에서만 추론한다. 선택 시에만 torch와 모델을 로드한다.
- 기존 기준 임베딩 LRU 캐시·모델/설정 식별자·품질 보류·다중 기준 maximum 정책을 재사용한다.
- `SimilarityMatcher.compare_batch`와 `encode_batch`를 추가했다. 후보 검색은 신규 모델에서 최대 16개씩 배치 처리하고 기존 모델은 기존 단건 경로를 유지한다. 배치 크기를 제한하여 메모리를 제한한다.
- 매칭 시간 예산은 배치 시작 전에 검사하므로 신규 모델은 진행 중인 **한 배치** 비용만큼 초과할 수 있다. 강제 중단 타이머가 아니다. 배치 오류 시 해당 배치 후보들은 실패로 명시한다.
- `/similarity`와 `/retrieval`에서 `Metric CNN · 서명 형태 학습`을 선택할 수 있다. 선택하지 않은 SigNet/DINOv2는 실행하지 않는다.
- 레거시 외부 설정은 기존 모델에서 계속 사용할 수 있다. metric 설정이 없는 상태에서 신규 모델을 선택하면 설정 누락 오류로 처리한다.
- Exact `core/`, `backends/`, `verification/`, `configs/` 및 후보 생성 `retrieval/candidates.py`는 `e675c97`과 바이트 동일하다. [preservation.json](../artifacts/m04_c/preservation.json).

전체 테스트 **86 passed**, 이후 설정 누락 처리와 원본 체크섬 가드를 추가한 후 영향 범위 **16 passed**. 신규 테스트는 실가중치 단건/배치 동등성, 빈 입력 보류, 캐시, L2 벡터, 배치 상한, 체크섬 실패, 레거시 설정, 분할 간 중복 방지를 검사한다. 이후 전체 성능 평가는 다시 실행하지 않았다. [전체 기록](../artifacts/m04_c/tests.txt), [최종 영향 범위](../artifacts/m04_c/tests-final.txt).

Chromium에서 실제 기준 드래그 ROI·metric 검색·캐시 재사용·미선택 모델 미로딩(`loaded_models=[metric]`)·모델 변경 시 결과 초기화·390px 화면 가로 넘침 없음·기존 페이지 접근·JS 오류 없음을 확인했다. [브라우저 기록](../artifacts/m04_c/browser-check.json), [데스크톱](../artifacts/m04_c/retrieval-desktop.png), [모바일](../artifacts/m04_c/retrieval-mobile.png).

## 잔여 실패 및 PM 요청

신규 Pair 오탐은 `26/1 ↔ 27/1` 두 방향의 hard-negative(점수 0.958211), `31/1 → 56/7`(0.908392)이다. 신규 검색 FP는 `87-synthetic_rewritten_scan_layout`, `31-synthetic_rewritten_scan_layout`에서 각각 1건이다. Pair 실패 전부는 모델별 `*-failures.csv`, 검색 누락 bbox와 원인은 모델별 `*-evaluation.json`에 있다. 검색 FP의 전체 예측 bbox는 이번 결과 파일에 보존하지 못했으므로 해당 두 FP의 세부 위치/원인을 단정하지 않는다.

현재 제한은 작은 54명 학습 집합, 실제 일반 손글씨/유사 도안 음성 부재, 형태 라벨의 대용 정답, 재표본화와 반복 정규화 민감성, 실제 촬영 평가 부재다. 데이터 확대가 반드시 목표 달성을 보장하지는 않는다. 420명 공개 자료 중 나머지 320명은 다운로드·감사를 하지 않았으며 접근 불가라고 주장하지 않는다. MPS는 사용 가능했지만 경량 모델의 bounded 실험에 CPU를 사용했고 GPU 자원 부족으로 실패했다고 주장하지 않는다.

**PM에게 다음 조건을 요청한다:**

1. 사용 허가와 작성자/원본 식별자가 있는 실제 재작성·촬영 서명, 실제 일반 손글씨, 부분적으로 비슷한 도안 음성 및 부분 서명 자료.
2. 같은 형태/다른 형태에 대한 독립 검수 라벨과, 이번 결과에 노출되지 않은 작성자·원본의 최종 평가 세트.
3. 후속 실험을 진행할 경우 공개 나머지 작성자 감사·도메인 증강·사전학습 가능 encoder 검토에 대한 범위와 학습 시간 예산 결정.

이번 고정 테스트를 본 뒤 추가 학습·임계값 탐색을 반복하지 않았다. 목표 미달을 숨기거나 형식적인 Recall을 올리지 않고 이 가중치를 실험 결과로 보존한다. 신규 모델의 기본값 승격과 M05는 PM 결정 전 진행하지 않는다.

## 실행·재현

현재 로컬 데모: **http://127.0.0.1:8006/retrieval**. 직접 비교 **http://127.0.0.1:8006/similarity**, Exact **http://127.0.0.1:8006/**. 모델 선택에서 Metric CNN을 고른다. 기존 `artifacts/m04_b/demo-reference.png`, `demo-target.png`는 UI 확인용 생성 글꼴 예시이며 성능 평가 서명이 아니다.

현재 실행은 기존 M04-A Python 환경을 재사용하되 `PYTHONPATH=src`로 이 Worktree 코드를 로드한다. 기존 모델만 무시되는 `models/` 심볼릭 링크를 사용한다. **신규 가중치는 Git에 포함된 `artifacts/m04_c/metric.safetensors`**이며 별도 다운로드가 필요 없다.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-m04-c-lock.txt
pip install -e '.[web,similarity,similarity-eval,test,web-test]'
PYTHONPATH=src python -m sigmatch.web.app --port 8006
```

다음은 필요한 경우의 재현 명령이며 완료 후 추가로 실행하지 않았다. 재학습은 저장된 실험 가중치와 Manifest를 덮어쓰므로 별도 checkout에서 수행한다. 라이브러리/하드웨어 차이에 따른 수치 차이가 가능하다.

```bash
python scripts/m04_a_download_data.py
mkdir -p data/m04_a/source
tar -xf data/m04_a/1-100.rar -C data/m04_a/source
PYTHONPATH=src python scripts/m04_c_train.py
PYTHONPATH=src python scripts/m04_b_dataset.py
# 비교 평가의 기존 모델 가중치는 기존 M04-A 절차로 준비한다.
# SigNet은 비상업 연구용 조건을 확인한 경우에만 준비한다.
PYTHONPATH=src python scripts/m04_c_evaluate.py
PYTHONPATH=src python -m pytest -q
# 별도 터미널에서 port 8006 서버 실행 후 UI 검증:
PYTHONPATH=src python scripts/m04_c_browser_smoke.py
```

평가기는 신규 모델의 검증 임계값을 산출해 `default.json`에 기록한 뒤 고정 테스트를 수행한다. 기존 모델의 임계값은 보존한다. `requirements-m04-c-lock.txt`는 핵심 설치 버전을 고정하고 `environment.json`은 실제 실행 버전을 기록한다. 플랫폼별 완전한 환경 잠금/전이 의존성 잠금은 아니다.
