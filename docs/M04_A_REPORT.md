# M04-A — Signature Similarity Model PoC

## 결과와 승인 범위

PM이 공식 기반으로 승인한 **M03-C `390e4eea92679c07fa6eef8121039f9fa7379c22`**에서 독립 Worktree `../m04-a-signature-similarity`, 브랜치 **`emdash/m04-a-signature-similarity`**를 생성했다. 미완료 M03-C-R1 브랜치·미추적 파일은 수정·삭제·병합하지 않았다. PM은 구현·실험 방향을 승인하고 추가 모델 연구·파라미터 탐색·반복 검증 종료를 지시했다. 이후 개선은 PM 실제 이미지 테스트를 기다린다.

독립 Similarity 엔진, Classical Baseline, 연구용 SigNet 및 Apache-2.0 DINOv2 어댑터, 기준 특징 캐시, 두 영역 비교 웹 데모를 구현했다. 신규 학습·파인튜닝·외부 추론 서비스는 사용하지 않았다. M04-B의 사진 전체 자동 탐색은 구현하지 않았다.

**실제 재작성 평가에서 SigNet이 세 후보 중 가장 높은 F1을 기록했지만, Recall 58.7%, Hard Negative 오탐 2/19로 운영 수준의 구분 성능을 충족했다고 판단하지 않는다.** 모델의 유사도는 작성자 신원·서명 진위·동일인 확률이 아니다.

## 모델 선정과 경량 기준

상세 구조·학습 데이터·가중치 접근·라이선스·미실행 후보 제외 근거는 [모델 조사](M04_A_MODEL_RESEARCH.md)에 있다.

- **HOG + Chamfer:** 방향별 국소 형태와 양방향 획 거리를 결합한다. HOG cosine 0.55, `exp(-symmetric_chamfer/8)` 0.45의 고정 조합이다. Chamfer는 ±5°와 중심/상하좌우 4px 이동의 15개 조합 중 최소 거리를 사용한다. 한 방향 거리만으로 부분 획을 승인하는 위험을 줄이지만 부분 서명 오탐은 남는다. Skeleton은 저해상도·끊긴 획의 불안정성을, Hu Moments는 국소 구조 정보 손실을 고려하여 이번 최소 기준에서 제외했다. 이 선택 이후 파라미터 탐색은 하지 않았다.
- **Hafemann SigNet:** GPDS 학습 CNN의 2048차원 동결 특징을 L2 정규화하고 cosine을 사용한다. 공식 가중치 제공자의 비상업적 이용 제한에 따라 연구용 PoC로만 평가한다. 기존 사용자별 SVM 학습 방식과 달라 원 논문의 성능 재현을 주장하지 않는다.
- **DINOv2-Small:** 공개 Apache-2.0 체크포인트의 384차원 CLS 특징을 사용한다. 서명 학습 없이 비교 가능한 대안이나 이번 보수적 임계값에서 Recall이 낮았다.

두 신경망의 표시 점수는 `(cosine + 1) / 2`다. 서로 다른 모델의 점수 숫자를 직접 비교하거나 확률로 해석하지 않는다.

## 독립 아키텍처와 인터페이스

| 영역 | 구현·동작 |
| --- | --- |
| Exact Matcher | 기존 `core/`, `backends/`, `verification/`, `configs/`를 바이트 단위 보존. 증거: `artifacts/m04_a/exact-preservation.json` |
| Shared Preprocessing | 웹의 파일 크기·포맷 검증, EXIF 방향을 반영한 디코딩, 명시적 ROI 크롭만 재사용 |
| Similarity Preprocessing | 독립 모듈에서 조명 배경 정규화, Otsu, 작은 연결 성분 제거, 잉크 경계 크롭, 비율 유지 중앙 배치. 170×242 공통 캔버스는 모델 입력 계약이며 내용은 210×138 안에 배치 |
| Model Adapter | `ModelAdapter` Protocol: `identity`, `model_bytes`, `encode(canvas)`, `compare(features, features)`; classical / signet / dinov2 교체 가능 |
| 기준 등록 | `reference, cache_hit = matcher.register(image)` |
| 비교 | `matcher.compare(reference, candidate)` 또는 `matcher.compare([reference1, reference2], candidate)` |
| 기준 캐시 | 모델 해시·설정 해시·이미지 내용/크기로 키 구성. 기본 최대 32개 LRU. 다른 모델/설정의 기준 사용 거부. 캐시 초기화 지원 |
| 다중 기준 확장 | 최대 유사도 기준을 선택하며 선택 기준 ID·기준 개수 반환. **이번 수치는 전부 단일 기준**이며 다중 기준 임계값은 검증하지 않음 |
| 비활성화 | `SIGMATCH_SIMILARITY_ENABLED=0`이면 비교 API·화면 비활성. Exact 서버 시작 및 health 요청에서 torch/transformers를 로드하지 않음 |

원본은 변경하지 않는다. 잉크·대비 부족 입력은 점수 `null`, `UNCERTAIN`과 사유를 반환한다. 결과에는 모델/가중치 식별자, 설정 식별자, 전처리 품질, 특징 거리, 임계값, 근거, 등록·초기화·추론·요청 시간이 포함된다. 기준 변경에는 재학습이 필요 없다. 캐시에는 특징과 품질 메타데이터를 보관하며 신경망 캐시에 원본 픽셀을 저장하지 않는다. Classical 특징에는 비교용 작은 이진 마스크·거리맵이 포함된다.

## 데이터 권한, 정리와 평가 프로토콜

[Offline Handwriting Signature, DOI 10.17632/ghvhwcpkbg.1](https://data.mendeley.com/datasets/ghvhwcpkbg/1), jafar majidpour·Fatih Özyurt·mohammed Hussein Abdalla·Tarik A. Rashid, **CC BY 4.0**를 사용했다. 종이에 실제로 30회씩 작성한 서명을 스캔·크롭한 데이터다. 사진 촬영 환경의 실사용 데이터와는 구분한다. 원본 아카이브·개별 파일 SHA-256 및 디코딩 픽셀 해시, 작성자 분할·모든 비교 쌍은 `datasets/m04_a/manifest.json`에 고정했다.

원본 1–100 라벨에서 seed `20261219`로 40개 라벨을 선정했다. 각 라벨의 1번 서명만 기준으로, 2–10번을 새로 작성된 양성 후보로 사용했다. 다른 작성자의 후보는 음성으로 사용한다. Hard Negative는 **분할 내부** 다른 작성자 기준 중 고정 HOG cosine이 가장 높은 상대다. 신경망 평가 점수로 Hard Negative를 고르지 않았다.

품질 감사에서 8개 반복 파일 중복과 **31·58 라벨의 1–10번 이미지가 디코딩 후 모두 동일한 문제**를 발견했다. 58번을 격리하고 같은 작성자 내 픽셀 중복은 첫 샘플만 남겼다. 파일 해시만으로는 PNG 메타데이터가 다른 교차 라벨 중복을 놓칠 수 있었다. 조정·평가 간 픽셀 동일 이미지가 없음을 확인했다. 이는 내용 중복 격리이며 실제 작성자 신원을 판정한 것이 아니다.

| 집합 | 유효 작성자 라벨 | 실제 양성 | 실제 음성 | 합계 |
| --- | ---: | ---: | ---: | ---: |
| 임계값 조정 | 20 | 176 | 196, Hard 20 포함 | 372 |
| 독립 평가 | 19 | 167 | 186, Hard 19 포함 | 353 |
| 합성 점검, 평가 작성자 기준에서 생성 | 19 | 57 | 38 | 95 |

실제 조정·평가 라벨은 겹치지 않는다. 사전학습 모델은 동결했고 기준을 한 장만 사용했다. 고정 정책으로 상단 임계값은 조정 음성의 최댓값 바로 위, 하단은 조정 양성 점수의 10분위수로 정했다. 이 정책은 조정 데이터 관측 오탐을 0으로 제한하는 보수적 실험이며 모집단 FPR을 보장하지 않는다. 상·하단 사이 점수는 `UNCERTAIN`이다. 평가 집합을 이용한 임계값 재조정은 하지 않았다.

| 모델 | NOT_SIMILAR 상한 | SIMILAR 하한 |
| --- | ---: | ---: |
| Classical | 0.309668 | 0.609106 |
| SigNet | 0.751567 | 0.830509 |
| DINOv2 | 0.907096 | 0.975480 |

전체 정밀도·재현율 지표에서는 `SIMILAR`만 양성이다. 양성 `UNCERTAIN`은 FN, 음성 `UNCERTAIN`은 TN으로 계산하고 보류 수·확정 비율을 별도 표시한다. ROC-AUC는 판정 이전 연속 점수로 산출한다. 점수가 없는 입력은 ROC-AUC에서 제외하고 유효 점수 개수를 기록한다. 최종 실제 평가 353건은 모두 유효 점수가 있다. 쌍들이 기준을 공유하고 Hard 쌍에는 역방향도 포함되므로 독립 표본 353개로 간주한 신뢰구간이나 유의성을 주장하지 않는다.

## 실제 반복 작성 결과

| 모델 | Precision | Recall | F1 | ROC-AUC | FPR | FNR | FP / FN | UNCERTAIN | 확정 비율 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Classical | 92.86% | 23.35% | 0.3732 | 0.8579 | 1.61% | 76.65% | 3 / 128 | 192/353 | 45.61% |
| SigNet | 98.00% | 58.68% | 0.7341 | 0.9504 | 1.08% | 41.32% | 2 / 69 | 111/353 | 68.56% |
| DINOv2 | 100.00% | 11.98% | 0.2139 | 0.8955 | 0.00% | 88.02% | 0 / 147 | 168/353 | 52.41% |

| 모델 | Hard Negative 오탐 | Hard 보류 | Hard 확정 거부 |
| --- | ---: | ---: | ---: |
| Classical | 2/19 | 17/19 | 0/19 |
| SigNet | 2/19 | 11/19 | 6/19 |
| DINOv2 | 0/19 | 9/19 | 10/19 |

DINOv2의 관측 FP 0건은 높은 상단 임계값과 낮은 Recall을 함께 고려해야 한다. SigNet은 재작성 변화를 더 잘 수용하지만 이 작은 데이터셋의 결과로 모든 서명 형식·언어·촬영 조건을 보장할 수 없다.

같은 작성자 라벨이라도 형태가 많이 달라지는 사례는 별도 검토 대상으로 남겼다. 점수를 보지 않고 contact sheet에서 고른 `19/10`, `80/2`, `35/10` 세 양성은 전체 지표에서 제외하지 않았다. Classical은 모두 `UNCERTAIN`, SigNet은 모두 `SIMILAR`, DINOv2는 두 건 `UNCERTAIN`·한 건 `NOT_SIMILAR`였다. **완전히 다른 도안인지에 대한 독립 검수자 합의 라벨은 아직 없다.** 원시 사례·검토 메모는 `datasets/m04_a/review.json`, `artifacts/m04_a/analysis.json`에 있다.

## 기존 알려진 오탐과 이번 발견 오탐

**기존 Exact 엔진의 과거 기록:** M02-R1 보고서에는 `19301_dark_line`, `19301_faint_line`, `19302_faint_line`, `19303_faint_line`, `19304_faint_line` 오탐이 기록되어 있다. 과거 `ref0/1/2_similar` 3건과 독립 음성 9건은 해당 R1 회귀 집합에서 재발 0건으로 보고되었다. 이후 M03-C의 84건 평가에서 음성 0/24라는 결과는 해당 평가 범위의 수치다. **M04-A는 이 과거 실패 집합을 재실행하지 않았으며 해결·재발 여부를 새로 주장하지 않는다.** Exact 코드·임계값 보존과 기존 테스트 통과는 별도 증거다. 상세 이력은 [M02-R1 보고서](M02_R1_REPORT.md), [M03-C 보고서](M03_C_REPORT.md)를 따른다.

**이번 M04-A 실제 재작성 집합에서 새로 확인한 Similarity 오탐:**

| 모델 | 기준 → 후보 | 점수 | 종류 |
| --- | --- | ---: | --- |
| Classical | `87/1 → 31/9` | 0.627555 | 일반 다른 작성자 음성 |
| Classical | `87/1 → 38/1` | 0.633820 | Hard Negative |
| Classical | `38/1 → 87/1` | 0.633820 | 위와 같은 도안 쌍의 역방향 |
| SigNet | `19/1 → 28/1` | 0.848185 | Hard Negative |
| SigNet | `28/1 → 19/1` | 0.848185 | 위와 같은 도안 쌍의 역방향 |
| DINOv2 | 없음 | — | 최종 실제 평가 353쌍에서 관측 FP 0 |

`작성자/샘플`은 `data/m04_a/source/a_(작성자)/샘플.png`를 뜻한다. SigNet의 2건은 진행 보고에서 이미 알린 같은 알려진 실패이며 PM 승인 후 새 탐색으로 추가한 오탐이 아니다. 위 수치는 Exact 회귀 오탐과 합산하지 않는다. 모든 오탐·미탐은 모델별 `*-failures.csv`에 있다.

초기 중복 포함 진단에서 31↔58을 다른 작성자 음성으로 세었던 결과는 **데이터 라벨 중복 문제**여서 최종 모델 오탐으로 포함하지 않는다. 해당 초기 결과는 `initial-data-audit.json`에 무효화 사유와 함께 보존했다. 중복 정리 후 최종 평가를 한 차례 재산출했으며 성능을 높이기 위한 반복 탐색은 하지 않았다.

## 합성 데이터 결과, 실제 결과와 분리

합성 95쌍은 평가 기준 이미지의 8° 회전·1/4 해상도 축소 후 복원·밝기 변화 각 19개 양성, 오른쪽 절반 제거 19개와 OpenCV 글꼴로 생성한 일반 문구 19개 음성이다. 실제로 다시 쓴 데이터나 실제 일반 손글씨라고 부르지 않는다.

| 모델 | Precision | Recall | F1 | ROC-AUC | FPR | FNR | 부분 획 오탐 | 생성 문구 오탐 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Classical | 93.33% | 98.25% | 0.9573 | 0.9381 | 10.53% | 1.75% | 4/19 | 0/19 |
| SigNet | 83.61% | 89.47% | 0.8644 | 0.8509 | 26.32% | 10.53% | 10/19 | 0/19 |
| DINOv2 | 88.64% | 68.42% | 0.7723 | 0.8841 | 13.16% | 31.58% | 5/19 | 0/19 |

SigNet의 부분 서명 수용은 명확한 남은 위험이다. 실제 일반 손글씨, 실제 부분 서명, 실촬영 해상도·그림자 변화, 형태 정답을 별도로 검수한 유사 도안 데이터는 아직 평가하지 않았다.

## CPU 비용과 검증

Apple M5, macOS 26.3 ARM64, CPU 단일 스레드, 각 모델 별도 프로세스에서 1회 warmup 후 각 쌍을 한 차례 측정했다. 아래 추론 시간은 전처리·후보 특징 추출·비교를 포함하고 파일 I/O·기준 등록·초기 모델 로딩·웹 시각화는 제외한다. 동일 입력을 반복 평균한 벤치마크가 아니며 호스트 부하 영향을 받는다.

| 모델 | 실제 평가 평균 / p95 | 초기화 | 모델 파라미터 메모리 | 로드 직후 프로세스 RSS |
| --- | ---: | ---: | ---: | ---: |
| Classical | 10.32 / 19.60 ms | 0.014 ms | 학습 파라미터 없음 | 159.2 MiB |
| SigNet | 12.48 / 22.31 ms | 1114.5 ms | 60.2 MiB | 448.4 MiB |
| DINOv2 | 50.12 / 75.09 ms | 4144.4 ms | 84.1 MiB | 560.5 MiB |

RSS는 Python·평가 라이브러리·PyTorch 런타임을 포함한 순간 관측값이며 모델 고유 메모리나 peak가 아니다. 초기화 비용은 해당 프로세스의 최초 import를 포함한다. 기준 캐시 한 건의 특징 배열은 Classical 약 174.8 KiB, SigNet 8 KiB, DINOv2 1.5 KiB이며 Python 객체 오버헤드는 별도다.

자동 테스트 **71 passed**. Exact 기존 테스트, ROI 입력 제한, 빈 잉크 보류, 캐시 재사용·상한·초기화, 다중 기준 선택·모델/설정 분리, 외부 임계값의 세 판정, 세 모델 CPU 실추론, 비활성화·지연 import를 확인했다. `artifacts/m04_a/tests.txt`에 기록했다. 브라우저에서는 실제 드래그 ROI 두 개, 세 모델의 실제 API 추론, 캐시 재사용, 입력/모델 변경 시 결과 제거, 초기화, 1440/390px 화면에서 가로 넘침 없음·JS 오류 없음을 확인했다. `browser-check.json`, `similarity-desktop.png`, `similarity-mobile.png`가 증거다. 이 브라우저 검사는 성능 평가 집합에 포함하지 않는다.

## 실행과 PM 검수

현재 데모: **http://127.0.0.1:8004/similarity**. 기존 Exact 화면은 **http://127.0.0.1:8004/** 이다. 원본 이미지 두 장을 선택한 뒤 각각 드래그하거나 좌표를 입력하여 서명만 지정한다. 모델 선택 후 유사도·판정·추론 시간을 확인하고 결과 JSON을 저장할 수 있다. 정규화된 두 영역도 함께 표시한다.

```bash
cd ../m04-a-signature-similarity
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e '.[web,web-test,test,similarity,similarity-eval]'
# 동일 환경 재현 시 requirements-similarity-lock.txt 참고
python scripts/m04_a_models.py --research-signet
python -m sigmatch.web.app --port 8004
```

위 SigNet 준비 옵션은 비상업 연구 조건을 확인한 경우에만 사용한다. DINOv2만 준비하려면 해당 옵션을 생략한다. 가중치와 서명 원본은 Git에 포함하지 않는다. 다른 설정은 `SIGMATCH_SIMILARITY_CONFIG=/절대경로/config.json`으로 지정한다. 기본 파일은 `src/sigmatch/similarity/default.json`이며 결정 임계값, CPU 스레드, 캐시 상한, 전처리의 최대 해상도·최소 연결 성분·잉크·대비 조건을 외부 관리한다. 모델 입력 크기·HOG 구조·배경 closing 등 알고리즘 정의는 이번 고정 프로토콜이다.

데이터·평가 재현 명령은 다음과 같으며, PM 검수 준비 이후 추가로 실행하지 않았다.

```bash
python scripts/m04_a_download_data.py
python scripts/m04_a_dataset.py
python scripts/m04_a_evaluate.py --model classical
python scripts/m04_a_evaluate.py --model signet
python scripts/m04_a_evaluate.py --model dinov2
# 개발 검증 기록의 재현이 필요한 경우에만:
python -m pytest -q
python scripts/m04_a_browser_smoke.py
```

PM의 빠른 입력 예시는 `data/m04_a/source/a_(19)/1.png`와 같은 폴더의 `2.png`이며, 알려진 SigNet 오탐은 `a_(19)/1.png`와 `a_(28)/1.png`다. 공개 데이터 검토 이미지를 공유할 때는 위 데이터 저자·DOI·CC BY 4.0 출처를 유지한다. PM 실제 서명은 외부로 전송하지 않는다.

## 후속 학습 필요성과 M04-B 제안

현재 결과는 추가 개선 필요성을 보여주지만 **학습 착수 승인은 아니다.** PM 실제 이미지 테스트에서 ROI, 모델, 설정, 예상 판정, 결과 JSON을 모아 정상 재작성·다른 형태·부분 획·배경 혼입을 구분한 뒤 다음 방향을 결정한다. 형태가 완전히 다른 같은 작성자 서명은 형태 정답을 별도로 검수해야 한다. 학습이 승인될 경우 이용 조건이 명확한 데이터로 triplet/contrastive 학습과 실제 유사 도안·부분 획 Hard Negative를 검토할 수 있다.

M04-B 제안은 후보 서명 영역 탐색 → 이번 독립 Similarity 엔진으로 재순위화 → 원본 좌표와 근거 표시다. 후보 탐지 실패와 형태 비교 실패를 나누어 평가하고, 다중 기준 임계값·후보 수 증가에 따른 오탐을 따로 보정해야 한다. 현재 Exact 경로는 독립적으로 유지한다. **M04-B 및 이후 구현·학습·통합은 수행하지 않았다.**
