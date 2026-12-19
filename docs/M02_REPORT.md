# M02 정밀 서명 검증 보고서

기준: `b2204b4`. 모든 데이터는 절차적으로 생성한 합성 데이터이며 실제 촬영은 0건이다. 상용 정확도를 입증하지 않는다.

## 구현 및 정책

21px morphological closing으로 배경을 추정하고 나눗셈 정규화 후 Otsu 및 3px 미만 연결요소 제거로 획을 추출한다. Homography 역정렬 후 기존 2.5px 일치도에 1.25px 정밀 Precision/Recall, 양방향 거리 평균의 최댓값, 6×6 국소 최저 일치도를 추가했다. 평균이 높아도 국소 누락·추가를 거부한다. Skeleton은 이중선과 저해상도 분기 불안정성 때문에 채택하지 않았다.

`MATCH`는 모든 검증 통과, `NO_MATCH`는 기하 및 품질 검증 통과 후 구조 불일치, `UNCERTAIN`은 특징점·정렬·품질 근거 부족이다. 가림과 실제 누락을 단일 이미지로 완전히 구분할 수 없다. `matched`는 MATCH에만 true이며 기존 polygon/CLI 계약을 유지한다. `decision_reasons`와 상세 metrics를 추가했다. 임계값은 configs/*.json에 보관한다. SIFT 기본 및 선택적 LightGlue 경로를 유지했으며 이번 측정은 CPU SIFT만 실행했다.

## 기존 오탐 원인과 Before/After

### ref0_similar

M01 MATCH → M02 NO_MATCH. Inliers 47, hull 0.641, grid 0.688; 기존 Precision/Recall 0.747/0.869. 정밀 Precision/Recall 0.624/0.760, 국소 최솟값 0.113, Chamfer 1.667px.
앞부분과 밑줄이 보존되어 특징점과 Homography가 넓게 분포한다. 나머지 반복 루프의 교체로 누락·추가 획이 함께 발생하지만 기존 거리 허용치와 전역 평균 임계값을 통과했다. 정렬 자체의 실패보다 부분 공통 구조를 전체 동일성으로 승인한 것이 원인이다.
![기준·검사·정렬·차이](../artifacts/m02/analysis/ref0_similar.png)
![RANSAC 일치 특징점](../artifacts/m02/analysis/ref0_similar_matches.png)

### ref1_similar

M01 MATCH → M02 NO_MATCH. Inliers 80, hull 0.507, grid 0.750; 기존 Precision/Recall 0.912/0.891. 정밀 Precision/Recall 0.833/0.798, 국소 최솟값 0.249, Chamfer 0.843px.
앞부분과 밑줄이 보존되어 특징점과 Homography가 넓게 분포한다. 나머지 반복 루프의 교체로 누락·추가 획이 함께 발생하지만 기존 거리 허용치와 전역 평균 임계값을 통과했다. 정렬 자체의 실패보다 부분 공통 구조를 전체 동일성으로 승인한 것이 원인이다.
![기준·검사·정렬·차이](../artifacts/m02/analysis/ref1_similar.png)
![RANSAC 일치 특징점](../artifacts/m02/analysis/ref1_similar_matches.png)

### ref2_similar

M01 MATCH → M02 NO_MATCH. Inliers 63, hull 0.543, grid 0.688; 기존 Precision/Recall 0.893/0.818. 정밀 Precision/Recall 0.811/0.714, 국소 최솟값 0.068, Chamfer 1.338px.
앞부분과 밑줄이 보존되어 특징점과 Homography가 넓게 분포한다. 나머지 반복 루프의 교체로 누락·추가 획이 함께 발생하지만 기존 거리 허용치와 전역 평균 임계값을 통과했다. 정렬 자체의 실패보다 부분 공통 구조를 전체 동일성으로 승인한 것이 원인이다.
![기준·검사·정렬·차이](../artifacts/m02/analysis/ref2_similar.png)
![RANSAC 일치 특징점](../artifacts/m02/analysis/ref2_similar_matches.png)

## 평가 설계

M01 42건은 생성기를 변경하지 않고 그대로 재생성했다. 추가 조정용 36건(seed 4101–4103), 독립 평가 36건(seed 8201–8203)은 원본 seed가 분리되며 원본 변형은 split을 넘지 않는다. 설정은 조정용 평가 후 고정했고 독립 평가로 재조정하지 않았다. 누락·추가·유사·부분·손글씨·영역 일치 음성과 원근·조명·그림자·저해상도·압축·문서 간섭 양성을 포함한다. 각 split에 양성 18, 음성 18건. 음성은 모두 hard negative로 집계한다. 독립 데이터도 같은 생성기 계열이므로 현실 도메인 독립성을 뜻하지 않는다.

## 측정 비교

같은 데이터에 원본 M01 코드와 M02를 실행했다. warmup 1회, 측정 1회, 참조 캐시 사용, I/O 제외. 기존 42건 M01 수치는 보존된 M01 결과이며 CPU 시간은 당시 환경이다. 독립 36건 M01은 이번 환경에서 재실행했다. UNCERTAIN 양성도 FN에 포함한다.

| 데이터 / 버전 | P | R | F1 | FP | FN | Hard negative FPR | UNCERTAIN | 양성 IoU 전체/승인 | CPU 평균 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 기존42 M01 | 0.889 | 1.000 | 0.941 | 3 | 0 | 16.7% | 미지원 | 0.996/0.996 | 200.3 |
| 기존42 M02 | 1.000 | 0.833 | 0.909 | 0 | 4 | 0.0% | 21.4% | 0.830/0.997 | 196.5 |
| 독립36 M01 | 0.625 | 0.833 | 0.714 | 9 | 3 | 50.0% | 미지원 | 0.831/0.997 | 214.7 |
| 독립36 M02 | 1.000 | 0.833 | 0.909 | 0 | 3 | 0.0% | 8.3% | 0.831/0.997 | 212.0 |

## 실패 및 승인 기준 판단

기존42 UNCERTAIN 양성: 없음.
- ref0_blur: NO_MATCH, local_stroke_mismatch
- ref0_document: NO_MATCH, local_stroke_mismatch, chamfer_too_high
- ref1_document: NO_MATCH, local_stroke_mismatch, chamfer_too_high
- ref2_document: NO_MATCH, local_stroke_mismatch, chamfer_too_high
독립36 UNCERTAIN 양성: 없음.
- 8201_document: NO_MATCH, local_stroke_mismatch, chamfer_too_high
- 8202_document: NO_MATCH, local_stroke_mismatch, chamfer_too_high
- 8203_document: NO_MATCH, local_stroke_mismatch, chamfer_too_high

기존 오탐 3건 MATCH 제거는 달성했으나 Recall 유지 기준은 미달이다. 인쇄선이 추가 획으로 인식되는 양성과 흐림 경계의 정밀 마스크 차이가 주요 원인이다. 조명 정규화는 완만한 그림자에 유효하지만 실제 촬영, 가림, 복잡한 인쇄 배경을 검증하지 못했다. 임계값 완화로 수치를 보정하지 않았다.

## 검증 및 재현

핵심 pytest 16개 통과. `PYTHONPATH=src .venv/bin/python scripts/m02_dataset.py`로 데이터 생성 후 `python -m sigmatch.evaluation.evaluate --manifest data/m02/evaluation/manifest.json --output artifacts/m02/evaluation --backends sift` 실행. `scripts/m02_report.py`가 시각화와 보고서를 생성한다. 결과 JSON에 환경·설정·개별 근거·해시가 포함된다.

## M03 제안 (미착수)

실제 촬영 원본 단위 분리 데이터 확보, 인쇄선과 실제 추가 획을 구분하는 문서 맥락 처리, 가림과 누락을 구분할 추가 관측, 해상도별 허용치 검증이 필요하다. PM 승인 대기하며 M03 작업은 진행하지 않는다.
