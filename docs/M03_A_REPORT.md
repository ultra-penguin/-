# M03-A — Real-World Benchmark

## 상태 및 승인 범위

M02-R1 `cf6b47b542e336ade5c5a4e3ef9d5a77456bb716`의 기존 Recall 회복·기존 오탐 제거 결과는 PM 승인된 기준으로 유지합니다. 신규 Holdout 오탐과 실제 촬영 환경 검증은 미해결입니다. 이 단계는 성능 개선 전에 실패를 관찰할 평가 도구 구축입니다.

**실제 촬영 데이터: 0건. 실제 촬영 평가는 수행하지 않았습니다.** 실제 환경의 Precision/Recall/F1/FPR/IoU/추론 시간은 미측정입니다. 현재 완료 범위는 데이터 구성·입력 가이드, 입력 대기 Manifest, 실행 가능한 벤치마크와 합성 데이터 도구 점검입니다.

작업은 제공된 독립 Worktree에서 `cf6b47b`를 시작점으로 생성한 `emdash/m03-a-real-world-benchmark` 브랜치에 있습니다. 로컬 커밋 후 PM 승인 대기 상태이며 M03-B는 진행하지 않습니다.

## 산출물

| 항목 | 위치 |
|---|---|
| 데이터 구성·촬영·좌표·분리·실행 가이드 | [M03_A_DATASET_GUIDE.md](M03_A_DATASET_GUIDE.md) |
| 실제 촬영 입력 대기 Manifest 및 4/24/24 수집 계획 | [real_capture.manifest.json](../datasets/m03_a/real_capture.manifest.json) |
| 기준 코드·설정·과거 데이터 해시 | [pipeline_lock.json](../datasets/m03_a/pipeline_lock.json) |
| 고정 파이프라인 벤치마크 | [real_world.py](../src/sigmatch/evaluation/real_world.py) |
| 기존 합성 데이터용 Manifest 생성기 | [m03_a_synthetic_manifest.py](../scripts/m03_a_synthetic_manifest.py) |
| 도구 점검 Manifest | [synthetic_smoke.manifest.json](../datasets/m03_a/synthetic_smoke.manifest.json) |
| 샘플별 원시 검출 결과 | [results.json](../artifacts/m03_a/synthetic_smoke/results.json), [samples.csv](../artifacts/m03_a/synthetic_smoke/samples.csv) |
| 실패 사례 시각화 링크 | [failures.md](../artifacts/m03_a/synthetic_smoke/failures.md) |
| 테스트 결과 | [tests.txt](../artifacts/m03_a/tests.txt) |

## 고정 조건 및 데이터 유효성

M02-R1에서 CPU 검증한 SIFT/RootSIFT + BFMatcher를 그대로 사용합니다. 학습 모델·검증 알고리즘·매칭 임계값 변경은 없습니다. `core/`, `backends/`, `verification/`, `configs/`의 승인 기준 SHA-256을 실행 전 비교하며, 설정 파일을 읽은 결과도 고정 설정과 비교합니다. 변경 감지 시 추론을 차단합니다. LightGlue는 이 단계에서 평가하지 않았습니다. SIFT에는 학습 가중치가 없습니다.

Manifest에는 기준 이미지와 reference_id 연결, 기준 도안 identity_group, 기준 단위 split, 튜닝 사용 여부, 실제/합성 출처, 예상 판정, 양성 여부, 촬영 조건, 정답 사각형 배열, 실제 촬영 출처·기기·시간·세션을 기록합니다. 동일인 재작성은 일치 양성으로 허용하지 않습니다. 혼재 문서와 동일 도안의 여러 복제본을 지원합니다.

디코딩 가능 여부, 파일 해시, 중복 ID/사례, 참조 연결, 양음성/예상 판정 일관성, 촬영 기록, 유한한 볼록 사각형과 이미지 경계를 검사합니다. 기준 그룹 및 동일 파일이 여러 split에 걸치는 경우와 튜닝 기준의 final 사용을 거부합니다. 기존 기준 커밋 데이터의 final 재사용을 해시로 차단합니다. 추가 과거 Manifest는 `--against`로 전달하며 이름을 바꾼 동일 해시도 검사합니다. 사람이 누락한 과거 이력, 재압축·크롭된 같은 도안의 동일성, 실제 촬영 진위는 자동 보장하지 않으므로 수집 담당자가 확인해야 합니다.

결과에 입력 스냅샷·파일 해시·설정·기준 커밋·평가 코드 해시·환경·실행 시각·원시 판정과 시간이 남습니다. 기존 출력 경로는 덮어쓰지 않습니다. 실제/합성은 `by_source`로 분리하며 합산 성능을 만들지 않습니다. 실제 데이터가 없는 결과는 `not_evaluated`, summary는 null입니다. 개인 자료는 로컬 파일로만 처리하고 외부 서비스로 전송하지 않습니다.

## 지표 정의

MATCH만 승인입니다. 양성 UNCERTAIN은 FN이며 음성 UNCERTAIN은 이진 지표에서 TN으로 계산하고, UNCERTAIN 비율·판정별 건수·실패 목록을 별도로 기록합니다. FPR=FP/음성 수입니다. 정답 IoU는 기준 이미지 전체 경계의 투영 사각형과 비교하고, 거부된 양성의 IoU는 0입니다. 여러 동일 복제본이 있으면 가장 큰 IoU를 사용하므로 이미지 단위 존재 판정을 측정합니다. 모든 복제본 탐지 Recall은 측정하지 않습니다. 승인 위치 IoU<0.5는 위치 FP/FN으로 추가 집계하며 0.5는 평가 기준일 뿐 모델 임계값이 아닙니다.

CPU 단일 스레드, 참조 특징 캐시, 준비 warmup 1회 후 측정 1회입니다. `timings_ms.total`은 추론의 경과 시간이며 I/O·초기화·등록·시각화를 제외합니다. 초기화·등록은 별도로 보관합니다. 조건별 지표는 중복 태그를 허용하며 기준·내용 유형별 지표도 제공합니다.

## 합성 데이터 도구 점검 결과

기존 M02-R1 Holdout 64건(기준 4종, 양성 32/음성 32)을 **development로 재사용**했습니다. 이미 분석한 데이터이므로 새로운 독립 평가가 아닙니다. 태그는 기존 합성 범주를 대응시킨 것으로 실제 촬영 조건별 성능을 입증하지 않습니다.

실행 시각: `2026-12-18T14:43:16.658336+00:00`. 환경: macOS 26.3 arm64, Python 3.11.15, NumPy 2.4.6, OpenCV 4.14.0.94. 세부 환경은 results.json에 보관했습니다.

| 항목 | 결과 |
|---|---:|
| TP / FP / FN / TN | 31 / 5 / 1 / 27 |
| Precision | 0.861111 |
| Recall | 0.968750 |
| F1 | 0.911765 |
| FPR | 0.156250 |
| UNCERTAIN | 4 / 64 (6.25%) |
| 양성 전체 평균 IoU | 0.963681 |
| 승인 양성 평균 IoU | 0.994767 |
| 위치 TP / FP / FN (IoU≥0.5) | 31 / 5 / 1 |
| CPU 평균 / 중앙값 / p95 ms | 212.50 / 215.65 / 269.78 |

M02-R1에 기록된 TP 31 / FP 5 / FN 1 / TN 27 및 UNCERTAIN 4건과 일치합니다. 시간은 이번 실행의 관측값이며 시점별 시스템 부하가 달라 이전 대비 속도 개선을 주장하지 않습니다.

합성 조건별 결과(분모가 없는 FPR은 N/A):

| 합성 대응 태그 | 건수 | P | R | F1 | FPR | UNCERTAIN 비율 |
|---|---:|---:|---:|---:|---:|---:|
| frontal | 32 | 1.0000 | 1.0000 | 1.0000 | 0.0 | 0.1250 |
| lighting_shadow | 4 | 1.0000 | 1.0000 | 1.0000 | N/A | 0.0000 |
| low_resolution_blur | 8 | 1.0000 | 0.8750 | 0.9333 | N/A | 0.0000 |
| printed_background | 12 | 0.4444 | 1.0000 | 0.6154 | 0.625 | 0.0000 |
| tilted | 8 | 1.0000 | 1.0000 | 1.0000 | N/A | 0.0000 |

원거리와 여러 서명 혼재 태그는 이 기존 합성 집합에 없어서 평가하지 않았습니다. 나머지 태그도 실제 사진 측정 결과가 아닙니다. 실제 촬영의 7개 조건 모두 미평가 상태입니다.

## 잔여 실패와 시각화

| 사례 | 정답 | 판정 | 실패 종류 | 판정 근거 |
|---|---|---|---|---|
| [19301_handwriting](../artifacts/m03_a/synthetic_smoke/visualizations/19301_handwriting.png) | 음성 | UNCERTAIN | uncertain | insufficient_inliers, invalid_projection |
| [19301_dark_line](../artifacts/m03_a/synthetic_smoke/visualizations/19301_dark_line.png) | 음성 | MATCH | false_positive | geometry_and_full_stroke_agreement |
| [19301_faint_line](../artifacts/m03_a/synthetic_smoke/visualizations/19301_faint_line.png) | 음성 | MATCH | false_positive | geometry_and_full_stroke_agreement |
| [19302_handwriting](../artifacts/m03_a/synthetic_smoke/visualizations/19302_handwriting.png) | 음성 | UNCERTAIN | uncertain | homography_failed |
| [19302_faint_line](../artifacts/m03_a/synthetic_smoke/visualizations/19302_faint_line.png) | 음성 | MATCH | false_positive | geometry_and_full_stroke_agreement |
| [19303_blur](../artifacts/m03_a/synthetic_smoke/visualizations/19303_blur.png) | 양성 | NO_MATCH | false_negative | exact_precision_too_low, local_stroke_mismatch |
| [19303_handwriting](../artifacts/m03_a/synthetic_smoke/visualizations/19303_handwriting.png) | 음성 | UNCERTAIN | uncertain | homography_failed |
| [19303_faint_line](../artifacts/m03_a/synthetic_smoke/visualizations/19303_faint_line.png) | 음성 | MATCH | false_positive | geometry_and_full_stroke_agreement |
| [19304_handwriting](../artifacts/m03_a/synthetic_smoke/visualizations/19304_handwriting.png) | 음성 | UNCERTAIN | uncertain | homography_failed |
| [19304_faint_line](../artifacts/m03_a/synthetic_smoke/visualizations/19304_faint_line.png) | 음성 | MATCH | false_positive | geometry_and_full_stroke_agreement |

오탐 5건과 흐림 미탐 1건은 M02-R1에서 확인한 실패이며 이번 단계에서 수정하지 않았습니다. 손글씨 음성 4건은 UNCERTAIN으로, 음성 거부가 확정된 것으로 숨기지 않고 검토 대상으로 남겼습니다. 실제 촬영에서 같은 원인인지 여부는 아직 확인할 수 없습니다. 배경 분리·희미한 추가 획·국소 차이 희석·초점 흐림의 기존 가설은 [M02-R1 보고서](M02_R1_REPORT.md)에 보존합니다.

## 검증

- 전체 pytest **45개 통과**. 고정 파일 변경 차단, 좌표/출처/해시 오류, 동일 기준의 split 교차, 튜닝/이전 기준의 final 재사용, 여러 정답 사각형, UNCERTAIN 및 잘못된 위치 집계, 출력 생성과 덮어쓰기 방지를 검사했습니다.
- 실제 촬영 빈 Manifest는 `--allow-empty` 검증에서 awaiting_inputs/0건을 반환하고, run은 종료 코드 2로 차단됩니다. 실제 평가 결과 디렉터리를 생성하지 않았습니다.
- 합성 64건의 JSON·CSV·64개 시각화·실패 목록·입력 스냅샷을 생성했습니다. 오탐 시각화의 승인 위치와 문서 표시를 직접 확인했습니다.
- `cf6b47b` 대비 매칭/검증 모듈과 configs의 Git 차이는 없습니다. 파이프라인 해시 검사가 통과했습니다.

재현 명령과 입력 형식은 데이터 가이드에 있습니다. `seal`은 데이터셋 내용 검증 후 해시를 생성하고, `validate`는 변경 여부를 확인하며, `run`은 고정 파이프라인과 검증을 먼저 수행합니다.

## PM 입력 요청 및 다음 승인

실제 촬영 평가를 진행하려면 다음 자료를 **로컬 경로로 제공**해야 합니다.

1. 기존 튜닝·평가 도안과 겹치지 않는 기준 이미지 4종 및 도안 그룹/사용 이력.
2. 동일 도안의 인쇄·재현물을 찍은 양성 사진 24건. 동일인 재작성은 양성에서 제외.
3. 기준 부재·유사 서명·동일인 재작성·여러 서명/손글씨 혼재를 포함한 음성 사진 24건.
4. 사진별 촬영 조건 태그, 기기·촬영 날짜/시간·세션·실제 촬영 확인 기록, 양성의 원본 픽셀 정답 사각형 및 이전 개발/튜닝/평가 Manifest 이력.

입력 확보 전 실제 촬영 성능과 실패 원인 검증은 미완료로 유지합니다. 로컬 커밋을 제출하고 PM 승인을 기다립니다. M03-B 또는 모델·임계값 개선은 실행하지 않았습니다.
