# M01 기술 명세

## 구성과 데이터 흐름

```text
src/sigmatch/
  core/          설정, 이미지 I/O·전처리, 등록 객체, 파이프라인, 사각형 교집합
  backends/      Features/Backend 인터페이스, SIFT, SIFT+LightGlue Adapter
  verification/  inlier·분포·재투영·기하·실제 획 검증
  evaluation/    합성 데이터, polygon IoU, 비교 평가
  cli.py         공통 CLI
configs/         백엔드별 JSON 설정
tests/           핵심 회귀 테스트
artifacts/       실행 JSON, 가중치 출처, 테스트 기록, 시각화
```

1. 입력 이미지를 uint8 grayscale로 바꾸고 긴 변 1400px 이하로 축소합니다. 확대나 이진화 후 특징점 추출은 하지 않습니다. 기준 이미지의 전처리 좌표 변환과 특징점은 등록 객체에 저장합니다.
2. 두 매처가 같은 OpenCV SIFT 설정(`nOctaveLayers=4`, `contrastThreshold=0.0066667`, 최대 특징점 목표 2048)과 RootSIFT를 사용합니다. OpenCV는 동률 때문에 목표 특징점 수를 약간 초과할 수 있습니다.
3. Traditional backend는 L2 BF KNN(k=2), Lowe ratio 0.75, 역방향 최근접 일치 조건으로 중복 대응을 줄입니다. LightGlue backend는 공식 SIFT 사전학습 모델에 keypoint, RootSIFT, OpenCV 크기와 라디안 방향, 이미지 크기를 전달합니다. LightGlue에는 Lowe ratio를 별도로 적용하지 않습니다.
4. 최소 4개 대응점에서 RANSAC Homography를 계산합니다. 재투영 허용 거리 3px, 최대 5000회, confidence 0.995이며 RNG seed를 매 추론 초기화합니다. 학습을 수행하지 않습니다.
5. 대응점, 변환, 정렬된 영상으로 공통 검증을 수행합니다. 어느 하나라도 실패하면 `matched=false`입니다.
6. 승인 사각형과 Homography를 원본 좌표로 변환합니다. 반환 영역은 기준 이미지 전체 영역이므로 기준 서명은 여백을 적게 포함해 잘라 등록하는 것이 적합합니다. 획만의 segmentation 경계는 아닙니다.

## 검증 정책

| 조건 | 기본값 / 산출 방식 |
|---|---|
| Inlier 수 / 비율 | 최소 10개 / 전체 매칭 중 0.45 |
| 공간 hull | 기준 inlier convex hull 면적 / 기준 ink bounding box 면적 ≥ 0.12 |
| 공간 grid | 기준 ink bounding box의 4×4 격자 중 inlier가 있는 비율 ≥ 0.25 |
| Reprojection error | inlier 정방향 오차 p90 ≤ 3px; 평균도 기록 |
| 투영 안정성 | 유한값, 비특이 변환, 네 꼭짓점 사이 projective pole 없음 |
| 투영 형태 | convex, 반사 없음, 면적 비율 0.0005–1.0, 최대/최소 변 길이 비 ≤ 15 |
| 화면 내 가시성 | 투영 사각형과 화면의 교집합 / 투영 면적 ≥ 0.95 |
| 정렬 유효성 | 기준 영역에서 실제 검사 이미지 픽셀이 있는 비율 ≥ 0.95 |
| 획 precision / recall / F1 | 각각 ≥ 0.68 / 0.72 / 0.72; 기준 영상 좌표에서 2.5px 거리 허용 |

모든 표의 임계값은 `configs/*.json`에서 바꿀 수 있습니다. 두 예제 설정은 동일하며 평가에서도 한 설정을 공통 적용합니다. 숫자는 초기 공학적 기준으로, 독립 검증셋을 통한 보정이나 통계적 보증은 없습니다. 이번 평가 결과를 보고 임계값을 조정하지 않았습니다.

획 검증은 검사 이미지를 Homography로 기준 영역에 정렬한 뒤 양쪽 영상을 Otsu threshold로 이진화합니다. dark-on-light 획에 대해 거리 변환을 사용합니다. precision은 검사 획 중 기준 획 2.5px 이내의 비율이고 recall은 기준 획 중 검사 획 2.5px 이내의 비율입니다. F1은 이 둘의 조화 평균입니다. 유효 영역 밖의 흰색 padding으로 누락 획이 일치 처리되지 않도록 유효 영역과 전체 기준 획을 확인합니다. 기하적으로 잘못된 변환에는 획 검증을 수행하지 않습니다.

거의 같은 사각형의 경계에서 OpenCV convex 교집합이 수치적으로 불안정한 사례가 핵심 테스트에서 발견되어, 교집합은 float64 Sutherland–Hodgman clipping으로 계산합니다. 해당 회귀 사례를 테스트에 포함했습니다.

## 인터페이스와 시간

`Backend.extract(gray) -> Features`, `Backend.match(ref_features, target_features) -> (N,2) indices`를 구현하면 다른 매처를 연결할 수 있습니다. 공통 `Matcher`가 등록·RANSAC·검증·출력을 담당합니다. 현재 추론은 한 기준에 대한 단일 Homography 후보만 반환합니다. 다중 인스턴스, 다중 가설 검색, 가림 복구는 구현하지 않았습니다.

평가 시 백엔드별 1회 비측정 warmup 이후 사례당 1회 측정합니다. OpenCV/PyTorch CPU thread 수는 1입니다. `total`은 검사 이미지 전처리·특징점, 대응점 매칭, Homography·검증을 포함합니다. 디스크 읽기, 시각화 저장, 기준 등록, 모델 초기화는 제외합니다. `reference_preparation`과 `backend_initialization`은 최초 비용을 별도 기록하며 매 추론에서 재소모한 시간이 아닙니다. CLI의 첫 추론은 추가 warmup을 하지 않아 평가 시간과 다를 수 있습니다. 실행 중인 다른 프로세스의 부하를 통제한 벤치마크는 아닙니다.

## 입력 전제와 한계

밝은 종이의 어두운 획과 평면 문서를 전제로 합니다. 배경 제거, 사진 렌즈 왜곡 보정, 투명 alpha 합성, 반전 서명 처리, 사진 방향 정규화를 별도로 구현하지 않았습니다. 서명과 함께 반복되는 로고·문서 인쇄물이 기준 이미지에 들어 있으면 그 배경을 매칭할 수 있습니다. 입력 파일 크기 제한이나 적대적 파일 처리는 제품화 범위에 포함하지 않았습니다. 등록 객체는 메모리에만 유지되며 동일 Matcher에 순차적으로 사용해야 합니다.
