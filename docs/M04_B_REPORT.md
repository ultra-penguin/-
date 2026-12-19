# M04-B — Automatic Signature Retrieval

## 완료 범위와 기반

M04-A 최신 완료 커밋 **`fc5cf82`**에서 현재 독립 Worktree의 브랜치 **`emdash/m04-b-automatic-retrieval`**를 생성했다. `68a9c5f`는 병합하지 않았으며 조상에도 없다. 기존 Exact의 `core/`, `backends/`, `verification/`, `configs/`와 M04-A `similarity/` 전체를 바이트 단위 보존했다. 해시 증거는 [preservation.json](../artifacts/m04_b/preservation.json)에 있다. 웹 공통 앱에는 새 Router 등록 두 줄만 추가했다.

기준 서명 ROI와 대상 사진만으로 후보 자동 생성 → 정규화 → 유사도 비교 → 중복 제거 → 원본 좌표 반환을 구현했다. 기본 백엔드는 **Classical**이다. 신규 탐지/매칭 모델 학습, M03-C-R1 통합, M05 작업은 수행하지 않았다. PM의 실제 웹 테스트를 기다린다.

## 구현과 인터페이스

| 구성 | 동작 |
| --- | --- |
| `retrieval/candidates.py` | 배경 closing/divide 정규화, Gaussian Adaptive Threshold, Connected Components, 3단계 크기의 closing, 원래 잉크 영역으로 경계 복원, 여백 포함 후보 생성 |
| 분리 획과 점 | 작은 성분도 3px 이상이면 보존. 성분 높이 중앙값 기반 가로·세로 결합 커널로 인접 획·점을 결합. 단일 성분과 결합 크기별 후보를 함께 유지 |
| 후보 중복 | IoU 0.9 이상의 거의 동일한 영역은 OpenCV NMS로 병합. 다른 크기 후보는 최종 비교까지 유지 |
| `retrieval/pipeline.py` | M04-A `register` / `compare` 직접 재사용. 특징 캐시·전처리·세 판정·설정/모델 식별자·임계값 보존 |
| 모델 선택 | classical / signet / dinov2. 두 영역 비교와 동일한 지연 초기화 풀·LRU 기준 캐시 공유. 선택하지 않은 모델의 로딩·추론 없음 |
| 결과 중복 | 점수 내림차순으로 정렬하고 SIMILAR/UNCERTAIN에 IoU 0.35 NMS 적용. 여러 위치의 유효 결과 유지. 거부 후보도 `candidates`에 보존 |
| `retrieval/web.py` | `GET /retrieval`, `POST /api/similarity/search`. 로컬 파일 디코딩·EXIF·기준 ROI 검증 재사용. 공통 추론 Lock으로 순차 실행 |
| 기존 기능 | `/` Exact Search, `/similarity` Similarity Comparison 유지. 각 화면에서 자동 검색 링크 제공 |

Python 사용 예:

```python
from sigmatch.similarity.engine import SimilarityMatcher
from sigmatch.retrieval.candidates import SearchLimits
from sigmatch.retrieval.pipeline import search

matcher = SimilarityMatcher('classical')
reference, cache_hit = matcher.register(reference_roi_bgr)
result = search(matcher, reference, full_photo_bgr,
                SearchLimits(max_candidates=96, max_match_ms=5000))
```

원본 사진은 수정하지 않는다. `bbox`는 **EXIF 방향을 반영한 디코딩 원본의 `[x, y, width, height]`**, 오른쪽·아래 끝은 exclusive다. 축소 시 실제 resize 결과의 가로/세로 비율을 각각 반영해 복원한다. 대상 ROI는 입력받지 않는다. 웹 응답에는 후보별 정규화 PNG를 포함하며 JSON 다운로드에서는 픽셀 데이터를 제외한다. 사용자 이미지를 자동 저장하거나 외부 서비스에 전송하지 않는다. 캐시 초기화는 기존 `DELETE /api/similarity/cache`를 사용한다. `SIGMATCH_SIMILARITY_ENABLED=0`은 새 화면/API도 비활성화한다.

## 비용 제한과 실패 의미

| 제한 | 기본 | 설정 범위 |
| --- | ---: | ---: |
| 후보 생성 최대 변 | 1800px | 256–2400 |
| 보존 연결 성분 | 6000 | 100–12000 |
| 매칭 후보 | 96 | 1–256 |
| 매칭 시간 예산 | 5000ms | 1–30000 |

API의 선택적 `limits` JSON으로 네 항목을 설정하고, 화면에서는 후보 수와 매칭 시간을 설정한다. 파일당 15 MiB, 24MP, 최대 변 12000px 제한은 기존 웹 계약과 같다. 대상은 각 변 16px 이상이어야 한다. 전체 사진 Sliding Window 신경망 추론은 없다. 연결 성분 초과 시 면적이 큰 성분을 우선하고, 후보는 큰 결합 단계·잉크 면적 순으로 상한을 적용한다.

시간 예산은 **후보 매칭 루프의 wall time**이며 모델 초기화·기준 등록·후보 생성·정규화 미리보기·디코딩은 포함하지 않는다. 한 후보 시작 전에 검사하므로 진행 중인 한 건의 비용만큼 초과할 수 있다. 전체 요청 시간의 강제 종료 제한이 아니다. 웹 `request_ms`에는 초기화·디코딩·미리보기 생성까지 포함하되 응답 직렬화·네트워크·브라우저 그리기는 제외한다. `search_ms`는 후보 생성과 비교·NMS를 포함한다.

- `component_limit`, `candidate_limit`: 일부 성분/후보가 제외됨. `omitted_count`는 후보 상한에서 제외된 개수이며 성분 상한에서 사라진 영역 개수는 알 수 없다.
- `matching_time_limit`: 예산으로 미검사 후보 존재. `unprocessed_count`와 전체 생성 후보 좌표를 반환한다.
- `no_candidates`: 후보 탐색 실패. 확정 불일치로 처리하지 않는다.
- `candidate_matching_failed`: 후보 비교 오류. 후보 ID·bbox·오류 종류를 별도 `failures`에 반환한다.
- `unusable_reference`: 기준 잉크/대비 부족. `UNCERTAIN`을 반환한다.

최고 점수를 강제로 SIMILAR로 승격하지 않는다. 후보 판정은 M04-A 임계값을 그대로 따른다. 전체 결과는 유효 SIMILAR가 있으면 SIMILAR이며 `complete=false`로 부분 검사 여부를 함께 표시할 수 있다. 유사 결과가 없고 누락·오류·보류가 있으면 UNCERTAIN이다. 모두 검사했고 모든 후보가 거부된 경우에만 NOT_SIMILAR다. **`complete=true`는 생성된 후보의 검사 완료이며 모든 서명을 찾았다는 보장이 아니다.** 검색 결과가 없다고 사진에 서명이 없음을 확정하지 않는다.

## 웹 사용과 실행 주소

현재 실행 주소: **http://127.0.0.1:8005/retrieval**. Exact는 **http://127.0.0.1:8005/**, 직접 비교는 **http://127.0.0.1:8005/similarity**다.

1. 기준 이미지를 업로드하고 서명만 드래그하거나 좌표를 입력한다.
2. 검사 대상 사진을 업로드한다. 대상 영역 지정은 필요 없다.
3. 백엔드·필요한 비용 제한을 선택하고 자동 검색을 실행한다.
4. 녹색 SIMILAR, 주황색 UNCERTAIN 영역과 후보별 점수·판정·시간을 확인한다.
5. 후보 버튼 또는 사진 위 영역을 선택해 기준과 정규화 비교한다.
6. 전체 생성 후보 디버그 옵션으로 거부·중복·미검사 영역도 확인한다. 미검사 영역에는 점수나 정규화 비교가 없다.

빠른 입력 예시는 `artifacts/m04_b/demo-reference.png` / `demo-target.png`다. 생성 글꼴 예시이며 실제 서명 평가 자료가 아니다. 현재 로컬 실행은 M04-A의 기존 Python 환경을 읽기 전용으로 재사용하고 `PYTHONPATH=src`로 이 Worktree 코드를 실행한다. 기존 로컬 가중치는 무시되는 `models` 심볼릭 링크로 연결했다. 가중치·사용자 파일·환경은 커밋하지 않는다.

새 환경 실행:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e '.[web,test,web-test]'
python -m sigmatch.web.app --port 8005
```

Classical은 별도 모델 다운로드가 없다. 선택적 신경망은 M04-A의 `.[similarity,similarity-eval]` 및 로컬 모델 준비 절차와 `SIGMATCH_SIMILARITY_CONFIG`를 따른다. SigNet은 기존 비상업 연구 조건으로만 사용한다. 새 탐지 모델 Adapter는 추가하지 않았다. OpenCV 후보 생성의 실제 촬영 한계는 PM 검수 후 판단한다.

## 평가 프로토콜과 데이터 구분

후보 검출과 최종 검색을 `retrieval/evaluation.py`에서 분리 측정한다. 정답 포함은 **IoU ≥ 0.5**, 위치 IoU는 모든 서명(다른 형태 distractor 포함)의 가장 높은 후보 IoU 평균이다. 후보 포함률은 비용 상한 적용 후 실제 제공된 후보를 기준으로 계산한다. 최종 검색은 NMS 이후 SIMILAR만 양성 예측으로 세고 IoU 기준 일대일 매칭한다. 양성 보류·누락은 FN이며 FP/FN을 모두 기록한다. 다중 검색 성공은 한 사진의 양성 두 위치를 모두 찾은 비율이다.

M04-A의 고정 평가 분할 **19개 라벨**만 사용했다. 원본 해시를 기존 Manifest와 대조하고 중복 격리·학습/조정 분할을 유지했다. 새 임계값 조정이나 파라미터 탐색은 하지 않았다. 공개 스캔 출처는 *Offline Handwriting Signature*, jafar majidpour·Fatih Özyurt·mohammed Hussein Abdalla·Tarik A. Rashid, DOI **10.17632/ghvhwcpkbg.1**, **CC BY 4.0**이다. 원본 출처·저자·개별 파일 해시는 [고정 Manifest](../datasets/m04_b/synthetic.manifest.json)에 포함했다.

각 사진에 양성 2개·다른 라벨 서명 1개와 문서 제목/선을 배치한 **합성 문서 38장**이다. `synthetic_same_signature_layout` 19장은 기준과 같은 잉크 이미지의 크기·해상도·밝기 변형이며 실제 재촬영이 아니다. `synthetic_rewritten_scan_layout` 19장은 실제 반복 작성 스캔 두 장을 합성 문서에 배치했다. 동일 라벨은 형태 양성의 대용 정답이며 독립적인 형태 합의 라벨이나 작성자 동일성 검증이 아니다.

**실제 사진은 0장이다. 실제 재촬영과 실제 재작성 촬영의 검색 성능은 모두 미평가**다. [실제 촬영용 Manifest](../datasets/m04_b/real_capture.manifest.json)에는 `real_recapture` / `real_rewritten`을 분리 입력한다. 입력 형식은 합성 Manifest와 동일하며 `reference`, `target`은 저장소 루트 기준 로컬 경로, 선택적 `reference_edit`은 기존 ROI 형식, `annotations`는 원본 좌표 bbox와 검수한 `similar` 불리언이다. 실제 사진 시각화·결과는 `data/` 아래 출력해 커밋하지 않는다.

## 고정 Classical 평가 결과

Apple M5/macOS의 로컬 CPU에서 각 합성 사진을 **한 차례씩** 평가했다. 시간은 반복 평균이나 엄밀한 CPU 사용 시간 계측이 아닌 CPU 추론 경로의 경과 시간이다. 모델 초기화는 별도로 기록하고 최종 지표에 섞지 않는다. 파일 읽기·기준 등록·검색을 포함한 전체 평가 시간과 순수 검색 시간을 나누었다. 최초 사진의 캐시 미등록, 후속 재사용 차이 및 호스트 부하가 포함된다.

| 지표 | 동일 이미지 변형 배치 | 재작성 스캔 배치 |
| --- | ---: | ---: |
| 사진 수 / 양성 위치 | 19 / 38 | 19 / 38 |
| 후보 포함률 | 100% | 100% |
| 최고 후보 IoU 평균 | 0.9166 | 0.9232 |
| 이미지당 후보 수 | 36.11 | 37.74 |
| 후보 생성 평균 | 12.52ms | 12.38ms |
| Precision | 97.14% | 90.00% |
| Recall | 89.47% | 23.68% |
| F1 | 0.9315 | 0.3750 |
| TP / FP / FN | 34 / 1 / 4 | 9 / 1 / 29 |
| 양성 두 위치 모두 검색 | 84.21% (16/19) | 5.26% (1/19) |
| 검색 CPU 경과 평균 | 102.43ms | 102.35ms |
| 읽기·기준 등록 포함 전체 평균 | 111.50ms | 107.80ms |
| 처리 제한/오류 사진 | 0 | 0 |

고정 원시 지표·개별 누락 bbox와 원인은 [results.json](../artifacts/m04_b/evaluation/results.json)에 있으며 사진별 결과 JPG도 같은 폴더에 있다. 두 집합의 미탐 4건·29건은 모두 `similarity_rejected_or_uncertain`이었다. 이번 합성 배치에서는 탐지 실패가 관측되지 않았지만 실제 환경의 Recall을 보장하지 않는다. 두 집합에서 각각 **73번 기준 사진에 FP 1건**이 발생했다. 다른 배치 후보를 늘릴 때 오탐 누적 위험이 있으며 M04-A의 쌍별 임계값을 다중 후보 상황에 새로 보정하지 않았다.

Classical 재작성 Recall이 낮아 실사용 성능이 충족되었다고 주장하지 않는다. 이번 기본 모델 유지 요구에 따라 Classical을 그대로 두었다. SigNet/DINOv2는 웹 실추론 및 기존 Adapter CPU 테스트로 연결을 확인했으며 이번 전체 검색 집합 성능은 측정하지 않았다. 모델 간 검색 성능 우열을 새로 주장하지 않는다.

평가 재현(필요할 때만):

```bash
# M04-A 공개 원본을 로컬에 준비한 뒤 고정 해시로 검증하며 생성
PYTHONPATH=src python scripts/m04_b_dataset.py --source-root data/m04_a/source
PYTHONPATH=src python scripts/m04_b_evaluate.py --model classical
# 실제 사진 검수 데이터가 생기면 두 촬영 유형을 category로 분리
PYTHONPATH=src python scripts/m04_b_evaluate.py \
  --manifest datasets/m04_b/real_capture.manifest.json --output data/m04_b/pm-evaluation
```

## 검증과 남은 한계

기존 Exact·Similarity를 포함한 전체 테스트 **81 passed** ([기록](../artifacts/m04_b/tests.txt)). 이후 작은 대상 이미지 422 검증과 평가 집계/성분 상한 테스트를 추가하고 영향 범위의 검색 테스트를 실행해 **13 passed**를 확인했다 ([최종 검색 테스트](../artifacts/m04_b/retrieval-tests-final.txt)). 빈 후보·빈 기준, 후보/성분/시간 상한, 미검사 및 매칭 오류 원인 구분, 최고 후보 강제 승인 방지, 다중 위치·중복 억제·낮은 점수 거부, 분리 획/점 결합, 원본 좌표와 비수정, 캐시·입력 제한·비활성화·지연 import를 검증했다. 평가 테스트는 탐지/매칭/미검사 원인 분리와 중복 예측 일대일 집계도 확인한다.

실제 Chromium 업로드·기준 드래그 ROI·대상 ROI 없음·두 유사 위치 반환·디버그 전체 후보·후보 선택 미리보기·캐시·세 모델 API·모델 변경 시 결과 제거·비용 제한 경고·JSON 다운로드·390px 가로 넘침 없음·JS 오류 없음·기존 두 화면 접근을 확인했다. [브라우저 기록](../artifacts/m04_b/browser-check.json), [데스크톱](../artifacts/m04_b/retrieval-desktop.png), [모바일](../artifacts/m04_b/retrieval-mobile.png)에 증거가 있다.

남은 한계는 복잡한 인쇄/손글씨 배경, 매우 작거나 희미한 서명, 가까이 붙은 여러 서명, 큰 회전·원근·겹침에서의 후보 누락/과결합이다. 후보 상한에서는 큰 결합 영역을 우선하므로 작은 서명이 밀릴 수 있다. NMS는 기하 휴리스틱이므로 겹치는 별도 서명을 억제하거나 느슨하게 겹친 중복을 남길 수 있다. 부분 획이 높은 점수를 받는 M04-A의 알려진 위험도 유지된다. 후보 Recall을 높이면 일반 글자·문서 제목도 포함되며, 최종 비교가 모든 오탐을 제거하지 못한다.

PM의 실제 웹 검수 후 데이터와 실패 유형을 검토한다. 추가 학습·추가 모델 탐색·M05·M03-C-R1 통합은 진행하지 않는다.
