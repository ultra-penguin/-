# M03-C — Reference ROI & Rotation Robustness

## 기준과 범위

M03-B 최신 완료 커밋 `6185df5`에서 기존 M03-B와 분리된 Worktree의 `emdash/m03-c-robustness` 브랜치로 시작했다. 기존 모델, 설정 및 수치 임계값을 유지했다. 새로운 학습 모델과 자동 서명 탐지 모델은 추가하지 않았다. M03-D 이후 작업은 수행하지 않았다.

저장소와 인접 M03-B Worktree에서 PM의 업로드 원본은 확인되지 않았다. `datasets/m03_a/real_capture.manifest.json`도 `awaiting_inputs`이며 기준/검사 목록이 비어 있다. 아래 결과는 합성 재현 평가이며 **PM 실제 사례 해결을 의미하지 않는다.** PM은 넓은 기준 원본, 타이트 크롭, 회전 기준 및 동일 검사 사진을 이 데모에서 다시 실행하고 예상 판정·메모·결과 JSON을 전달해야 한다. 원본 파일과 선택 영역/회전 정보를 함께 보관해야 재현할 수 있다.

## ROI 편집과 API

기준 업로드 후 캔버스에서 사각형을 드래그해 선택한다. X/Y/너비/높이 입력으로 위치와 크기를 조정한다. `90° 회전`은 선택 영역을 시계 방향으로 돌리고 `원본 복원`은 전체 영역과 0°로 복원한다. 위 기준 미리보기에 실제 크롭/회전 결과를 표시한다. 편집하면 이전 판정과 내보내기 상태를 제거한다. 추론 중 편집을 막는다.

원본 파일은 변경하지 않는다. 브라우저는 원본 파일과 `reference_edit` JSON을 전송하며, 서버는 EXIF 방향 처리 후 원본 픽셀에서 영역을 잘라 회전한 배열만 `Matcher.register`에 전달한다. ROI를 보내지 않는 기존 웹 API 호출도 계속 지원한다. CLI의 인자는 그대로다.

```json
{"x":200,"y":100,"width":480,"height":200,"rotation":90}
```

`POST /api/match` multipart 필드: 필수 `reference`, `target`, 선택 `backend`, `reference_edit`. 좌표·크기·회전은 정수이며, ROI는 원본 내부이고 각 변 16px 이상이어야 한다. 회전은 0/90/180/270만 허용한다. 오류는 422다. 기존 파일·요청 크기, 동일 출처, Host 제한은 유지했다.

응답 `m03-c/1`은 `reference_edit`, `effective_reference_size`를 포함한다. `inputs.reference`의 SHA-256/크기는 업로드한 원본 기준이며 `images.reference`는 편집 결과다. 내보내기의 모델별 결과에도 편집 정보를 포함한다. Core schema 2 필드는 유지하고 `reference_rotation_degrees`(재시도에서 선택한 반시계 방향 각도), `rotation_attempts`를 추가했다. 사용자가 적용한 시계 방향 회전과 엔진 재시도 각도는 별개다.

검사 사진은 변형하지 않는다. 반환 polygon/bbox는 검사 원본의 EXIF 적용 후 픽셀 좌표다. Core homography는 등록 입력 좌표에서 검사 원본으로의 변환이므로 웹에서 ROI를 사용했다면 등록 입력은 크롭·회전한 배열이다. 서버의 자동 여백 제거와 엔진 재시도 회전은 homography에 역합성되어 반영된다. SVG viewBox는 검사 원본 크기다.

## 원인 분석과 변경

기존 hull 검증은 Otsu 마스크의 경계를 일부 사용했으나 grid 검증의 분모는 항상 16칸이었다. 기하 검증은 전체 기준 이미지 사각형을 투영하므로, 같은 획을 정확하게 찾았어도 넓은 배경이 검사 사진 밖으로 나가 면적/가시성 검증에 실패할 수 있었다. 국소 검증의 격자 범위는 획 경계였지만 겹침 폭은 전체 이미지 크기로 계산되어 여백에 따라 검사 창이 달라졌다.

- 등록 전 기존 조명 정규화 마스크로 모든 유효 잉크 성분의 경계를 구한다. 8px 여유를 포함한 경계 면적이 원본의 50% 미만일 때만 큰 빈 여백을 제거하며, 축소 전에 처리해 획 해상도를 보존한다. 원본에서 등록 좌표로의 이동·축소 행렬을 기록한다. 주변 글씨가 포함되면 그것도 잉크로 유지하므로 수동 ROI로 제외해야 한다.
- 공간 검증도 같은 정규화 획 마스크를 사용한다. 실제 잉크가 존재하는 4×4 칸 중 대응점이 지지하는 칸의 비율을 검증한다. `occupied_ink_cells`, `supported_ink_cells`, `reference_ink_pixels`를 제공한다. hull 검증, 최소 inlier 수/비율, 재투영 오차 검증을 유지한다. 마스크 잉크가 부족하면 `insufficient_reference_ink`로 근거 부족 처리한다.
- 국소 창 겹침 폭은 전체 이미지가 아닌 유효 잉크 경계 크기로 계산한다. 비교 범위에는 기준과 정렬 후보의 잉크를 모두 포함하므로 추가 획도 계속 검사한다.
- 기존 21×21 closing 기반 종이 조명 정규화, Otsu 및 작은 노이즈 성분 제거를 재사용한다. 대비가 낮은 문서 인쇄 제거도 기존 정책을 유지하며 기준 획 주변의 약한 펜 경계는 보존한다. 임의의 주변 글씨를 자동 삭제하지 않는다.

SIFT는 회전 불변을 지향하지만 이산 회전 후 특징점 위치/descriptor와 RANSAC inlier가 완전히 같지는 않다. H가 조금 달라지면 정렬 보간 및 엄격한 국소/정밀 획 비교가 달라진다. 합성 직각 회전은 기존에도 통과했으나, 저대비 인쇄선과 blur 사례에서 재등록 방향에 따라 최종 검증 차이를 관찰했다. 모든 경우의 원인을 PM 원본 없이 특정하지 않는다.

기본 후보가 실패하고 대응점이 4개 이상인 경우에 한해 기준을 90/180/270°로 최대 세 번 재등록한다. 최초로 **동일한 최종 검증 전체를 통과한** 후보만 승인한다. 후보가 없거나 전부 거부되면 기본 결과를 유지한다. 임계값을 낮추거나 일부 획만으로 승인하지 않는다. 실패 후보는 최대 네 차례 검사하므로 지연이 증가한다. 선택 후보의 방향에 맞춰 웹 정렬/획 차이 시각화도 생성한다.

## 평가 방법과 결과

`data/m02_r1/holdout`의 4개 서명을 사용했다. 각 서명에 대해 흰 여백 상하 400px/좌우 700px, 원래 크롭, 90/180/270° 기준과 동일 document 사진의 조합 20개를 만들었다. 기존 holdout 64개를 더해 총 84개(양성 60, 음성 24)를 각 버전에서 한 차례 실행했다. 음성은 added/handwriting/missing/partial/region_only/similar 각 4개다. 원본·크롭·회전은 독립 데이터가 아닌 동일 도안의 변형이다. seed별 기존 이미지 경로와 변형은 `scripts/m03_c_evaluate.py`에 고정되어 있다.

Before는 수정되지 않은 M03-B Worktree 소스, After는 현재 소스를 `PYTHONPATH`에 지정했다. 같은 Python 3.11/OpenCV 환경에서 CPU 단일 스레드 SIFT로 실행했다. 별도 반복 평균이나 실촬영 통계는 산출하지 않았다. 시간은 한 번의 wall-clock 관측으로 호스트 부하가 포함되며 정밀한 속도 벤치마크로 해석하지 않는다.

| 항목 | Before | After |
| --- | ---: | ---: |
| 양성 MATCH | 52/60 | 60/60 |
| 음성 오탐 | 0/24 | 0/24 |
| 넓은 여백 MATCH | 0/4 | 4/4 |
| 크롭 MATCH | 4/4 | 4/4 |
| 직각 회전 MATCH | 12/12 | 12/12 |
| 기존 MATCH의 재실패 | — | 0 |
| 평균 Core 추론 | 237.6ms | 551.3ms |
| 중앙값 Core 추론 | 232.3ms | 275.1ms |
| p95 Core 추론(근접 순위) | 312.3ms | 1283.9ms |

넓은 여백 4건의 Before 사유는 `projected_area_out_of_range`, `projection_outside_image`이며 After는 재시도 없이 통과했다. 추가 회복은 `19302/19303/19304_dark_line`의 국소 불일치와 `19303_blur`의 정밀도/국소 불일치다. 각각 180°, blur는 270° 재시도로 통과했다. `19301_dark_line`도 After에서 재시도가 필요했지만 기존 MATCH는 유지했다. 따라서 회전 재시도의 비용과 방향 민감성은 남아 있다. 이 84건으로 일반적인 오탐률을 보장하지 않는다.

원본 비교 기록은 `artifacts/m03_c/before.json`, `after.json`, 요약과 판정 변경 사유는 `summary.json`이다. 각 결과에는 지표, 거부 사유, H, 후보 좌표 및 단계별/전체 시간이 있다. 전체 시간에는 회전 후보 추출·재시도가 포함되며 개별 단계 시간은 선택 후보 기준이다. 등록과 초기화 시간은 기존 별도 필드로 제공한다.

## 검증과 벤치마크 호환성

자동 테스트는 **62 passed**다. 기존 CLI/웹 판정·지표·H·좌표 동일성, 기존 성공/실패 사례와 입력 제한을 유지했다. 새 테스트는 ROI 픽셀/회전/원본 불변, 실제 API ROI 반영 및 잘못된 영역 거부, 여백 기준의 네 방향 H가 원본 검사 좌표로 복원되는지 검증한다. 기존 3개 `partial_distributed` 사례도 모두 거부됐다. Starlette의 httpx deprecation 경고 1건은 남아 있다. 증거: `artifacts/m03_c/tests.txt`.

Playwright 1회 검사에서 실제 드래그 선택과 회전의 API 전달, MATCH, 원본 복원 후 NO_MATCH, 이전 결과 제거, 1440/390px의 SVG/사진 경계 일치 및 가로 넘침 없음, JS 오류 없음을 확인했다. 증거: `browser-check.json`, `roi-match.png`. 선택 백엔드 LightGlue의 실추론은 실행하지 않았다.

M03-A의 고정 해시 검사는 코어 변경을 정상적으로 감지했다. 기존 `datasets/m03_a/pipeline_lock.json`은 보존하고 M03-C 전용 `datasets/m03_c/pipeline_lock.json`을 추가해 기존 벤치마크 명령이 현재 코드를 검증하도록 연결했다. 새 lock의 `baseline_commit`은 M02-R1 계보이며 실제 버전은 `pipeline_revision: m03-c`, `parent_commit: 6185df5`와 파일 해시로 식별한다. 벤치마크 결과에도 revision을 기록한다. 과거 M03-A 결과를 재현하려면 해당 커밋과 기존 lock을 사용해야 한다. Manifest 형식과 CLI 인자는 변경하지 않았다.

## 실행과 PM 전달

기존 로컬 M03-B 서버와 충돌하지 않도록 M03-C는 **http://127.0.0.1:8001**에서 실행했다.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e '.[web,web-test,test]'
python -m sigmatch.web.app --port 8001
python -m pytest -q
python scripts/m03_c_evaluate.py --output artifacts/m03_c/after.json
# Playwright가 설치된 환경에서:
python scripts/m03_c_browser_smoke.py
```

이번 세션은 인접 M03-B의 설치된 Python 환경을 재사용하고 `PYTHONPATH=src`로 M03-C 소스를 지정했다. 원본 PM 데이터로 넓은 기준/직접 크롭/편집 ROI/각 회전의 판정과 시간을 재확인해야 한다. 배경 글씨를 포함하는 ROI, 매우 약한 펜, 심한 그림자, 서명과 같은 대비의 인쇄선은 여전히 한계다.
