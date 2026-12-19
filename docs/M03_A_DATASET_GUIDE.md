# M03-A 실제 촬영 데이터 입력 가이드

현재 실제 촬영 데이터는 0건입니다. `datasets/m03_a/real_capture.manifest.json`은 빈 입력 대기 Manifest입니다. 빈 데이터의 실행은 오류로 종료하며 성능 수치를 만들지 않습니다. 사용자 서명과 사진은 로컬에서만 읽고 처리합니다. 외부 업로드·원격 추론·학습은 없습니다.

## 준비할 자료와 촬영 구성

초기 권장 규모는 **서로 다른 기준 도안 4종, Positive 24건, Negative 24건**입니다. 기준 1종당 양성 6건·음성 6건을 준비합니다. 기존 개발·튜닝·M02-R1 평가에 쓴 도안은 최종 독립 평가에 사용할 수 없습니다. 이번에는 고정 파이프라인만 평가하므로 새로운 기준 4종을 모두 `final`로 두어도 됩니다. 별도 튜닝 자료가 필요하면 다른 기준 도안 그룹으로 분리해야 합니다.

Positive는 기준 이미지 자체를 인쇄하거나 동일 도안을 재현한 매체를 **실제로 카메라로 촬영한 사진**입니다. 동일인이 새로 쓴 서명은 획이 달라지므로 Negative(`same_writer_redrawn`)입니다. 기준을 사진 위에 디지털 합성한 이미지는 `synthetic`입니다. 비슷한 다른 서명·손글씨와 함께 찍더라도 기준 도안의 동일 복제본이 있으면 Positive입니다.

| 태그 | 촬영 조건 | 권장 예시 |
|---|---|---|
| `frontal` | 정면 | 문서와 카메라가 평행한 상태 |
| `tilted` | 기울어짐 | 좌우·상하 원근 변형 |
| `distant` | 원거리 | 문서 전체와 작은 서명 |
| `lighting_shadow` | 조명·그림자 | 그림자, 밝기 차이, 부분 조명 |
| `printed_background` | 인쇄선·배경 간섭 | 표·선·문자가 서명 주변에 존재 |
| `low_resolution_blur` | 저해상도·초점 흐림 | 실제 초점 흐림 또는 낮은 촬영 해상도 |
| `multiple_signatures` | 여러 서명 혼재 | 다른 서명·손글씨와 기준 복제본의 혼재 |

한 사진에 여러 태그를 지정할 수 있습니다. 기준별 양성 6건은 정면, 기울어짐, 원거리+저해상도, 그림자, 인쇄 간섭, 여러 서명 혼재로 시작할 수 있습니다. 음성도 같은 조건에 분산하고, 기준 없음·유사한 다른 서명·동일인 재작성·다른 서명/손글씨 혼재를 포함하세요. 각 조건의 양성/음성이 모두 있어야 해당 조건의 Recall/FPR을 함께 해석할 수 있습니다. 태그별 지표는 중복 집계이므로 건수를 더하지 않습니다. 기기·각도·거리·조명 세부값은 `notes`에 기록하세요.

실제 사진의 출처 기록은 사람이 확인해야 합니다. 파일 해시나 `real_capture` 선언만으로 실제 촬영 여부를 입증할 수는 없습니다. 같은 원본을 자르거나 재압축한 이미지도 같은 기준 도안·촬영 세션으로 관리하세요.

## 로컬 파일과 Manifest

개인 자료는 Git에서 제외된 `data/m03_a/private/` 등에 보관하세요. 사진과 기준 파일의 경로는 Manifest의 폴더 기준 상대 경로입니다. `../`를 이용한 저장소 밖 로컬 파일도 지원하며 URL은 허용하지 않습니다. 원본 사진·개인 정보가 든 결과물을 저장소에 추가하지 마세요. 결과 PNG에도 사용자 서명이 들어갑니다.

아래는 **입력 형식 예시**입니다. 예시 경로에 실물 파일을 제공해야 검증됩니다. 실제 Manifest의 `references`, `cases`에 같은 형식으로 항목을 추가하세요.

```json
{
  "schema_version": "m03-a/1",
  "dataset_id": "m03-a-real-capture",
  "status": "ready",
  "references": [
    {
      "id": "ref01",
      "image": "../../data/m03_a/private/ref01.png",
      "identity_group": "design01",
      "split": "final",
      "used_for_tuning": false
    }
  ],
  "cases": [
    {
      "id": "ref01-positive-01",
      "reference_id": "ref01",
      "image": "../../data/m03_a/private/photo01.jpg",
      "source": "real_capture",
      "positive": true,
      "expected_decision": "MATCH",
      "content_kind": "exact_reproduction",
      "conditions": ["tilted", "printed_background"],
      "polygons": [[[245, 380], [755, 435], [695, 625], [295, 580]]],
      "capture": {
        "session_id": "session01",
        "device": "실제 기기명 입력",
        "captured_at": "2026-12-18T14:00:00+09:00",
        "provenance": "촬영 담당자가 실제 촬영 및 동일 도안 인쇄를 확인"
      },
      "notes": "거리와 각도 등 실측값 입력"
    }
  ],
  "files_sha256": {}
}
```

`capture`의 예시 문구는 실제 기기명·촬영 확인 기록으로 바꾸세요. `content_kind`는 `exact_reproduction`, `absent`, `similar_signature`, `same_writer_redrawn`, `mixed` 중 하나입니다. 음성은 `positive: false`, `expected_decision: "NO_MATCH"`, `polygons: []`로 입력합니다. 혼재 문서는 `mixed`를 쓰고 기준 복제본의 존재 여부로 positive를 결정합니다. 예상 판정은 정답이며 UNCERTAIN을 정답으로 지정하여 실패를 숨기지 않습니다.

## 정답 위치 입력

사진을 `sigmatch.core.image.load_image()`로 읽었을 때의 원본 픽셀 좌표를 사용합니다. `[x, y]`, 원점은 좌상단, x는 오른쪽·y는 아래 방향입니다. EXIF 회전이 있는 JPEG는 디코딩 방향을 확인한 뒤 좌표를 입력하세요. 외부 뷰어의 방향과 다를 경우 로컬에서 방향을 고정한 PNG로 저장하고 그 파일로 주석·평가를 모두 수행하세요.

정답은 **기준 이미지 전체 직사각형이 사진에 투영된 네 모서리**입니다. 획만 둘러싼 작은 bbox가 아닙니다. 기준 이미지 여백도 포함해야 파이프라인의 위치 출력과 IoU를 비교할 수 있습니다. 좌상→우상→우하→좌하 순서로 `polygons`에 입력합니다. 인쇄 시 기준 이미지 영역을 알 수 있는 로컬 배치 기록을 보관하세요. 사진 밖 좌표, 비볼록·교차 사각형, NaN은 거부합니다. 기준 이미지 전체 경계를 확정할 수 없는 사진은 최종 평가 전에 주석을 검토하세요.

같은 도안이 사진에 여러 번 있으면 모든 복제본의 정답 사각형을 입력합니다. 현재 매처는 위치 하나만 반환하므로 가장 큰 정답 IoU를 사용합니다. 이는 이미지 단위 존재 판정 벤치마크이며 모든 복제본을 찾는 객체 단위 Recall은 측정하지 않습니다. 다른 도안의 위치는 정답 목록에 넣지 않습니다.

## 데이터 분리와 검증

`split`은 기준 서명에 속하며 `development`, `tuning`, `final` 중 하나입니다. 한 기준의 모든 검사 사진은 그 split을 상속합니다. 같은 도안의 다른 스캔·인쇄·크롭에도 동일한 `identity_group`을 유지하세요. `used_for_tuning: true`인 기준은 final에 넣을 수 없습니다. 동일 기준 ID·그룹·파일 해시 및 동일 이미지의 split 교차를 차단합니다. M02-R1까지의 로컬 데이터 해시는 고정 잠금 파일에 보관하고 final 재사용을 차단합니다.

추가로 존재하는 모든 이전 개발·튜닝·평가 Manifest를 `--against`로 반복 전달하세요. 해시가 같은 파일은 이름을 바꿔도 감지합니다. 변형 이미지·누락된 이력·서로 다른 이름으로 선언한 같은 도안까지 자동 식별하는 기능은 없으므로 PM/데이터 관리자가 이력을 빠짐없이 기록해야 합니다. 최종 평가 결과를 분석·조정에 사용했다면 그 기준은 이후 새로운 독립 평가용으로 재사용하지 않습니다.

```sh
# 최초 설치: SIFT와 테스트 의존성만 필요. 설치 후 평가 시 네트워크 불필요.
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e '.[test]'

# 빈 입력 대기 Manifest의 구조 확인만 수행
.venv/bin/python -m sigmatch.evaluation.real_world validate \
  --manifest datasets/m03_a/real_capture.manifest.json --allow-empty

# 사진/기준/좌표/촬영 기록을 추가하고 status를 ready로 바꾼 뒤 해시 생성
.venv/bin/python -m sigmatch.evaluation.real_world seal \
  --manifest datasets/m03_a/real_capture.manifest.json

# 해시와 데이터 검증
.venv/bin/python -m sigmatch.evaluation.real_world validate \
  --manifest datasets/m03_a/real_capture.manifest.json

# 새로운 경로에 최종 평가. 이전 이력이 있다면 --against 경로를 반복 추가
.venv/bin/python -m sigmatch.evaluation.real_world run \
  --manifest datasets/m03_a/real_capture.manifest.json \
  --split final --output data/m03_a/private/results/run01
```

예: `--against datasets/previous/tuning.manifest.json --against datasets/previous/evaluation.manifest.json`. `seal` 시에도 같은 옵션을 지원합니다. 봉인 후 파일이 바뀌면 검증이 실패합니다. 예상하지 못한 변경을 확인하지 않고 다시 seal하여 덮어쓰지 마세요. 종료 코드 0은 입력 검증 또는 실행 성공이며, 오류는 stderr의 JSON과 코드 2로 반환합니다. 기존 출력 경로는 덮어쓰지 않습니다. 입력 대기 Manifest는 run할 수 없습니다.

## 결과 해석

- `results.json`: 전체 원시 판정·거부 이유·모든 내부 지표·좌표·CPU 시간·설정·코드/입력 해시·환경·이력.
- `samples.csv`: 샘플별 예상/실제 판정, IoU, 시간, 실패 유형과 시각화 경로.
- `manifest.snapshot.json`: 실행 입력 스냅샷. 경로는 원래 Manifest 폴더 기준이며 독립 재실행에는 원본 위치를 유지해야 합니다.
- `visualizations/*.png`: 모든 샘플의 정답(파랑), 승인 위치(초록), 거부 후보(빨강).
- `failures.md`: FP·FN·위치 오류·UNCERTAIN 사례의 로컬 이미지 링크.

실제/합성 결과는 `by_source`에 따로 저장하며 합산 지표를 만들지 않습니다. 데이터가 없는 출처는 `not_evaluated`, summary는 null입니다. 조건별·기준별·내용 유형별 성능도 출처별로 구분합니다.

MATCH만 승인으로 계산합니다. 양성 UNCERTAIN은 FN, 음성 UNCERTAIN은 이진 지표에서 TN으로 계산하지만 UNCERTAIN 비율·판정별 건수·예상 판정 정확도·실패 목록에 별도 노출합니다. FPR은 FP/음성 수입니다. 해당 그룹에 음성이 없으면 FPR은 null, 분모가 없는 P/R/F1은 기존 집계기 규칙에 따라 0이므로 표본 수와 함께 해석하세요.

위치 IoU는 승인 polygon과 정답을 비교합니다. 미승인 양성은 0이며 전체 양성/승인 양성 평균과 IoU≥0.5 위치 지표를 제공합니다. 0.5는 평가용 위치 기준이며 매칭 임계값이 아닙니다. CPU 시간은 단일 스레드, 참조 캐시, 준비 warmup 1회 후 측정 1회인 경과 시간입니다. I/O·초기화·등록·시각화 시간은 추론 시간에서 제외하며 초기화/등록은 별도 기록합니다. 여러 실행·기기 간 시간 차이의 통계적 유의성을 주장하지 않습니다.

M03-A는 M02-R1에서 검증한 SIFT CPU 경로만 지원합니다. `pipeline_lock.json`의 소스/설정 해시를 실행 전에 확인하며 설정·백엔드 교체 옵션은 제공하지 않습니다. LightGlue 평가나 학습은 이번 단계에 포함하지 않습니다.

## 합성 도구 점검 재현

```sh
.venv/bin/python scripts/m03_a_synthetic_manifest.py
.venv/bin/python -m sigmatch.evaluation.real_world run \
  --manifest datasets/m03_a/synthetic_smoke.manifest.json \
  --split development --output artifacts/m03_a/synthetic_smoke-new-run
.venv/bin/python -m pytest -q
```

이 Manifest는 기존 M02-R1 합성 64건을 development로 재사용합니다. 새 Holdout이나 실제 촬영 데이터가 아닙니다. 원래 합성 범주는 notes에 남겼고 conditions는 도구 점검용 대응 태그입니다. 실제 촬영 조건별 일반화 성능으로 해석할 수 없습니다.
