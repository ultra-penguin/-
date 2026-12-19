# M04-D 데이터 품질 개선

M04-C-R1 학습 결과와 신규 가중치는 연구 산출물로 인수했다. 기본 모델 채택은 보류하며 기존 웹 기본값을 유지한다. 새로운 아키텍처 탐색, 파라미터 탐색, 추가 학습은 수행하지 않았다. 현재 상태는 **데이터 확보·도구 구현 완료, 독립 라벨 검수·실제 촬영 수집 미완료, 재학습 대기, PM 검토 대기**다.

## 보존

현재 브랜치는 초기 커밋만 있어 M04-C 기반 추적 파일을 복원하고 이전 R1 작업 폴더의 미커밋 연구 파일을 복사했다. 기존 작업 폴더를 수정하지 않았다. `artifacts/m04_d/preservation.json`에 기존 M04-C/R1 결과·가중치·R1 manifest 58개 SHA-256을 기록하고 작업 후 일치함을 확인했다. 기존 모델은 로컬 `models/`에 복사했으며 Git 제외 정책을 유지한다. R1 가중치는 `artifacts/m04_c_r1/projection.safetensors`에 보존한다.

## 데이터 확보와 감사

[공식 Offline Handwriting Signature v1](https://data.mendeley.com/datasets/ghvhwcpkbg/1)의 CC BY 4.0 조건을 2026-12-19에 확인했다. 저자: jafar majidpour, Fatih Özyurt, mohammed Hussein Abdalla, Tarik A. Rashid. DOI 10.17632/ghvhwcpkbg.1. 공식 설명은 두 대학에서 420명·작성자별 30회 반복 서명을 수집했다고 명시한다. 이번에는 기존 1–100번 외 **401–420번 20명·600장**을 공식 Download All에서 부분 다운로드하고 로컬 해시를 고정했다. 공개 원본 체크섬과 대조한 것은 아니다. 출처·변경 내역은 `artifacts/m04_d/sources.json`에 기록했다. 원본과 파생 이미지 이용 시 저자·DOI·CC BY 4.0·변경 사실을 함께 표시해야 한다.

신규 자료는 픽셀 중복 제외 후 **552장**이다. 기존 100명 전체의 동일 감사 기준에서는 라벨 간 중복 작성자 8명을 격리하고 92명·2,524장이 남는다. 이는 기존 학습의 품질 필터를 통과한 54명·1,463장과 다른 모집단이다. 기존 학습 수량을 새 수량으로 교체했다고 해석하지 않는다.

형태 기술 통계는 잉크 영역 종횡비, 잉크 밀도, 연결 성분 수를 사용한다. 신규 552장의 분포는 compact sparse 277, compact dense 179, medium sparse 64, medium dense 26, wide sparse 6이다. 기존 감사 대상은 compact sparse 1,198, medium sparse 1,170, wide sparse 156이다. 이는 자동 기술 통계이며 독립 검수된 도안 분류가 아니다. 두 대학·단일 출처 집중은 남으며 인구통계 다양성을 입증할 메타데이터는 없다.

학습 작성자 간 형태 통계가 가까운 **65쌍**을 `hard_negative_review.json`에 추가했다. 서로 다른 작성자라고 서로 다른 도안이 자동 확정되는 것은 아니므로 label=null, pending으로 유지한다. 검수된 hard negative를 확보했다고 주장하지 않는다.

## 촬영·후보 크롭

신규 작성자별 3개씩 **60개 합성 문서**에 회전, 그림자, 흐림, JPEG 압축, 인쇄 문구·선 배경을 적용했다. 기존 Candidate Generator를 그대로 실행해 **1,824개 실제 자동 후보 크롭**과 bbox·원본 계보·분할·정답 영역 IoU를 기록했다. `datasets/m04_d/crops.json`을 참조한다. synthetic_camera_like로 명시하며 실제 카메라 촬영 성능이나 실제 촬영 데이터 확보로 계산하지 않는다. 후보 라벨은 검수 전 pending이다.

## 웹 수집·라벨링

기존 데모에서 `/collection`으로 이동한다. 별도 선택 파일과 현재 버전 동의를 요구하고 작성자 가명, 도안, 원본 페이지, 촬영 방식, 영역 bbox, 완전/부분 서명·일반 필기·서명 없음 라벨을 저장한다. 추론 업로드는 자동 저장하지 않는다. 데이터는 기본 `data/m04_d/consented/`에 로컬 저장하며 외부 전송하지 않는다. 개인정보 제거·이용 권한·목적·보관·철회를 안내한다. 동의 체크박스는 사전 선택하지 않는다.

수집 자료는 pending이며 `scripts/m04_d_review.py`에서 검수자와 최종 라벨을 명시해 승인/반려한다. 철회 ID와 비밀 토큰을 이용하면 로컬 샘플이 삭제된다. 파생 export는 철회 후 다시 생성해야 한다. 향후 이미 학습된 모델의 영향을 자동 제거하는 기능은 없다. 아직 실제 사용자 제출은 0건이다.

## 분할과 재학습 조건

공개 원본 페이지 ID는 제공되지 않아 작성자의 모든 원본 크롭을 같은 그룹으로 묶는다. 역사적 분할은 보존하며, 추가 작성자만 결정적으로 배정한다. 중복 제거·격리 후 계획 분할은 train 66명·1,798장, validation 28명·758장, test 18명·520장이다. 기존 라벨 31은 역사적 평가에는 보존하되 신규 품질 데이터에서는 중복 라벨 격리를 적용했다. 새 분할은 기존 비교 평가의 대체 결과가 아니다.

수집 export는 작성자·원본 페이지·파일 및 디코딩 픽셀 해시의 **전이적 연결 전체**를 같은 분할로 묶는다. 기존 고정 분할이 충돌하면 전체 그룹을 quarantine한다. 승인되지 않은 수집 자료는 학습에서 제외한다. 공개 자료도 proxy_writer_label이므로 독립 승인된 학습 데이터로 자동 전환하지 않는다. 신원 라벨의 동일성과 형태 라벨의 동일성을 구별해야 한다.

`audit.json`의 training_gate.ready=false를 유지한다. 실제 촬영 표본, 독립 검수한 유사 도안 음성, 원본 계보와 분할 감사, 비공개 최종 평가 집합이 부족하다. 충분성의 수치 기준은 아직 PM과 합의되지 않았다. 충분한 자료와 검수가 완료된 후 기존 고정 DINOv2 기반 구조·실험 설정을 재사용하는 단일 학습을 준비하며 새 아키텍처·반복 최적화는 하지 않는다. 이번 작업에서는 재학습을 시작하지 않았다.

## 재현

```sh
# 기존 프로젝트의 web / similarity / test / web-test 환경 사용
python scripts/m04_d_download.py
mkdir -p data/m04_d/source
tar -xf data/m04_d/401-420.rar -C data/m04_d/source
PYTHONPATH=src python scripts/m04_d_prepare.py
PYTHONPATH=src python scripts/m04_d_crops.py
PYTHONPATH=src python scripts/m04_d_export_collection.py
PYTHONPATH=src python -m sigmatch.web.app --port 8007
# 제출 자료를 직접 검수한 후에만 실행
python scripts/m04_d_review.py --record data/m04_d/consented/ID/record.json --reviewer reviewer01 --decision approved --label signature
# 검수·철회 후 export를 재생성
PYTHONPATH=src python scripts/m04_d_export_collection.py
PYTHONPATH=src python -m pytest -q
```

이미지는 Git에서 제외하며 출처·해시·metadata와 연구 결과는 저장한다. 검증 결과는 `artifacts/m04_d/tests.txt`를 따른다. PM은 신규 데이터의 인수, 독립 검수와 실제 촬영 수집, 재학습 충분성 기준을 검토해야 한다. 기본 모델 변경·배포는 하지 않았다.
