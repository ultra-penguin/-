# DINOv2 Signature Projection R1 — 실험 가중치

서명의 **형태 유사도**를 위한 실험 모델이다. 운영 승인 전이며 웹 모델 목록과 기본 백엔드에 추가하지 않았다.

- Encoder: `facebook/dinov2-small`, revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`, Apache-2.0. 전체 동결, 재학습·부분 fine-tuning 없음.
- Encoder SHA-256: `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`.
- 입력: 기존 170×242 정규화 캔버스를 흰색 정사각형에 letterbox, 224×224, 3채널·ImageNet 정규화. CLS와 patch token 2×4 평균 풀링을 결합한 3,456차원 특징.
- Head: LayerNorm → Linear(3456,256) → GELU → Linear(256,128) → L2 정규화. 학습 파라미터 924,800개. 비교 점수 `(cosine+1)/2`는 동일인 확률이 아니다.
- `projection.safetensors`는 **신규 Head 가중치만** 포함한다. Encoder는 기존 준비 스크립트로 고정 revision을 별도로 확보한다. Encoder 체크섬과 Head 체크섬 모두 검사한다.
- Head SHA-256: `3cd1c1637c1f10e2a37f8875764c4289e568f0610e74436043888cb48ed8d3f0`.
- 학습: 실제 반복 스캔 54명·1,463장, 작성자 분리, 픽셀 중복 제거·교차 라벨 격리, 원본과 두 고정 증강 view, SupCon + 0.25×batch-hard triplet. 24×20 step, 최종 epoch, 1회 실행.
- 데이터: *Offline Handwriting Signature*, jafar majidpour, Fatih Özyurt, mohammed Hussein Abdalla, Tarik A. Rashid. [DOI 10.17632/ghvhwcpkbg.1](https://data.mendeley.com/datasets/ghvhwcpkbg/1), CC BY 4.0. 중복 제거·정규화·증강·특징 추출·학습을 수행했다. 출처·저자·라이선스·변경 표시를 유지한다.
- 사전학습 출처: [모델 카드](https://huggingface.co/facebook/dinov2-small), [상위 LICENSE](https://github.com/facebookresearch/dinov2/blob/main/LICENSE). 라이선스 사본과 확인 기록은 `DINOv2-LICENSE.txt`, `sources.json`. 신규 Head의 별도 배포 조건은 프로젝트 소유자가 결정하며 데이터 출처 표시와 외부 의존성 조건을 유지한다.
- SigNet 가중치는 초기화·교사·증류에 사용하지 않았다. 기존 SigNet 비교 결과의 연구용 이용 조건은 그대로 유지한다.

주 평가점(검증 FPR 예산 5%)의 독립 Pair Recall 85.03%, F1 0.8452, **FPR 14.52%로 운영 조건 실패**. 사전 정의 보조점(검증 FPR 예산 1%)은 Recall 70.06%, F1 0.7986, FPR 4.84%이나 최강 기존 모델 대비 유의미한 개선은 확정하지 못했다. 보조점으로 운영 선택을 바꾸지 않았다.

작성자 라벨은 형태 정답의 대용이며 독립 형태 검수 라벨이 없다. 실제 촬영 데이터·일반 필기 음성·검수된 유사 도안 음성이 부족하다. 19장 검색 평가는 반복 스캔 합성 문서이며 실제 촬영 성능이나 사진 단위 FPR을 입증하지 않는다. 기존에 결과가 공개된 작성자 holdout이므로 새 비공개 외부 평가를 대체하지 못한다.

상세 결과와 PM 요청은 `docs/M04_C_R1_REPORT.md`, 수치는 `comparison.json`, 사전 고정 임계값은 `thresholds.json`에 있다. 실험 Adapter는 `scripts/` 내부에만 있다.
