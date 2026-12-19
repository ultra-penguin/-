# Metric CNN v1

서명의 **형태 유사도** 실험 모델이다. 작성자 인증이나 서명 진위 감정용이 아니다.

- 구조: 동일 가중치 CNN, Conv/BN/ReLU/Pool 4단, 공간 풀링 4×8, Linear 128, L2 정규화.
- 입력: 기존 Similarity 정규화 캔버스를 192×128로 resize한 흑백 잉크.
- 비교: cosine, UI 점수 `(cosine+1)/2`. 동일인 확률이 아니다.
- 학습: 외부 사전학습 가중치 없이 무작위 초기화, Supervised Contrastive Loss.
- 데이터: *Offline Handwriting Signature*, jafar majidpour, Fatih Özyurt, mohammed Hussein Abdalla, Tarik A. Rashid. DOI: [10.17632/ghvhwcpkbg.1](https://data.mendeley.com/datasets/ghvhwcpkbg/1), CC BY 4.0. 정규화·증강·학습에 사용했다. 데이터 배포 시 저자·출처·라이선스·변경 표시를 유지한다.
- 학습 가중치: 이 프로젝트에서 신규 생성. SigNet/GPDS 및 DINOv2 가중치를 초기화·교사·증류에 사용하지 않았다. 외부 사전학습 가중치의 이용 제한을 승계하는 의존성은 없다. 신규 코드/가중치의 별도 배포 라이선스는 프로젝트 소유자가 결정해야 한다.
- PyTorch BSD, OpenCV Apache-2.0, NumPy BSD, safetensors Apache-2.0 라이브러리 사용. 기존 SigNet 연구용 이용 제한은 계속 별도 적용한다.
- 데이터 분할·개별 원본 해시: `datasets/m04_c/manifest.json`.
- 학습 설정: `datasets/m04_c/train.json`. 가중치 SHA-256·파라미터 수·학습 이력: `training.json`.
- 수치·실패 사례·촬영 도메인 한계: `comparison.json`, `*-evaluation.json`, `docs/M04_C_REPORT.md`.

실제 일반 손글씨 음성, 검수된 유사 도안 및 실제 촬영 데이터가 부족하다. 동일 작성자 라벨은 형태 유사성의 대용 정답이며 사람의 형태 검수 합의를 대체하지 않는다.
