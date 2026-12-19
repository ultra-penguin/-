# M04-E DINOv2 약지도 서명 모델

- 목적: 작성자 라벨을 약한 Metric Learning 신호로 사용하는 로컬 연구용 비교·검색.
- 구조: M04-C-R1 그대로. 동결 DINOv2-Small, CLS+2×4 grid, 3456→256→128 Head(924,800개 파라미터), 정규화 임베딩. 새 구조 없음.
- Head 파일: `projection.safetensors`. SHA-256 `90aecc921cfe7733f6fa1bd9bc9cb7ac991dd9ab5a545652be16ab728533f3f2`.
- Encoder SHA-256: `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`. 별도의 로컬 `models/dinov2-small` 필요. DINOv2의 기존 Apache 2.0 라이선스는 [보존 파일](../m04_c_r1/DINOv2-LICENSE.txt) 참고.
- 데이터: CC BY 4.0 [Offline Handwriting Signature v1](https://data.mendeley.com/datasets/ghvhwcpkbg/1), DOI 10.17632/ghvhwcpkbg.1. 저자 jafar majidpour, Fatih Özyurt, mohammed Hussein Abdalla, Tarik A. Rashid. 중복 격리·전처리·촬영 유사 augmentation·Head 학습 수행. 작성자별 약지도 라벨이며 시각적 형태 정답 아님.
- 학습: 기존 1,463장+신규 335장, 작성자 66명. 신규 검증 작성자 7명·187장으로 Early Stopping. 단일 warm-start 실행, 9 epoch 종료·5 epoch 선택. 미검수 크롭 1,824개와 65개 형태 비교 관계 제외.
- 평가: 고정 작성자 기반 353쌍. 검증 FPR 예산 5%에서 Recall 76.65%, F1 0.8285, 실제 FPR 7.53%. 합성 검색 Recall 78.95%. 기존 R1 대비 Pair F1 개선 실패. 전체 비교와 제한은 [보고서](../../docs/M04_E_REPORT.md) 참고.
- 판정: 연구용 선택 연결만 승인. 동일인·진위 확률이나 실제 형태 일치 보증이 아니다. 실제 촬영·인구집단 일반화·운영·상용 정확도 승인 없음. 기본 모델로 승격하지 않음.
- 로드: `SimilarityMatcher('enhanced')`는 `artifacts/m04_e/frozen-config.json`과 해시를 검사하고 CPU에서 필요할 때만 로드한다. 기본 Classical·기존 설정은 유지한다.
