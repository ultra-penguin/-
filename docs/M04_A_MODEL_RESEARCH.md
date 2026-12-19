# M04-A 모델·데이터 출처 조사

조사일: 2026-12-19. 이번 단계는 로컬 형태 유사도 연구이며 신원·진위 판별을 구현하지 않는다. 아래 외부 논문의 정확도는 이번 엔진의 성능으로 인용하지 않았다. 실제 실행한 비용과 성능은 `M04_A_REPORT.md`와 원시 JSON을 따른다.

| 후보 | 구조·학습 데이터 | 코드·가중치 조건 및 접근 | 이번 선택 |
| --- | --- | --- | --- |
| Dey SigNet / Siamese CNN | 공유 CNN 두 분기, contrastive loss, 155×220 입력. 원 논문의 서명 데이터에서 거리 학습 | [논문](https://arxiv.org/abs/1707.02131), [저자 코드](https://github.com/sounakdey/SigNet). 공개 코드만으로 사용 가능한 가중치의 이용 조건까지 확정하지 못함. 옛 Keras 실행 환경 필요 | 미실행. 재학습 금지 조건에서 우선순위 낮음 |
| Hafemann SigNet | CNN 5층 + FC 2층, 2048차원. GPDS 300–881 작성자로 특징 학습. 같은 이름이지만 Dey의 Siamese SigNet과 다른 모델 | [공식 저장소](https://github.com/luizgh/sigver), [구조](https://github.com/luizgh/sigver/blob/master/sigver/featurelearning/models/signet.py). 코드 BSD-3-Clause, 공식 Google Drive 가중치 공개. 제공자가 GPDS 학습 모델의 비상업적 이용 제한을 명시 | **선정·실행**. 이번 PM 승인 범위의 비상업 연구용 PoC에 한정. 새 기준마다 SVM을 학습하는 공식 예제 대신 동결 임베딩의 cosine만 사용하므로 논문의 성능을 재현했다고 주장하지 않음 |
| Hafemann SigNet-F | 위 구조에 위조 학습 목적 추가 | 같은 저장소에 별도 가중치 링크. GPDS 이용 제한 동일 | 미실행. 비용과 제약이 비슷하며 진위 판별 특화 목적이 이번 목표와 차이 |
| Triplet Signature Embedding | 공유 임베딩 CNN + anchor/positive/negative triplet loss, Chainer 기반 | [연구 설명](https://hannesrantzsch.de/projects/signature-embedding/), [재구현](https://github.com/hrantzsch/signature-embedding). GPL-3.0 코드이며 재구현은 미완성 상태. 이번 조사에서 출처·조건·재현 환경을 함께 만족하는 공개 체크포인트를 확보하지 못함 | 미실행. 추후 독립적인 학습 실험의 후보 |
| ImageNet ResNet-18 | residual CNN, ImageNet-1K 사전학습, 분류기 제거 후 512차원 | [공식 모델](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18/): 11.69M 파라미터, 44.7MB, 1.81GFLOPS. 이는 문서의 비용이며 CPU 지연 측정치가 아님. [Torchvision](https://github.com/pytorch/vision#pre-trained-model-license)은 코드 라이선스와 별도로 학습 데이터 유래 가중치 조건 확인 책임을 명시 | 미실행. 가중치에 Apache-2.0이 명시된 DINOv2를 대안으로 우선 선정 |
| DINOv2-Small | ViT-S/14, CLS 384차원. LVD-142M에 self-distillation으로 학습된 범용 시각 특징 | [Meta 모델 카드](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md), [공개 체크포인트](https://huggingface.co/facebook/dinov2-small). Apache-2.0. safetensors 제공, 약 22.1M 파라미터 | **선정·실행**. 서명 특화 학습 없이 CPU 추론 가능. 학습 데이터 개별 항목과 평가 서명의 중복 여부까지 입증할 수는 없음 |

## 가중치 고정과 로컬 실행

- SigNet 공식 원본: Google Drive ID `1l8NFdxSvQSLb2QTv71E6bKcTgvShKPpx`, SHA-256 `9f23129c55e308f8409741508107286dc61296abd3891953c3ae030bca4fb931`.
- 오래된 PyTorch 원본의 해시를 확인한 뒤 준비 스크립트에서 한 번만 역직렬화하여 safetensors로 변환한다. 웹 런타임은 pickle을 읽지 않는다. 변환 결과 해시도 설정 파일에 고정했다.
- DINOv2 Hugging Face revision: `ed25f3a31f01632728cabb09d1542f84ab7b0056`. 가중치 SHA-256 `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`.
- `scripts/m04_a_models.py`만 가중치를 다운로드한다. 추론 시 다운로드·외부 API 호출·사용자 이미지 전송은 없다. DINOv2 로더도 `local_files_only=True`를 사용한다.
- SigNet 코드 고지는 `docs/licenses/SIGVER_LICENSE.txt`에 보존했다. 사용 범위 확대 시 코드 라이선스만 보고 가중치의 상업 이용을 허용하지 않는다.

## 데이터 선정

[Offline Handwriting Signature, DOI 10.17632/ghvhwcpkbg.1](https://data.mendeley.com/datasets/ghvhwcpkbg/1)을 사용한다. jafar majidpour, Fatih Özyurt, mohammed Hussein Abdalla, Tarik A. Rashid가 공개한 CC BY 4.0 데이터다. 원 페이지는 420명, 각 30회 종이에 반복 작성한 12,600개 이미지와 수집·크롭 절차를 설명한다. 실제 재작성 데이터로 활용하되 파일의 작성자 라벨을 독립적으로 신원 확인한 것은 아니다. 원본은 `1-100.rar`이며 제공된 체크섬 `8a62f95bd80a90399ddd7d23e3d63f665c69db1afe0c37dfd52a55ea537ddde6`을 확인했다. 원본과 파생 검토 이미지는 위 저자·출처·라이선스를 따른다.

대안 [BME1](https://www.aut.bme.hu/Pages/ResearchEn/Signature/Resources)은 연구용 공개 조건을 명시하지만 HTTP·HTTPS 서버에 각각 제한 시간 내 연결되지 않아 사용하지 않았다. CEDAR의 제3자 미러는 다운로드 가능 여부와 데이터 이용 허락을 동일시할 수 없어 이번 평가에서 제외했다. HanSig·GPDS 등의 별도 신청·서명·메일 발송은 수행하지 않았다.
