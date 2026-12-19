# 모델·가중치 출처 및 라이선스

| 구성 | 출처 | 라이선스 / 이번 사용 |
|---|---|---|
| OpenCV SIFT / BFMatcher / RANSAC | [OpenCV 저장소](https://github.com/opencv/opencv), [4.x LICENSE](https://github.com/opencv/opencv/blob/4.x/LICENSE) | Apache-2.0, 가중치 없음. 실제 설치 opencv-python 4.14.0.94 |
| RootSIFT 전처리 | L1 정규화→제곱근→L2 정규화; [공식 LightGlue SIFT 구현](https://github.com/cvg/LightGlue/blob/5a650c444718caffc2669dc0094cde908f42dd73/lightglue/sift.py)과 동일한 descriptor 정규화 | 별도 학습 가중치 없음 |
| LightGlue 코드 | [cvg/LightGlue](https://github.com/cvg/LightGlue/tree/5a650c444718caffc2669dc0094cde908f42dd73), [LICENSE](https://github.com/cvg/LightGlue/blob/5a650c444718caffc2669dc0094cde908f42dd73/LICENSE) | Apache-2.0, commit 고정 설치 |
| SIFT LightGlue 가중치 | [공식 v0.1_arxiv Release](https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/sift_lightglue.pth) | 공식 README 기준 Apache-2.0. CPU 실행, 재학습·파인튜닝 없음 |
| PyTorch / TorchVision | [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE), [TorchVision](https://github.com/pytorch/vision/blob/main/LICENSE) | BSD 계열 라이선스; 설치 버전은 lock 및 평가 환경에 기록 |
| SuperPoint | [공식 LightGlue 라이선스 설명](https://github.com/cvg/LightGlue#license) | 별도 제한적 라이선스 적용. 이번 M01의 선택 실험에서 제외; 어댑터·실행 결과 없음 |

LightGlue 논문: [Lindenberger et al., ICCV 2023](https://arxiv.org/abs/2306.13643). LightGlue의 일반 이미지 매칭 사전학습 모델을 사용했으며 서명 전용으로 학습된 모델은 아닙니다.

실제로 사용한 가중치의 byte 수, SHA-256, URL, cache 파일명은 [model_provenance.json](../artifacts/model_provenance.json)에 기록했습니다. 모델 바이너리는 Git에 포함하지 않습니다. 공식 loader가 처음 다운로드하고 이후 로컬 PyTorch 캐시를 읽습니다. 버전/해시는 재현 확인용이며 이미지 업로드 과정은 없습니다.

`requirements-lock.txt`는 직접·간접 의존성 버전과 LightGlue Git commit을 고정합니다. 공식 패키지가 가져오는 시각화 등 간접 의존성도 포함되며 별도의 서비스나 인프라는 사용하지 않습니다. 오픈소스 구성 요소의 전체 재배포 조건은 각 원문 라이선스를 따릅니다. 본 프로젝트는 해당 라이선스를 서명 인증 성능 보장으로 해석하지 않습니다.
