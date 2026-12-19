# 인계 모델·가중치 설치

인계 저장소에는 모든 모델 바이너리, 실제 서명 이미지·크롭·데모 스크린샷을 제외한다. 최소 실행은 Exact `sift`, Similarity `classical`이며 가중치가 필요 없다. 기존 학습을 다시 실행해서 누락 가중치를 만들지 않는다.

## 선택 모델의 의존성

checkout 루트에서 기본 설치에 다음을 추가한다.

```sh
source .venv/bin/activate
python -m pip install -e '.[similarity,similarity-eval]'
```

기존 macOS 신경망 환경의 고정 버전은 `requirements-m04-c-lock.txt`와 `requirements-similarity-lock.txt`에 있다. 설치 과정에서는 패키지 다운로드가 발생하지만 로컬 Similarity 추론은 외부 추론 API·자동 가중치 다운로드를 사용하지 않는다. CPU 추론이며 Apple MPS는 과거 학습 환경 기록이다.

| 모델 선택값 | 별도 필요한 파일 | 준비 방법 |
|---|---|---|
| Exact `sift` | 없음 | 기본 설치 |
| Similarity `classical` | 없음 | 기본 설치 |
| Exact `sift-lightglue` | 공식 SIFT LightGlue | 아래 공식 설치·캐시 |
| `dinov2` | DINOv2-Small 전체 디렉터리 | 고정 revision의 공식 다운로드 |
| `signet` | `models/signet.safetensors` | 이용 조건을 확인한 연구 환경에서만 공식 체크포인트 변환 |
| `metric` | `artifacts/m04_c/metric.safetensors` | 프로젝트 소유자가 별도 승인한 기존 파일 전달 |
| `enhanced` | DINOv2 + `artifacts/m04_e/projection.safetensors` | 공식 encoder + 별도 승인한 기존 M04-E Head |
| `hybrid-enhanced` | DINOv2 + R1 Head + M04-E Head | 위 파일과 `artifacts/m04_c_r1/projection.safetensors` |
| `hybrid-classical` | DINOv2 + R1 Head | encoder와 기존 R1 Head |

R1 단독은 HTTP 모델 선택 목록에 없다. Hybrid는 검색 API에서만 지원한다. 모델은 선택 시 lazy 로드하므로 health 정상과 모델 사용 가능은 다르다. 파일 누락·해시 오류는 503이 될 수 있고 자동 fallback은 없다.

## DINOv2 공식 Encoder

```sh
python scripts/m04_a_models.py
```

스크립트는 `facebook/dinov2-small`의 revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`에서 `config.json`, `model.safetensors`, `preprocessor_config.json`, `README.md`를 `models/dinov2-small/`에 다운로드하고 가중치 해시를 검사한다. 학습은 수행하지 않는다. 오프라인에서는 동일 revision 파일을 별도 전달받아 같은 디렉터리에 배치한다. 설정 JSON도 필요하므로 safetensors 파일만 복사하지 않는다.

## 승인된 프로젝트 Head 설치

프로젝트 소유자가 수신자·용도에 맞게 배포를 승인한 기존 파일을 별도 보안 채널로 받아 아래 위치에 복사한다. 이 저장소는 다운로드 URL·접근 권한을 제공하지 않으며, 승인이 없으면 해당 모델을 사용할 수 없다. 가중치 사용을 위한 내부 승인과 외부 재배포 허가는 별개다.

```sh
mkdir -p artifacts/m04_c artifacts/m04_c_r1 artifacts/m04_e
cp /approved-assets/metric.safetensors artifacts/m04_c/metric.safetensors
cp /approved-assets/r1-projection.safetensors artifacts/m04_c_r1/projection.safetensors
cp /approved-assets/m04-e-projection.safetensors artifacts/m04_e/projection.safetensors
```

`/approved-assets`는 예시 경로다. 필요한 모델 파일만 설치한다. 서버 모델 캐시를 갱신하려면 서버를 재시작한다. `DELETE /api/similarity/cache`는 특징 캐시만 비운다.

| 로컬 파일 | 고정 SHA-256 |
|---|---|
| `models/dinov2-small/model.safetensors` | `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1` |
| `models/signet.safetensors` | `c6d3a7dac86a51f6a03004423ca3e2615f9a2c0fc2c317c8f7fe3816a8d9e859` |
| `artifacts/m04_c/metric.safetensors` | `a54297c034724ec9895266ceb906c18b4f97d375043257cbcfa1c9718be3cb4d` |
| `artifacts/m04_c_r1/projection.safetensors` | `3cd1c1637c1f10e2a37f8875764c4289e568f0610e74436043888cb48ed8d3f0` |
| `artifacts/m04_e/projection.safetensors` | `90aecc921cfe7733f6fa1bd9bc9cb7ac991dd9ab5a545652be16ab728533f3f2` |

POSIX 환경에서는 `shasum -a 256 파일경로`로 확인한다. 로더도 정해진 해시를 검사하며 임의 파일을 받기 위해 설정 해시·임계값을 변경하지 않는다. `src/sigmatch/similarity/default.json`, `artifacts/m04_e/frozen-config.json`, `artifacts/m04_c_r1/frozen-config.json`, `artifacts/m04_f/policy.json`은 이번 승인 기준 그대로다.

## SigNet 연구용 준비

기존 출처 기록은 GPDS 학습 모델의 비상업 연구용 제한을 명시한다. 해당 모델이 필요한 담당자는 원 제공자의 현재 이용 조건과 조직의 사용 허가를 확인한 후에만 실행한다.

```sh
python scripts/m04_a_models.py --research-signet
```

이 명령은 DINOv2도 준비하고 공식 SigNet 원본을 고정 해시로 확인한 뒤 로컬 safetensors로 변환한다. 원본의 오래된 pickle 형식 때문에 변환에서 `weights_only=False`를 사용하므로 제공 코드의 고정 출처·해시 검사를 유지하고 임의 체크포인트를 입력하지 않는다. SigNet 파일은 이 저장소로 commit/push하지 않는다.

## Exact LightGlue

```sh
python -m pip install -e '.[lightglue]'
```

공식 코드 commit은 `5a650c444718caffc2669dc0094cde908f42dd73`으로 고정되어 있다. 최초로 `sift-lightglue`를 선택하면 공식 loader가 가중치를 다운로드할 수 있다. 오프라인에서는 `TORCH_HOME`을 지정하고 그 아래 `hub/checkpoints/sift_lightglue_v0-1_arxiv.pth`를 사전 배치한다. 다운로드 URL·파일 크기·SHA-256은 [provenance](../artifacts/model_provenance.json)에 있다. SHA-256은 `5b52b8d9982d43532dc042606b346bb9594c9f5a4bd6f64362c63866287b4ac0`이다. SIFT는 이 설치 없이도 동작한다.

## 권한·데이터 경계

모델 카드와 당시 출처 기록: [Metric](../artifacts/m04_c/MODEL_CARD.md), [R1](../artifacts/m04_c_r1/MODEL_CARD.md), [M04-E](../artifacts/m04_e/MODEL_CARD.md), [모델 조사](M04_A_MODEL_RESEARCH.md), [Exact 의존성](MODELS_AND_LICENSES.md). DINOv2 라이선스 사본과 출처도 보존한다. 프로젝트에서 생성한 가중치의 별도 배포 조건은 소유자가 결정해야 하므로 이번 Git 인계에서는 함께 제외했다. 여기에 설치 경로를 제공하는 것은 재배포 권한의 부여가 아니다.

실제 서명 데이터는 API 기능 확인에 필요하지 않다. 별도 성능 회귀에 필요한 데이터는 데이터 관리자의 승인 아래 `data/`에 두고 Git에 추가하지 않는다. 공개 데이터의 출처·변경·라이선스 고지는 기존 모델 카드에 유지하되, 이 인계는 원본 파일을 재배포하지 않는다. 추가 학습은 금지하며 과거 `*_train.py`는 실행 절차에 포함하지 않는다.
