# ICHS 2026 · Waste Classification ♻️

**사진 속 쓰레기를 분류하는 AI를 직접 완성해 보는 고등학생 실습 자료입니다.**
Python 함수·반복문을 알고 있으면 시작할 수 있습니다. 미분 공식을 외울 필요는 없습니다.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/K0ykwon/ICHS-2026-Waste-Classification/blob/main/notebooks/01_workshop.ipynb)

> 이 저장소는 **미완성 학생용 템플릿**입니다. 처음 실행하면 `NotImplementedError: E01 ...`이 나오는 것이 정상입니다. `waste_lab/exercises.py`의 TODO를 완성하거나, Colab에서 해당 실습 셀을 채워 주세요. 완성된 정답은 [instructor/solutions.py](instructor/solutions.py)에 별도로 있습니다.

## 무엇을 만들까요?

한 사진에서 대표 물체 하나를 다음 6가지로 분류합니다.

| 코드 라벨 | 의미 | 구분할 때 주의할 점 |
|---|---|---|
| `cardboard` | 판지·상자 | 얇은 종이와 구분 |
| `glass` | 유리 | 투명 플라스틱과 혼동 가능 |
| `metal` | 금속 | 캔을 포함하지만 캔 전용 라벨은 아님 |
| `paper` | 종이 | 판지와 구분 |
| `plastic` | 플라스틱 | 병·용기 등 다양한 모양 |
| `trash` | 기타 | 모든 종류의 일반쓰레기를 대표하는 것은 아님 |

재질 분류 실습이며, 지역별 분리배출 규칙이나 오염 여부를 판정하는 서비스는 아닙니다. 여러 물체가 섞인 사진에서 각 물체를 찾는 **객체 탐지**와도 다릅니다.

## 가장 쉬운 시작: Colab

1. 위 **Open In Colab**을 눌러 노트북을 엽니다.
2. 자신의 Drive에 사본을 저장합니다. 그래야 수정한 답안이 남습니다.
3. 런타임 유형에서 GPU를 사용할 수 있으면 선택합니다. CPU로도 기본 실습이 가능합니다.
4. 노트북을 위에서 아래로 실행하고 E01~E05를 채웁니다.
5. 확인 셀을 통과하면 작은 MobileNet으로 3 epoch 학습합니다.
6. 결과를 [학생 활동지](docs/WORKSHEET.md)에 기록합니다.

Colab은 처음에 저장소·데이터·사전학습 가중치를 내려받으므로 인터넷이 필요합니다. GPU 제공 여부와 속도는 계정·시간대에 따라 달라집니다. 정확도나 실행 시간을 보장하지 않습니다.

**답안 저장 위치:** Colab에서는 노트북 셀에 작성한 답이 노트북 사본에 저장됩니다. `exercises.py` 원본은 바뀌지 않습니다. 터미널에서 다시 실행하려면 답을 그 파일에도 옮기세요. 런타임의 `outputs/`는 종료 후 사라질 수 있으므로 결과 저장 셀도 실행하세요.

## 로컬 PC에서 시작하기

검증 환경: Python 3.12, PyTorch 2.5.1 CPU, torchvision 0.20.1, timm 1.0.22. Python 3.10 이상 권장.

```bash
git clone https://github.com/K0ykwon/ICHS-2026-Waste-Classification.git
cd ICHS-2026-Waste-Classification
python -m venv .venv
```

환경 활성화는 운영체제에 맞게 **하나만** 실행합니다.

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate
```

설치와 다운로드:

```bash
python -m pip install --upgrade pip
# Windows/Linux CPU: 먼저 가벼운 CPU용 PyTorch를 설치합니다.
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python scripts/download_data.py
```

macOS에서는 CPU wheel 인덱스 설치 줄 대신 `python -m pip install torch torchvision`을 사용하세요. NVIDIA GPU용 설치는 [PyTorch 공식 설치 안내](https://pytorch.org/get-started/locally/)를 따르세요. Colab에서는 기존 torch/torchvision을 유지하고 `requirements-colab.txt`만 설치합니다.

## 학생이 채우는 부분

수정 파일: **[waste_lab/exercises.py](waste_lab/exercises.py)**. 각 함수의 docstring에 입력·출력 shape와 힌트가 있습니다. `raise NotImplementedError(...)`를 지우고 구현하세요.

| 번호 | 과정 | 구현 내용 | 완료 확인 |
|---|---|---|---|
| E01 | 기본 | 특징을 6개 점수로 바꾸는 선형 층 | `[4,8] → [4,6]` |
| E02 | 기본 | 다중 클래스 분류 손실 | 정답에 높은 점수를 주면 작은 loss |
| E03 | 기본 | gradient 초기화·예측·손실·역전파·갱신 | 가중치가 실제로 변경됨 |
| E04 | 기본 | 사진별 최대 점수 클래스 선택 | `[B,C] → [B]` |
| E05 | 기본 | 정확도 계산 | 4개 중 3개 정답이면 0.75 |
| E06 | 선택 | 작은 CNN 직접 구성 | `[B,3,H,W] → [B,6]` |
| E07 | 심화 | 재질별 Gaussian mixture 학습 | 재질당 모델 한 개 |
| E08 | 심화 | 혼합밀도 점수로 재질 예측 | 사진당 클래스 한 개 |

```bash
# 기본 TODO 확인: 다운로드/GPU 불필요
python -m waste_lab.check
# E06~E08까지 확인
python -m waste_lab.check --advanced
```

이 확인은 최소 동작 검사입니다. 통과했다고 실제 사진 정확도가 높은 것은 아닙니다.

## 학습 → 평가 → 내 사진 예측

E01~E05 완성 후:

```bash
python -m waste_lab.train --architecture mobilenet --epochs 3 --output outputs/mobilenet
python -m waste_lab.predict outputs/mobilenet/model.pt my_photo.jpg
```

`epoch`는 학습 사진을 한 번씩 보는 단위입니다. 기본 배치 크기는 32이며 메모리가 부족하면 `--batch-size 8`을 추가합니다. 기존 `--output` 경로는 덮어쓸 수 있으므로 비교 실험마다 다른 경로를 사용하세요.

| 출력 | 내용 |
|---|---|
| `outputs/mobilenet/model.pt` | 본체와 분류기 가중치, 클래스 순서, 전처리 설정 |
| `outputs/mobilenet/metrics.json` | epoch별 검증 성능, 선택 epoch, 테스트 정확도·Macro-F1·혼동행렬 |

학습 데이터로 가중치를 바꾸고, **검증 Macro-F1**이 가장 높은 epoch를 선택한 뒤 테스트합니다. `confusion_matrix`의 행은 실제 재질, 열은 예측 재질이며 위 클래스 표 순서입니다.

모델은 Softmax 점수도 출력하지만 이 값이 실제 정답 확률로 보정되어 있다는 뜻은 아닙니다.

## 확장 1: CNN과 ViT, 그리고 모델 크기

| 옵션 | 모델 | 특징 | 확대 옵션 |
|---|---|---|---|
| `mobilenet` | MobileNetV3-Small | 작은 CNN | `mobilenet_large` |
| `efficientnet` | EfficientNet-B0 | 효율을 고려한 CNN | `efficientnet_b2` |
| `mobilevit` | MobileViT-XXS | CNN + Transformer | `mobilevit_s` |
| `deit` | DeiT-Tiny | ViT | `deit_small` |
| `tiny_cnn` | 학생이 만든 CNN | E06 필요, 무작위 초기값 | 해당 없음 |

```bash
python -m waste_lab.train --architecture efficientnet --epochs 3 --output outputs/b0
python -m waste_lab.train --architecture efficientnet_b2 --epochs 3 --output outputs/b2
```

공통 입력은 224×224입니다. 사전학습 모델의 본체는 고정하고 **분류기만 학습**합니다. `tiny_cnn`만 전체 파라미터를 처음부터 학습합니다. 따라서 TinyCNN과 사전학습 모델은 출발점이 같지 않습니다. 확대 모델의 사전학습 방법도 서로 다를 수 있습니다.

`parameters`는 전체 모델 크기, `trainable_parameters`는 이번에 학습한 부분입니다. 작은 분류기만 학습했다고 전체 모델이 그만큼 작아지는 것은 아닙니다. 크기를 늘리면 정확도가 반드시 오르지는 않습니다.

## 확장 2: MoG로 재질 안의 여러 모양 표현하기

MoG(Mixture of Gaussians)는 데이터를 여러 종 모양 분포의 혼합으로 표현합니다. 플라스틱 안에도 서로 다른 외형이 있다는 생각에서 출발합니다.

```bash
# E07~E08까지 완성한 뒤
python -m waste_lab.cluster outputs/mobilenet/model.pt --components 2 --output outputs/mog_k2.json
```

제공 코드가 특징 추출 → TRAIN에서만 표준화·PCA(16차원)를 처리합니다. 학생은 재질별 MoG를 학습하고, 사진이 어느 재질의 분포에 더 잘 맞는지 비교합니다. 클래스 정답을 사용하므로 완전한 비지도 분류는 아닙니다. 군집 번호 자체가 ‘병’이나 ‘봉투’라는 이름도 아닙니다.

처음에는 components=1과 2만 비교하고, 검증 결과로 선택하세요. 반복해서 테스트 결과만 보고 설정을 고르지 않습니다. MoG가 선형 분류기보다 낮게 나와도 정상적인 실험 결과입니다.

## 수업 구성

| 시간 | 활동 |
|---|---|
| 0~15분 | 사진·정답·특징·학습/검증/테스트 이해, 환경 준비 |
| 15~40분 | E01~E05 구현과 확인 |
| 40~65분 | MobileNet 학습, 혼동행렬·실패 사진 관찰 |
| 65~90분 | 모델 하나를 바꾸고 결과 발표 |
| 추가 40~60분 | E06 또는 E07~E08, 모델 확대 실험 |

시간이 부족하면 모델 네 개를 한 사람이 모두 돌리지 말고 모둠별로 나눠 비교합니다. 자세한 진행은 [교사용 안내](instructor/TEACHER_GUIDE.md)를 참고하세요.

## 파일 안내

```text
waste_lab/exercises.py          학생 TODO 8개
waste_lab/train.py              학습·검증·저장 루프 (제공)
waste_lab/common.py             모델·전처리·데이터 로더 (제공)
waste_lab/check.py              TODO 자체 확인
waste_lab/predict.py            사진 한 장 예측
waste_lab/cluster.py            MoG 실험 실행 틀
notebooks/01_workshop.ipynb     Colab용 실습 노트북
instructor/solutions.py         교사용 정답
instructor/TEACHER_GUIDE.md      진행·힌트·평가 기준
docs/WORKSHEET.md               학생 활동지
docs/CONCEPTS.md                용어·shape·학습 흐름 설명
docs/TROUBLESHOOTING.md         자주 생기는 오류
docs/REFERENCE_RESULTS.md       이전 실험 결과와 조건
```

## 데이터와 출처

[TrashNet](https://github.com/garythung/trashnet)의 2,527장 중 픽셀 중복·서로 다른 라벨의 동일 이미지를 제외한 **2,521장**을 사용합니다. 고정 분할은 학습 **1,764**, 검증 **378**, 테스트 **379**장입니다. 원본 이미지·사전학습 가중치는 이 저장소에 올리지 않고 실행 시 공식 배포처에서 내려받습니다.

사진 대부분이 단순한 배경 위의 물체이므로, 수업 정확도와 실제 거리·교실 사진 정확도는 다를 수 있습니다. 입력 전처리·픽셀 해시·분할 목록은 `data/`에서 확인할 수 있습니다.

- 모델 구현: [timm](https://github.com/huggingface/pytorch-image-models)
- 딥러닝: [PyTorch](https://pytorch.org/)
- 군집: [scikit-learn GaussianMixture](https://scikit-learn.org/stable/modules/generated/sklearn.mixture.GaussianMixture.html)
- 교육용 코드: [MIT License](LICENSE). 외부 데이터와 모델 가중치는 각 원저작자의 별도 라이선스를 따릅니다.

교사용 정답은 공개되어 있으며 접근 통제된 시험 자료가 아닙니다. 학생에게 먼저 직접 구현하고 힌트를 단계적으로 보도록 안내하세요.
