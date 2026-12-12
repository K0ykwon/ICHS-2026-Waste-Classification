# ICHS 2026 · Waste Classification ♻️

**사진 속 쓰레기를 분류하는 AI를 혼자 만들어 보는 프로젝트입니다.** 별도 강의 없이 이 문서와 노트북을 순서대로 따라갈 수 있습니다. Python 함수·반복문을 조금 알고 있다면 시작할 수 있습니다.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/K0ykwon/ICHS-2026-Waste-Classification/blob/main/notebooks/01_workshop.ipynb)

**처음에는 완성된 정답 코드로 실행해 보세요.** 결과를 확인한 다음 핵심 함수 8개를 직접 채워 봅니다. 모든 문제의 [정답과 풀이](docs/SOLUTIONS.md)를 공개했으니 막히면 바로 참고해도 됩니다. 시험이나 제출 과제가 아닙니다.

## 1. 무엇을 만들까요?

한 사진의 대표 물체 하나를 판지(`cardboard`), 유리(`glass`), 금속(`metal`), 종이(`paper`), 플라스틱(`plastic`), 기타(`trash`) 중 하나로 분류합니다. `metal`은 캔보다 넓은 범주입니다. 여러 물체의 위치를 찾거나 지역별 분리배출 규칙을 판단하는 기능은 아닙니다.

사진은 숫자 배열이고, 모델은 그 배열에서 특징을 추출한 뒤 재질별 점수를 계산합니다. 예를 들어 점수가 `[0.1, 0.2, 0.0, 0.3, 2.1, -0.4]`라면 가장 큰 값의 위치인 4번, 즉 플라스틱을 선택합니다.

## 2. Colab에서 시작하기 — 설치가 익숙하지 않다면 추천

1. 위 **Open In Colab** 버튼을 누릅니다.
2. **파일 → Drive에 사본 저장**으로 자신의 노트북을 만듭니다.
3. 첫 번째 준비 셀부터 왼쪽 실행 버튼을 누릅니다. 실행이 끝난 뒤 다음 셀로 이동합니다.
4. 데이터 준비와 **완성 코드 실행**까지 진행합니다. 여기까지는 빈칸을 채울 필요가 없습니다.
5. 정확도와 혼동행렬을 읽고, 원하면 자신의 사진을 업로드해 예측합니다.
6. 뒤의 **직접 구현해 보기**에서 E01~E05를 채웁니다. 각 문제 바로 아래에 정답과 설명이 있습니다.

GPU는 **런타임 → 런타임 유형 변경**에서 선택할 수 있으면 사용합니다. CPU로도 기본 모델을 실행할 수 있습니다. 처음에는 저장소·데이터·모델 가중치를 다운로드하므로 인터넷 연결이 필요합니다.

노트북의 답안은 Drive 사본에 저장하세요. 결과 파일은 마지막 저장 셀에서 ZIP으로 내려받습니다. Colab 런타임의 파일은 종료 후 사라질 수 있습니다. 노트북에서 작성한 함수는 `exercises.py` 파일을 자동으로 수정하지 않습니다.

## 3. 로컬 PC에서 시작하기 — Colab을 쓴다면 건너뛰세요

검증 환경은 Python 3.12, PyTorch 2.5.1 CPU, torchvision 0.20.1, timm 1.0.22입니다. Python 3.10 이상을 권장합니다.

```bash
git clone https://github.com/K0ykwon/ICHS-2026-Waste-Classification.git
cd ICHS-2026-Waste-Classification
python -m venv .venv
```

운영체제에 맞는 활성화 명령 **하나만** 실행합니다.

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Windows/Linux에서 CPU로 실행할 때:

```bash
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python scripts/download_data.py
```

macOS는 CPU 인덱스 설치 줄 대신 `python -m pip install torch torchvision`을 사용합니다. NVIDIA GPU 설치는 [공식 안내](https://pytorch.org/get-started/locally/)를 참고하세요. Colab은 기본 PyTorch를 유지하고 노트북이 `requirements-colab.txt`만 설치합니다.

## 4. 완성된 코드로 첫 결과 만들기

```bash
# 정답 코드의 기본·심화 함수를 빠르게 확인합니다. 데이터 다운로드 불필요.
python -m waste_lab.check --solutions --advanced

# 실제 사진으로 학습합니다.
python -m waste_lab.train --solutions --architecture mobilenet --epochs 3 --output outputs/first

# 자신의 사진 경로를 넣습니다.
python -m waste_lab.predict outputs/first/model.pt my_photo.jpg --solutions
```

**`--solutions`는 누구나 사용할 수 있는 완성 코드 실행 옵션입니다.** 파일은 호환성을 위해 `instructor/solutions.py`에 있지만, 별도 권한이나 지도자가 필요하지 않습니다. 이 옵션을 빼면 여러분이 작성한 `waste_lab/exercises.py`를 사용합니다.

처음에는 아래처럼 로그가 나타납니다. 숫자는 환경과 설정에 따라 다릅니다.

```text
epoch=1 loss=... val_acc=... val_f1=...
epoch=2 loss=... val_acc=... val_f1=...
epoch=3 loss=... val_acc=... val_f1=...
TEST {...}
저장: outputs/first
```

- `epoch`: 학습 사진을 한 번씩 보는 단위입니다.
- `loss`: 학습 중 줄이려는 오차입니다. 정확도와 같은 숫자가 아닙니다.
- `val_acc`: 검증 사진의 정답 비율입니다. 0.8이면 80%입니다.
- `val_f1`: 재질별 분류 성능을 같은 비중으로 평균한 Macro-F1입니다.

이 실행기는 검증 Macro-F1이 가장 높은 epoch를 선택합니다. 따라서 마지막 epoch의 가중치가 저장된다는 보장은 없습니다. 준비 과정에서는 3 epoch 중 2번째가 선택됐고 테스트 정확도는 약 84.17%였습니다. 이는 참고값이지 맞춰야 하는 정답이 아닙니다.

| 파일 | 열어서 볼 내용 |
|---|---|
| `outputs/first/metrics.json` | 선택 epoch, 정확도·Macro-F1, 혼동행렬, 파라미터 수 |
| `outputs/first/model.pt` | 사진 예측에 사용할 모델 가중치와 설정 |

혼동행렬은 **행=실제 재질, 열=예측 재질**이며 순서는 판지·유리·금속·종이·플라스틱·기타입니다. 대각선 밖의 큰 숫자를 찾아 어떤 재질끼리 헷갈리는지 확인하세요. Softmax 점수는 실제 정답 확률로 보정된 신뢰도는 아닙니다.

## 5. 핵심 부분을 직접 구현하기

수정할 파일은 [waste_lab/exercises.py](waste_lab/exercises.py)입니다. 각 함수의 `raise NotImplementedError(...)`를 구현으로 교체합니다. Colab에서는 해당 함수 셀을 수정하고 다시 실행합니다.

| 문제 | 구현할 내용 | 읽을 정답 |
|---|---|---|
| E01 | 특징을 6개 점수로 바꾸는 층 | [분류기](docs/SOLUTIONS.md#e01) |
| E02 | 다중 클래스 분류 손실 | [손실 함수](docs/SOLUTIONS.md#e02) |
| E03 | 한 배치 학습: 초기화·예측·손실·역전파·갱신 | [학습 단계](docs/SOLUTIONS.md#e03) |
| E04 | 가장 큰 점수의 클래스 선택 | [예측](docs/SOLUTIONS.md#e04) |
| E05 | 맞힌 비율 계산 | [정확도](docs/SOLUTIONS.md#e05) |
| E06 (선택) | 작은 CNN 직접 구성 | [CNN](docs/SOLUTIONS.md#e06) |
| E07 (심화) | 재질별 Gaussian mixture 학습 | [MoG 학습](docs/SOLUTIONS.md#e07) |
| E08 (심화) | 혼합밀도로 재질 예측 | [MoG 예측](docs/SOLUTIONS.md#e08) |

E01~E05를 채웠다면:

```bash
python -m waste_lab.check
python -m waste_lab.train --architecture mobilenet --epochs 3 --output outputs/my_code
python -m waste_lab.predict outputs/my_code/model.pt my_photo.jpg
```

기본 검사에서 E01~E05가 모두 PASS이면 학습으로 넘어갑니다. `NotImplementedError`는 아직 빈칸이 남았다는 뜻입니다. 정답과 자신의 코드를 비교하고, 바꾼 함수가 왜 동작하는지 한 문장으로 적어 보세요. [단계별 학습 안내](docs/SELF_STUDY.md)에 각 단계의 완료 기준이 있습니다.

## 6. 다른 모델과 더 큰 모델 비교하기

| 작은 모델 옵션 | 구조 | 더 큰 모델 옵션 |
|---|---|---|
| `mobilenet` | MobileNetV3-Small · CNN | `mobilenet_large` |
| `efficientnet` | EfficientNet-B0 · CNN | `efficientnet_b2` |
| `mobilevit` | MobileViT-XXS · CNN + Transformer | `mobilevit_s` |
| `deit` | DeiT-Tiny · ViT | `deit_small` |

```bash
python -m waste_lab.train --solutions --architecture efficientnet --epochs 3 --output outputs/b0
python -m waste_lab.train --solutions --architecture efficientnet_b2 --epochs 3 --output outputs/b2
```

처음에는 모델 하나만 바꾸고 epoch·데이터 분할을 유지하세요. 메모리가 부족하면 `--batch-size 8`을 추가합니다. 결과를 덮어쓰지 않도록 `--output` 경로는 실험마다 바꿉니다.

공통 입력은 224×224입니다. 사전학습 모델은 **본체를 고정하고 분류기만 학습**합니다. E06의 `tiny_cnn`은 전체를 무작위 초기값에서 학습하므로 출발점이 다릅니다. `parameters`는 전체, `trainable_parameters`는 이번에 학습하는 파라미터 수입니다. 더 큰 모델이 항상 더 정확한 것은 아닙니다.

## 7. 심화: MoG로 재질 안의 다양한 모양 표현하기

플라스틱에는 병·용기처럼 다양한 모양이 있습니다. MoG는 특징을 여러 Gaussian 분포의 혼합으로 표현합니다. 우선 완성 코드로 결과를 보고 E07~E08을 구현해도 됩니다.

```bash
python -m waste_lab.cluster outputs/first/model.pt --solutions --components 2 --output outputs/mog_k2.json
```

실행기는 train에서만 표준화·PCA(16차원)를 학습하고, 재질별 MoG를 만듭니다. 재질 정답을 사용하므로 완전한 비지도 분류는 아닙니다. 군집 번호에 자동으로 ‘병’이라는 의미가 생기는 것도 아닙니다.

MoG 결과와 같은 특징의 선형 분류기 결과를 비교하세요. MoG가 더 낮아도 코드가 잘못됐다는 뜻은 아닙니다. 한 분포로 표현하기 어려운 특징이나 적은 데이터가 원인일 수 있습니다. E07~E08을 완성한 뒤에는 `--solutions`를 빼서 실행합니다.

## 혼자 공부할 때 찾아볼 문서

- [단계별 학습 안내](docs/SELF_STUDY.md): 어디서 시작하고, 언제 다음 단계로 넘어갈지
- [정답과 풀이](docs/SOLUTIONS.md): E01~E08 전체 코드와 이유
- [개념 노트](docs/CONCEPTS.md): shape, 역전파, 지표, CNN/ViT, 군집
- [실험 기록장](docs/WORKSHEET.md): 예상·비교·관찰을 남기는 양식
- [오류 해결](docs/TROUBLESHOOTING.md): 오류 메시지별 해결 방법
- [참고 실험](docs/REFERENCE_RESULTS.md): 모델 확대·군집의 실제 비교 사례

## 데이터와 출처

[TrashNet](https://github.com/garythung/trashnet) 원본 2,527장 중 중복·레이블 충돌을 처리한 2,521장을 고정 분할합니다. 학습 1,764 / 검증 378 / 테스트 379장입니다. 원본 이미지와 사전학습 가중치는 실행할 때 다운로드합니다. 배경이 단순한 데이터이므로 자신의 사진에서는 성능이 달라질 수 있습니다.

모델은 [timm](https://github.com/huggingface/pytorch-image-models), 학습은 [PyTorch](https://pytorch.org/), 군집은 [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.mixture.GaussianMixture.html)을 사용합니다. 코드에는 [MIT License](LICENSE)가 적용되며 외부 데이터·가중치의 라이선스는 각 원저작자를 따릅니다.
