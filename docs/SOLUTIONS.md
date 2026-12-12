# E01~E08 정답과 풀이

정답은 누구나 참고할 수 있습니다. 먼저 완성된 코드를 실행하고, 이해한 부분부터 직접 구현해도 됩니다. 전체 실행 코드는 [solutions.py](../instructor/solutions.py)에 있습니다. 기본 CLI에서는 `--solutions`로 이 구현을 선택합니다.

다음 import가 준비되어 있어야 합니다. `exercises.py`와 노트북에는 이미 포함되어 있습니다.

```python
import numpy as np
import torch
from torch import nn
from sklearn.mixture import GaussianMixture
```

## E01

`make_head`

```python
def make_head(feature_dim, num_classes):
    return nn.Linear(feature_dim, num_classes)
```

입력 특징 D개를 재질 C개의 점수로 바꾸는 층입니다. Linear의 첫 인자는 입력 수, 두 번째는 출력 수입니다. `[B,D]`가 `[B,C]`가 됩니다. 손실 함수가 필요한 확률 연산을 처리하므로 Softmax를 붙이지 않습니다.

**스스로 확인:** make_head(8, 6)(torch.randn(4, 8)).shape == (4, 6)

## E02

`make_loss`

```python
def make_loss():
    return nn.CrossEntropyLoss()
```

한 사진의 정답이 클래스 번호 하나인 다중 클래스 분류이므로 CrossEntropyLoss를 사용합니다. logits는 `[B,C]` 실수, 정답은 `[B]` 정수입니다. 정답을 one-hot으로 만들거나 logits에 먼저 Softmax를 적용하지 않습니다.

**스스로 확인:** 정답 클래스에 높은 점수를 주었을 때 loss가 더 작은지 확인합니다.

## E03

`train_step`

```python
def train_step(model, images, targets, optimizer, loss_fn):
    optimizer.zero_grad(set_to_none=True)
    logits = model(images)
    loss = loss_fn(logits, targets)
    loss.backward()
    optimizer.step()
    return loss.item()
```

zero_grad는 이전 배치의 기울기를 비웁니다. model(images)는 점수를 계산하고 loss_fn은 정답과 비교합니다. backward는 각 가중치의 기울기를 구하고 step이 가중치를 실제로 바꿉니다. item은 기록용 Python 숫자를 반환합니다. 바깥 루프가 train 모드를 설정하므로 여기서는 한 배치의 계산만 합니다.

**스스로 확인:** 검사기가 학습 전후 가중치가 달라졌는지 확인합니다.

## E04

`predict_labels`

```python
def predict_labels(logits):
    return logits.argmax(dim=1)
```

행 하나가 사진 하나, 열이 각 클래스입니다. dim=1은 열 방향에서 가장 큰 값의 위치를 찾습니다. dim을 생략하면 사진별 결과가 아니라 전체 텐서의 한 위치를 고를 수 있습니다.

**스스로 확인:** [[1,3,2],[5,0,1]] → [1,0]

## E05

`accuracy`

```python
def accuracy(predicted, targets):
    return (predicted == targets).float().mean().item()
```

같은 위치의 예측과 정답을 비교하면 True/False가 나옵니다. float로 바꾸면 1/0이 되고 평균이 정답 비율입니다. item은 텐서 대신 Python 숫자를 돌려줍니다.

**스스로 확인:** [0,1,2,0]와 [0,1,2,1]의 정확도는 0.75입니다.

## E06

`make_tiny_cnn`

```python
def make_tiny_cnn(num_classes):
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, num_classes),
    )
```

첫 합성곱은 RGB 3채널을 16채널 특징으로, 두 번째는 32채널로 바꿉니다. ReLU는 비선형성을 주고 MaxPool은 공간 크기를 줄입니다. AdaptiveAvgPool은 각 채널을 1×1로 요약하므로 Flatten 뒤 특징 수는 32입니다. 마지막 Linear가 재질 점수를 계산합니다. 무작위 초기값으로 시작하므로 사전학습 모델과 결과 차이가 날 수 있습니다.

**스스로 확인:** 입력 `[2,3,64,64]`에도 출력은 `[2,6]`입니다.

## E07

`fit_mog`

```python
def fit_mog(features, labels, num_classes, components=2):
    models = []
    for c in range(num_classes):
        model = GaussianMixture(n_components=components, covariance_type='diag',
                                reg_covar=0.1, n_init=3, random_state=42)
        model.fit(features[labels == c])
        models.append(model)
    return models
```

클래스 c의 사진 특징만 골라 그 재질의 혼합분포를 학습합니다. components는 재질당 Gaussian 수입니다. diag는 축별 분산을 쓰고, reg_covar는 분산이 지나치게 작아지는 것을 막습니다. n_init=3은 초기화를 달리해 세 번 시도합니다. 클래스 라벨을 이용하므로 완전한 비지도 분류는 아닙니다.

**스스로 확인:** 반환 list의 길이가 재질 수와 같고, 각 모델이 해당 재질 특징에 fit됐는지 봅니다.

## E08

`mog_predict`

```python
def mog_predict(models, features):
    scores = np.column_stack([m.score_samples(features) for m in models])
    return scores.argmax(axis=1)
```

각 모델의 score_samples는 사진별 log-density `[N]`를 반환합니다. column_stack으로 재질별 점수를 나란히 놓아 `[N,C]`로 만들고 axis=1에서 가장 큰 재질을 고릅니다. 이 점수는 보정된 정답 확률이 아닙니다. 여기서는 클래스 사전확률을 동일하게 둡니다.

**스스로 확인:** 기본·심화 검사에서 멀리 떨어진 두 합성 군집을 잘 구분하는지 확인합니다.

## 내 코드로 실행하기

정답을 읽고 직접 구현했다면 `python -m waste_lab.check`로 기본 문제를 확인합니다. 심화까지 작성했다면 `--advanced`를 추가합니다. 완성 코드를 바로 확인하려면 `--solutions --advanced`를 함께 사용하세요.

Colab에서 답을 수정하면 해당 함수 정의 셀과 `exercises.함수이름 = 함수이름` 줄을 다시 실행하세요. 이후 `run(..., solutions=False)`는 여러분의 함수를 사용하고 `solutions=True`는 공개된 참고 구현을 사용합니다.
