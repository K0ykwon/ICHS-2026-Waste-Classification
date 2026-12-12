"""학생이 수정할 파일. 기본 E01~E05, 선택 E06, 심화 E07~E08.

TODO를 완성할 때 해당 raise NotImplementedError를 구현 코드로 교체하세요.
입력의 shape에서 B는 사진 수, D는 특징 수, C는 클래스 수입니다.
전체 정답과 풀이: docs/SOLUTIONS.md. 완성 코드 실행은 --solutions 옵션을 사용하세요.
"""
import numpy as np
import torch
from torch import nn
from sklearn.mixture import GaussianMixture


def make_head(feature_dim: int, num_classes: int) -> nn.Module:
    """E01 [기본] 특징 [B,D]를 점수 [B,C]로 바꾸는 선형 분류기.
    구현: feature_dim을 입력 수, num_classes를 출력 수로 받는 nn.Linear 반환.
    주의: Softmax를 붙이지 않습니다. 학습 손실은 변환 전 점수(logits)를 받습니다.
    확인: make_head(8,6)(torch.randn(4,8)).shape == (4,6)
    """
    # TODO E01: nn.Linear의 두 인자를 정하세요. 약 1줄.
    raise NotImplementedError('E01: 특징을 6개 클래스 점수로 바꾸는 층을 구현하세요.')


def make_loss() -> nn.Module:
    """E02 [기본] 단일 정답 클래스 분류에 맞는 손실 함수 반환.
    입력 예정: logits [B,C] float, target [B] long (0부터 C-1).
    힌트: nn.CrossEntropyLoss. 정답을 one-hot으로 바꿀 필요가 없습니다.
    """
    # TODO E02: 적절한 손실 함수 인스턴스를 반환하세요. 약 1줄.
    raise NotImplementedError('E02: 다중 클래스 분류 손실 함수를 선택하세요.')


def train_step(model, images, targets, optimizer, loss_fn) -> float:
    """E03 [기본] 배치 한 개 학습. optimizer는 갱신할 파라미터를 알고 있습니다.
    순서: 이전 gradient 초기화 -> 예측 -> 손실 -> 역전파 -> 파라미터 갱신.
    model.train() 호출은 바깥 학습 루프가 처리합니다.
    반환: 그래프와 분리된 손실 float (loss.item()).
    힌트: optimizer.zero_grad(), loss.backward(), optimizer.step().
    """
    # TODO E03: 위 순서대로 약 6줄. 예측/손실 계산도 직접 작성하세요.
    raise NotImplementedError('E03: 한 배치의 순전파와 역전파를 구현하세요.')


def predict_labels(logits: torch.Tensor) -> torch.Tensor:
    """E04 [기본] [B,C] 점수에서 사진별 정답 후보 [B] long 반환.
    힌트: argmax에서 클래스 축은 dim=1. 전체 텐서의 최대값 1개가 아닙니다.
    확인: [[1,3,2],[5,0,1]] -> [1,0]
    """
    # TODO E04: 가장 큰 점수를 가진 클래스의 인덱스를 구하세요. 약 1줄.
    raise NotImplementedError('E04: 각 사진에서 가장 높은 점수의 클래스를 고르세요.')


def accuracy(predicted: torch.Tensor, targets: torch.Tensor) -> float:
    """E05 [기본] 같은 길이의 [N] 예측/정답 -> 0~1 사이 정확도 float.
    입력은 비어 있지 않습니다. 예: 4개 중 3개 정답이면 0.75.
    힌트: 같은지 비교 -> float 변환 -> 평균 -> Python 숫자.
    """
    # TODO E05: 정답 비율을 계산하세요. 약 1줄.
    raise NotImplementedError('E05: 정확도를 계산하세요.')


def make_tiny_cnn(num_classes: int) -> nn.Module:
    """E06 [선택] 직접 만드는 작은 CNN. 입력 [B,3,224,224], 출력 [B,C].
    권장 순서: Conv2d(3,16,3,padding=1) -> ReLU -> MaxPool2d(2)
    -> Conv2d(16,32,3,padding=1) -> ReLU -> AdaptiveAvgPool2d(1)
    -> Flatten -> Linear(32,num_classes).
    힌트: nn.Sequential. AdaptiveAvgPool2d는 공간 크기를 1x1로 만듭니다.
    이 모델은 무작위 초기값에서 학습합니다. ImageNet 전이학습 모델과 출발점이 다릅니다.
    """
    # TODO E06: 위 층을 순서대로 묶으세요. 약 8줄.
    raise NotImplementedError('E06: 작은 CNN을 구성하세요.')


def fit_mog(features: np.ndarray, labels: np.ndarray, num_classes: int,
            components: int = 2) -> list:
    """E07 [심화] 재질마다 별도의 GaussianMixture 학습 후 모델 list 반환.
    features [N,D]는 TRAIN에서만 학습한 PCA로 줄인 특징입니다.
    labels [N]는 0~C-1. 각 클래스에 components개 이상 샘플이 들어옵니다.
    구현: 클래스 c 반복 -> features[labels == c] 선택 -> GMM.fit -> list에 추가.
    GMM 설정: n_components=components, covariance_type='diag',
    reg_covar=0.1, n_init=3, random_state=42.
    주의: 클래스 이름을 이미 사용하므로 완전한 비지도 분류가 아닙니다.
    """
    # TODO E07: 클래스별 혼합모델을 학습하세요. 약 6줄.
    raise NotImplementedError('E07: 재질별 Gaussian mixture를 학습하세요.')


def mog_predict(models: list, features: np.ndarray) -> np.ndarray:
    """E08 [심화] 각 재질의 log-density를 비교해 클래스 [N] 반환.
    각 model.score_samples(features)는 [N]. 이를 np.column_stack으로 [N,C]로 만듭니다.
    힌트: np.argmax(..., axis=1). 여기서는 모든 재질의 사전확률을 같게 둡니다.
    확률 밀도 점수와 정답 확률은 다릅니다. 모델별 군집 번호를 재질로 착각하지 마세요.
    """
    # TODO E08: 점수 행렬에서 가장 높은 재질을 선택하세요. 약 2줄.
    raise NotImplementedError('E08: 재질별 혼합밀도를 비교하세요.')
