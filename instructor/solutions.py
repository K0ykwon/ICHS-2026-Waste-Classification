"""공개된 완성 예제. 누구나 --solutions 옵션으로 실행하거나 참고할 수 있습니다."""
import numpy as np
import torch
from torch import nn
from sklearn.mixture import GaussianMixture


def make_head(feature_dim, num_classes):
    return nn.Linear(feature_dim, num_classes)


def make_loss():
    return nn.CrossEntropyLoss()


def train_step(model, images, targets, optimizer, loss_fn):
    optimizer.zero_grad(set_to_none=True)
    logits = model(images)
    loss = loss_fn(logits, targets)
    loss.backward()
    optimizer.step()
    return loss.item()


def predict_labels(logits):
    return logits.argmax(dim=1)


def accuracy(predicted, targets):
    return (predicted == targets).float().mean().item()


def make_tiny_cnn(num_classes):
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, num_classes),
    )


def fit_mog(features, labels, num_classes, components=2):
    models = []
    for c in range(num_classes):
        model = GaussianMixture(n_components=components, covariance_type='diag',
                                reg_covar=0.1, n_init=3, random_state=42)
        model.fit(features[labels == c])
        models.append(model)
    return models


def mog_predict(models, features):
    scores = np.column_stack([m.score_samples(features) for m in models])
    return scores.argmax(axis=1)
