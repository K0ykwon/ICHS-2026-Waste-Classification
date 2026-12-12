"""제공되는 기반 코드: 학생은 exercises.py의 핵심 연산에 집중합니다."""
import json
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode
from PIL import Image
import timm
from timm.data import resolve_model_data_config

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
ARCHITECTURES = {
    'mobilenet': 'mobilenetv3_small_100.lamb_in1k',
    'efficientnet': 'efficientnet_b0.ra_in1k',
    'mobilevit': 'mobilevit_xxs.cvnets_in1k',
    'deit': 'deit_tiny_patch16_224.fb_in1k',
    'mobilenet_large': 'mobilenetv3_large_100.ra_in1k',
    'efficientnet_b2': 'efficientnet_b2.ra_in1k',
    'mobilevit_s': 'mobilevit_s.cvnets_in1k',
    'deit_small': 'deit_small_patch16_224.fb_in1k',
}


def exercises(solutions=False):
    if solutions:
        from instructor import solutions as implementation
    else:
        from waste_lab import exercises as implementation
    return implementation


class TransferModel(nn.Module):
    def __init__(self, backbone, head):
        super().__init__()
        self.backbone, self.head = backbone, head
        self.backbone.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        # 본체의 BatchNorm 통계도 고정: head만 학습하는 실험입니다.
        self.backbone.eval()
        return self

    def forward(self, images):
        with torch.no_grad():
            features = self.backbone(images)
        return self.head(features)


def build_model(architecture, ex, pretrained=True):
    if architecture == 'tiny_cnn':
        return ex.make_tiny_cnn(len(CLASSES)), {
            'mean': [0.485, 0.456, 0.406], 'std': [0.229, 0.224, 0.225],
            'interpolation': 'bilinear'}
    backbone = timm.create_model(ARCHITECTURES[architecture], pretrained=pretrained, num_classes=0)
    # 모델마다 pooling 뒤 특징 수가 다릅니다. 실제 출력을 한 번 확인합니다.
    backbone.eval()
    with torch.inference_mode():
        feature_dim = backbone(torch.zeros(1, 3, 224, 224)).shape[1]
    head = ex.make_head(feature_dim, len(CLASSES))
    cfg = resolve_model_data_config(backbone)
    cfg = {k: list(cfg[k]) if k in ['mean', 'std'] else cfg[k]
           for k in ['mean', 'std', 'interpolation']}
    return TransferModel(backbone, head), cfg


def transform(cfg):
    return T.Compose([T.Resize(256, interpolation=getattr(InterpolationMode, cfg['interpolation'].upper())),
                      T.CenterCrop(224), T.ToTensor(), T.Normalize(cfg['mean'], cfg['std'])])


class WasteImages(Dataset):
    def __init__(self, split_name, cfg, data_dir=None):
        split = json.loads((ROOT / 'data/split.json').read_text())
        self.rows = [split['rows'][i] for i in split['indices'][split_name]]
        self.data_dir = Path(data_dir) if data_dir else ROOT / 'data/dataset-resized'
        self.transform = transform(cfg)
        if not self.data_dir.exists():
            raise FileNotFoundError('먼저 python scripts/download_data.py를 실행하세요.')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        with Image.open(self.data_dir / row['path']) as image:
            x = self.transform(image.convert('RGB'))
        return x, row['label']
