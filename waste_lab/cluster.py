"""심화: 학습한 특징에 MoG를 붙여 선형 분류기와 비교합니다."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score
from waste_lab.common import exercises, build_model, WasteImages


@torch.inference_mode()
def extract(backbone, dataset):
    xs, ys = [], []
    for x, y in DataLoader(dataset, batch_size=32, num_workers=0):
        xs.append(backbone(x).numpy()); ys.append(y.numpy())
    return np.concatenate(xs), np.concatenate(ys)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint'); p.add_argument('--components', type=int, default=2)
    p.add_argument('--solutions', action='store_true'); p.add_argument('--data-dir')
    p.add_argument('--output', default='outputs/mog.json'); a = p.parse_args()
    if not 1 <= a.components <= 4:
        p.error('이 실습에서는 components를 1~4로 지정하세요.')
    torch.set_num_threads(4); ex = exercises(a.solutions)
    c = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    if c['architecture'] == 'tiny_cnn' or c['smoke']:
        p.error('실제 데이터로 학습한 전이학습 모델을 사용하세요. TinyCNN/smoke는 이 심화 실습에서 제외합니다.')
    model, _ = build_model(c['architecture'], ex, pretrained=False)
    model.load_state_dict(c['state_dict']); model.eval()
    X, y = extract(model.backbone, WasteImages('train', c['preprocessing'], a.data_dir))
    V, vy = extract(model.backbone, WasteImages('val', c['preprocessing'], a.data_dir))
    # TEST는 마지막에만 확인. PCA/정규화/군집은 TRAIN에서만 fit합니다.
    scaler = StandardScaler().fit(X)
    pca = PCA(n_components=16, whiten=True, random_state=42).fit(scaler.transform(X))
    mixtures = ex.fit_mog(pca.transform(scaler.transform(X)), y, 6, a.components)
    def compare(features, labels):
        mog = ex.mog_predict(mixtures, pca.transform(scaler.transform(features)))
        with torch.inference_mode():
            linear = ex.predict_labels(model.head(torch.from_numpy(features))).numpy()
        return {name: {'accuracy': float(accuracy_score(labels, pred)),
                       'macro_f1': float(f1_score(labels, pred, average='macro'))}
                for name, pred in [('linear', linear), ('mog', mog)]}
    val = compare(V, vy)
    print('VALIDATION', val)
    T, ty = extract(model.backbone, WasteImages('test', c['preprocessing'], a.data_dir))
    result = {'components_per_class': a.components, 'validation': val, 'test': compare(T, ty)}
    dest = Path(a.output); dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(result, indent=2)); print(result)


if __name__ == '__main__':
    main()
