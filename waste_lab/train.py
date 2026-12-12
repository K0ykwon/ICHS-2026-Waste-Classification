"""실행: python -m waste_lab.train --architecture mobilenet --epochs 3"""
import argparse, copy, json, random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score, confusion_matrix
from waste_lab.common import ARCHITECTURES, CLASSES, exercises, build_model, WasteImages


@torch.inference_mode()
def evaluate(model, loader, ex, device):
    model.eval()
    predicted, targets = [], []
    for x, y in loader:
        predicted.append(ex.predict_labels(model(x.to(device))).cpu())
        targets.append(y)
    p, y = torch.cat(predicted), torch.cat(targets)
    return {'accuracy': ex.accuracy(p, y),
            'macro_f1': float(f1_score(y.numpy(), p.numpy(), labels=range(6), average='macro', zero_division=0)),
            'confusion_matrix': confusion_matrix(y.numpy(), p.numpy(), labels=range(6)).tolist()}


def run(architecture='mobilenet', epochs=3, batch_size=32, output='outputs/run',
        solutions=False, smoke=False, data_dir=None):
    if epochs < 1:
        raise ValueError('epochs는 1 이상이어야 합니다.')
    random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ex = exercises(solutions)
    model, cfg = build_model(architecture, ex, pretrained=not smoke)
    model.to(device)
    if smoke:
        print('SMOKE: 합성 입력 + 무작위 가중치. 이 정확도는 실제 분류 성능이 아닙니다.')
        datasets = [TensorDataset(torch.randn(n, 3, 224, 224), torch.arange(n) % 6) for n in [12, 6, 6]]
    else:
        datasets = [WasteImages(k, cfg, data_dir) for k in ['train', 'val', 'test']]
    loaders = [DataLoader(d, batch_size=batch_size, shuffle=(i == 0), num_workers=0)
               for i, d in enumerate(datasets)]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    loss_fn = ex.make_loss()
    best_score, best_state, best_epoch = -1., None, None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.
        for x, y in loaders[0]:
            total_loss += ex.train_step(model, x.to(device), y.to(device), optimizer, loss_fn) * len(y)
        val = evaluate(model, loaders[1], ex, device)
        history.append({'epoch': epoch, 'loss': total_loss / len(datasets[0]), 'validation': val})
        print(f"epoch={epoch} loss={history[-1]['loss']:.4f} val_acc={val['accuracy']:.3f} val_f1={val['macro_f1']:.3f}")
        if val['macro_f1'] > best_score:
            best_score, best_epoch = val['macro_f1'], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    test = evaluate(model, loaders[2], ex, device)
    destination = Path(output); destination.mkdir(parents=True, exist_ok=True)
    result = {'architecture': architecture, 'smoke': smoke, 'device': str(device), 'seed': 42,
              'best_epoch': best_epoch, 'history': history, 'test': test,
              'parameters': sum(p.numel() for p in model.parameters()),
              'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad)}
    (destination / 'metrics.json').write_text(json.dumps(result, indent=2))
    torch.save({'architecture': architecture, 'state_dict': best_state, 'preprocessing': cfg,
                'classes': CLASSES, 'smoke': smoke}, destination / 'model.pt')
    print('TEST', test, '\n저장:', destination)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--architecture', choices=list(ARCHITECTURES) + ['tiny_cnn'], default='mobilenet')
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--output', default='outputs/run')
    p.add_argument('--data-dir')
    p.add_argument('--solutions', action='store_true', help='공개 정답 구현 사용 (생략하면 직접 작성한 exercises.py 사용)')
    p.add_argument('--smoke', action='store_true', help='합성 데이터로 실행 경로만 점검')
    run(**vars(p.parse_args()))


if __name__ == '__main__':
    main()
