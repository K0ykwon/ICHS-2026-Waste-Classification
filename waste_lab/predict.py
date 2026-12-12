"""사진 한 장 분류. python -m waste_lab.predict outputs/run/model.pt photo.jpg"""
import argparse
import torch
from PIL import Image
from waste_lab.common import exercises, build_model, transform


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint'); p.add_argument('image'); p.add_argument('--solutions', action='store_true')
    a = p.parse_args(); torch.set_num_threads(4)
    c = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    if c['smoke']:
        print('주의: 합성 데이터 smoke 모델입니다. 실제 성능으로 해석하지 마세요.')
    ex = exercises(a.solutions)
    model, _ = build_model(c['architecture'], ex, pretrained=False)
    model.load_state_dict(c['state_dict']); model.eval()
    with Image.open(a.image) as im:
        x = transform(c['preprocessing'])(im.convert('RGB')).unsqueeze(0)
    with torch.inference_mode():
        logits = model(x); label = ex.predict_labels(logits).item()
    print('예측:', c['classes'][label])
    print('Softmax 점수(보정된 신뢰도 아님):', dict(zip(c['classes'], logits.softmax(1)[0].tolist())))


if __name__ == '__main__':
    main()
