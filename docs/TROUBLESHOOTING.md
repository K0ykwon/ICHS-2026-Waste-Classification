# 오류를 만났을 때

| 증상 | 원인/해결 |
|---|---|
| `NotImplementedError: E01...` | 먼저 실행만 해 보려면 --solutions를 추가하세요. 직접 구현 중이라면 해당 raise 줄을 구현으로 교체하세요. 정답은 SOLUTIONS.md에 있습니다. |
| Colab에서 고쳤는데 같은 오류 | 수정한 함수 셀과 `exercises.함수 = 함수` 줄을 다시 실행한 뒤 확인 셀을 실행하세요. |
| `No module named waste_lab` | 저장소 최상위 폴더에서 `python -m waste_lab.train`으로 실행하세요. |
| `No module named timm` | 현재 사용하는 Python에서 requirements를 설치했는지 확인하세요. |
| `torchvision::nms` 등 import 오류 | torch/torchvision 버전이 서로 맞지 않을 수 있습니다. 새 가상환경에서 README의 쌍으로 설치하거나 Colab 런타임을 초기화하세요. |
| 데이터 경로가 없다고 나옴 | `python scripts/download_data.py`부터 실행하세요. 별도 경로는 `--data-dir ...`로 지정합니다. |
| ZIP checksum 불일치 | 중간에 끊긴 다운로드 또는 바뀐 원본일 수 있습니다. ZIP을 삭제하고 다시 받으세요. 계속되면 저장소 Issues에 사용한 명령과 오류 메시지를 남기세요. |
| loss 입력 shape 오류 | logits는 `[B,6]`, 정답은 `[B]` 정수(long)입니다. 정답에 Softmax나 one-hot을 적용하지 않습니다. |
| accuracy가 정수 나눗셈/타입 오류 | bool 비교 결과를 float로 바꾼 뒤 평균을 구하세요. |
| GPU 메모리 부족 | batch size를 8 또는 4로 줄이세요. 기본 MobileNet부터 실행하세요. |
| 첫 실행이 오래 걸림 | 모델 가중치 다운로드와 CPU 연산이 필요합니다. 먼저 작은 모델을 사용하세요. |
| 정확도가 예시와 다름 | 기본 예제의 AdamW head 학습과 참고 실험의 logistic regression은 다른 방법입니다. GPU·seed·epoch·설정도 확인하세요. |
| MoG가 더 나쁨 | 정상적으로 가능한 결과입니다. 특징 분포가 Gaussian 가정과 다를 수 있고 작은 데이터에서 성분이 많으면 과적합할 수 있습니다. |

인터넷/계정 문제와 코드 구현 오류를 구분해 먼저 마지막 오류 메시지 한 줄부터 읽으세요.
