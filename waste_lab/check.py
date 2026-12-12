"""다운로드 없이 TODO 확인: python -m waste_lab.check [--advanced] [--solutions]"""
import argparse,sys
import numpy as np
import torch
from torch import nn
from waste_lab.common import exercises


def checks(ex, advanced=False):
    torch.set_num_threads(2)
    def head():
        m = ex.make_head(8, 6)
        assert isinstance(m, nn.Module) and m(torch.randn(4, 8)).shape == (4, 6)
    def loss():
        f = ex.make_loss(); x = torch.tensor([[0., 4.], [4., 0.]])
        assert f(x, torch.tensor([1, 0])) < f(x, torch.tensor([0, 1]))
    def step():
        torch.manual_seed(42); m = nn.Linear(8, 6); before = m.weight.detach().clone()
        value = ex.train_step(m, torch.randn(4, 8), torch.tensor([0, 1, 2, 3]),
                              torch.optim.SGD(m.parameters(), lr=.1), nn.CrossEntropyLoss())
        assert isinstance(value, float) and np.isfinite(value)
        assert not torch.equal(before, m.weight), 'optimizer.step() 이후 가중치가 바뀌어야 합니다.'
    def prediction():
        assert torch.equal(ex.predict_labels(torch.tensor([[1., 3., 2.], [5., 0., 1.]])), torch.tensor([1, 0]))
    def acc():
        assert abs(ex.accuracy(torch.tensor([0, 1, 2, 0]), torch.tensor([0, 1, 2, 1])) - .75) < 1e-6
    tasks = [('E01', head), ('E02', loss), ('E03', step), ('E04', prediction), ('E05', acc)]
    if advanced:
        def cnn():
            assert ex.make_tiny_cnn(6)(torch.randn(2, 3, 64, 64)).shape == (2, 6)
        def mixture():
            rng = np.random.default_rng(42)
            X = np.concatenate([rng.normal(-4, .2, (24, 2)), rng.normal(4, .2, (24, 2))])
            y = np.repeat([0, 1], 24)
            models = ex.fit_mog(X, y, 2, 2)
            assert len(models) == 2
            assert np.mean(ex.mog_predict(models, X) == y) > .95
        tasks += [('E06', cnn), ('E07+E08', mixture)]
    failed = 0
    for name, task in tasks:
        try:
            task(); print(name, 'PASS')
        except NotImplementedError as e:
            failed += 1; print(name, 'TODO:', e)
        except Exception as e:
            failed += 1; print(name, '확인 필요:', type(e).__name__, str(e))
    return failed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--advanced', action='store_true'); p.add_argument('--solutions', action='store_true')
    a = p.parse_args(); sys.exit(1 if checks(exercises(a.solutions), a.advanced) else 0)


if __name__ == '__main__':
    main()
