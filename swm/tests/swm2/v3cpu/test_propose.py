"""The learned proposer of operations: what it sees adds up and knows no names, practice teaches it, dealt evidence does not"""
import pytest
import torch

from swm2.v3cpu import propose as PO
from swm2.v3cpu import space as SP


@pytest.fixture(scope="module")
def space():
    torch.manual_seed(0)
    return SP.train(0, steps=300, d=4, width=48).eval()


def test_scores_add_up_and_know_no_names(space):
    g, pr = torch.Generator().manual_seed(0), PO.battery(space, 6)
    x, k = torch.randn(3, 24, 2, generator=g), torch.tensor([3, 2, 4])
    y = torch.stack([torch.randint(0, int(c), (24,), generator=g) for c in k])
    a = PO.scores(space, pr, x, y, k)
    turn = torch.tensor([[1, 2, 0, 3], [1, 0, 2, 3], [3, 2, 1, 0]])
    assert a.shape == (3, 6) and torch.allclose(a, PO.scores(space, pr, x, turn.gather(1, y), k), atol=1e-3)
    p = torch.randperm(24, generator=g)
    assert torch.allclose(a, PO.scores(space, pr, x[:, p], y[:, p], k), atol=1e-3) and torch.allclose(a[1:2], PO.scores(space, pr, x[1:2], y[1:2], k[1:2]), atol=1e-4)


def test_practice_teaches_it_and_dealt_evidence_does_not(space):
    g, pr = torch.Generator().manual_seed(1), PO.battery(space, 16)
    data = [PO.simulate(space, pr, 32, 4, g) for _ in range(12)]
    s, at, v = data[0]
    assert s.shape == (32, 4, 16) and v.shape == (32, len(at)) and torch.isfinite(s).all()
    P = PO.train(space, data[:10], steps=500, J=3, width=64)
    own, dealt = PO.judge(P, space, data[10:], 4), PO.judge(P, space, data[10:], 4, dealt=True)
    assert own > dealt + .02


def test_laws_give_the_classes_they_promise():
    y, k = PO.laws(torch.randn(5, 3, 32, 2), torch.Generator().manual_seed(0))
    assert ((y >= 0) & (y < k[..., None])).all() and set(k.flatten().tolist()) <= {2, 3, 4}
