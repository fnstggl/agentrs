import numpy as np
import torch

from swm2.v3cpu import heritage as HE, roles as RO

A = np.meshgrid(RO.GRID, RO.GRID, indexing="ij")


def test_a_belief_from_words_foretells_a_new_one_of_the_kind():
    r = np.random.default_rng(0)
    kind = lambda: (lambda c, w: HE.standard(np.sin(w * A[0] + c)))(r.uniform(0, 6), r.uniform(1.5, 2.5))      # every one of them depends on one input only
    W, new = np.stack([kind() for _ in range(12)]), np.stack([kind() for _ in range(6)])
    p = HE.Prior(W)
    assert p.told["own"] > 0
    K, G = p.root.double().numpy() @ p.root.double().numpy().T, HE.Prior(width=1.)
    Kg = G.root.double().numpy() @ G.root.double().numpy().T
    assert HE._foretold(K, new, 30, np.random.default_rng(1)) > HE._foretold(Kg, new, 30, np.random.default_rng(1)) + .2


def test_drawn_word():
    w = HE.Drawn(HE.Prior(width=1.), seed=1)
    x = torch.randn(50, 2, generator=torch.Generator().manual_seed(0))
    t = w.table()
    assert t.shape == (HE.G, HE.G) and torch.allclose(w(torch.tensor([[HE.AXIS[3], HE.AXIS[7]]], dtype=torch.float32)), t[3, 7], atol=1e-4)
    w(x).sum().backward()
    assert float(w.e.grad.abs().sum()) > 0
