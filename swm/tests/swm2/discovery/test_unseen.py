"""Positing an entity: the imagined path must be the one the model itself would produce, and nothing about the entity may leak into the measured ones."""
import numpy as np
import torch

from swm2.discovery import episodes as EP
from swm2.discovery import neural as N
from swm2.discovery import unseen as U


def _b():
    recs = [EP.episode(("unseentest", "power", i, "t", 0), 4, 2, "random", 0, {"clean": True})[0] for i in range(2)]
    g = list(EP.groups(recs).values())[0]
    return N.batch(g, np.array([0]), None, 2, np.random.default_rng(0))


def test_imagined_entity():
    b, m = _b(), N.Learner("law", B=6, mem=2, width=8, D=8, logs="wide", fine=2, seed=0)
    n, K, T1 = b["runs"]["y"].shape[-1], b["runs"]["y"].shape[1], b["runs"]["y"].shape[2]
    start = torch.tensor([[0.3, -0.4], [-0.9, 0.2]])
    z = start[:, None, None].expand(2, K, T1, 2)
    r = U.extend(b["runs"], torch.zeros_like(z), z)
    assert r["y"].shape[-1] == n + 1 and torch.equal(r["y"][0, ..., :n], b["runs"]["y"][0])
    assert float(r["seen"][..., -1].abs().sum()) == 0 and float(r["adj"][..., -1, -1].abs().sum()) == 0
    c = torch.zeros(2, n + 1, n + 3, 6)
    y, x = U.imagine(m, c, r, b["dt"].expand(2), start)
    assert torch.allclose(x, z) and float(y.abs().max()) == 0                    # without effects it rests
    q = m.statistics(r, b["dt"].expand(2))
    a = torch.ones(2, K)
    assert torch.allclose(m.missed(q, c, a), torch.ones(2), atol=1e-4)
    assert float(q["yy"][:, :, -1].abs().max()) == 0                             # teaches nothing about itself


def test_statistics_agree_with_the_ordinary_belief():
    b, m = _b(), N.Learner("law", B=6, mem=2, width=8, D=8, logs="wide", fine=2, seed=0)
    q = m.statistics(b["runs"], b["dt"])
    c, s, _ = m.adapt(b["runs"], b["dt"], [4])[4]
    assert torch.allclose(m.settle(q, torch.ones(1, 4)), c * s.view(-1, 1, 1, 1), atol=2e-3)
