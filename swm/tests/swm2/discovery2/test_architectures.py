"""Every architecture, also those that only the confirmation uses: several copies computed together must equal every copy computed alone.

``resconv`` (confirmation only) and ``conv`` (never drawn) crashed with more than one copy; found on 2026-12-27 by the first ML job of the confirmation, before any result existed. The rehearsal could not see it, because development
worlds have other architectures. Data here are development and practice data."""
import pytest

from swm2.discovery2 import ml

CASES = [("train", "digits", a) for a in ("linear", "mlp", "mlp2", "conv")] + [("dev", "iris", a) for a in ("resnorm", "mlp3", "resconv")] + [("train", "digits", "resconv")] + [("dev", "parity", a) for a in ("attention", "rnn", "resconv") if a != "resconv"]


@pytest.mark.parametrize("split, source, arch", CASES)
def test_copies_together_equal_copies_alone(split, source, arch):
    import torch
    t = ml.Task(split, 0, salt="copies", source=source, arch=arch)
    assert t.arch == arch
    n = 5
    th = torch.cat([t.init(s, 1) for s in range(n)]) + 0.1 * torch.randn(n, t.P, generator=torch.Generator().manual_seed(0))
    for rows in (3, n, 16):                                                                  # also as many rows as copies: there a missing axis would not crash but mix them up
        X, y = t.X[0][:rows], t.y[0][:rows]
        both, one = t.net(th, X), torch.cat([t.net(th[i:i + 1], X) for i in range(n)])
        assert both.shape == (n, rows, t.out) and torch.allclose(both, one, atol=1e-5)
        assert torch.allclose(t.loss(th, X, y), torch.cat([t.loss(th[i:i + 1], X, y) for i in range(n)]), atol=1e-5)
        assert (both.std(0) > 0).any()


@pytest.mark.parametrize("arch", sorted({a for v in ml.ARCH.values() for a in v}))
def test_every_registered_architecture_is_covered(arch):
    assert any(a == arch for _, _, a in CASES)
