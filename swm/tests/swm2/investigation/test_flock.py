"""Side by side must mean the same as one after another."""
import torch

from swm2.investigation import flock as F
from swm2.investigation import nested as N
from swm2.investigation import rule as R


def some(k, width=16, seed=0):
    out = []
    for i in range(k):
        torch.manual_seed(seed + i)
        w = N.Researcher(width)
        with torch.no_grad():
            for p in w.parameters():
                p.add_(torch.randn_like(p) * 0.05)
        out.append(w)
    return out


def test_many_equals_single():
    ws = some(3)
    f, h1 = torch.randn(3 * 2, 5, N.NF), None
    z, h = F.Many.of(ws)(f)
    z2, h2 = F.Many.of(ws)(f * 0.5, h)
    for i, w in enumerate(ws):
        a, b = w(f[2 * i:2 * i + 2])
        c, d = w(f[2 * i:2 * i + 2] * 0.5, b)
        assert torch.allclose(z[2 * i:2 * i + 2], a, atol=1e-6) and torch.allclose(z2[2 * i:2 * i + 2], c, atol=1e-6)


def test_measure_equals_the_evaluator():
    ws, ev = some(3), N.IndependentEvaluator(991, count=2, B=4)
    many = F.measure(ev, ws)
    for w, m in zip(ws, many):
        one = ev.measure(w)
        for k in one:
            assert max(abs(a - b) for a, b in zip(one[k], m[k])) < 2e-3, (one, m)
    fx = [N.Fixed(R.inverse(lr=x, wd=1e-4)) for x in (1e-3, 3e-3)]
    for w, m in zip(fx, F.measure(ev, fx)):
        one = ev.measure(w)
        assert max(abs(a - b) for k in one for a, b in zip(one[k], m[k])) < 2e-3


def test_practice_gradient_equals_the_pupils_and_rows_do_not_mix():
    ws = some(3)
    fl = F.Flock(ws, ("x",), 16, b=4)
    l, g = fl.grad(fl.init(), 3, False)
    for i, w in enumerate(ws):
        p = N.Pupil(w, ("x",), 16, B=4)
        l1, g1 = p.grad(p.init(), 3, False)
        assert abs(float(l1) - float(l[i])) < 1e-4 and torch.allclose(g[i], g1[0], atol=2e-3 * float(g1.abs().max()) + 1e-6)
    other = F.Flock([ws[0], ws[2], ws[1]], ("x",), 16, b=4)
    l2, _ = other.grad(other.init(), 3, False)
    assert torch.allclose(l2[[0, 2, 1]], l, atol=1e-5)


def test_equal_editors_make_equal_descendants_wherever_they_stand():
    """The renamed ancestor of the frozen-ancestor experiment, now inside one batch."""
    e, r = some(2, 16, 5), some(1, 16, 9)[0]
    new, h, rec = F.modify(F.Many.of([e[0], e[1], e[0]]), [r] * 3, ("y",), 24, b=4)
    d = [N.digest(x) for x in new]
    assert d[0] == d[2] != d[1] and rec["steps"] == 24 and not any(rec["identity"])


def test_deep_practice_reaches_the_editor():
    ws = some(2)
    fl = F.Flock(ws, ("z",), 16, deep=1.0, pool=[some(2, 16, 20)], b=4, m=2)
    l, g = fl.grad(fl.init(), 0, False)
    assert l.shape == (2,) and torch.isfinite(g).all() and (g.abs().sum(1) > 0).all()
