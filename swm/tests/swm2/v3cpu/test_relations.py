"""The sequential learner over relations: what must hold before training means anything."""
import numpy as np
import pytest
import torch

from swm2.v3cpu import relations as RE

CUTS = (8, 12, 16)


@pytest.fixture(scope="module")
def ep():
    g = torch.Generator().manual_seed(3)
    X = torch.randn(3, 40, RE.D, generator=g)
    X[:, :, 6:] = 0
    y = (X[:, :, 0] * X[:, :, 1] > 0).long() + (X[:, :, 2] > 1).long()
    return {"X": X[:, :20], "y": y[:, :20], "Xq": X[:, 20:], "yq": y[:, 20:], "k": torch.tensor([3, 3, 4])}


def model(**k):
    torch.manual_seed(0)
    m = RE.Relations(K=3, M=2, H=8, first=2, again=1, **k)
    with torch.no_grad():
        for p in (m.out.weight, m.global_[-1].weight, m.trust[-1].weight):
            p.normal_(0, 0.2, generator=torch.Generator().manual_seed(5))
    return m


def forecasts(m, ep, **k):
    return [a.detach() for a, *_ in m.acquire(ep["X"], ep["y"], ep["k"], CUTS, ep["Xq"], **k)[0]]


def test_each_left_out_forecast_is_the_forecast_without_that_row(ep):
    m = model(rule="none").double()
    X, y = ep["X"][:, :9].double(), ep["y"][:, :9]
    f = m.start(3)
    f = {q: v.double() for q, v in f.items()}
    cast = lambda R: {q: (v.double() if torch.is_tensor(v) and v.is_floating_point() else tuple(t.double() for t in v) if isinstance(v, tuple) else v) for q, v in R.items()}
    seen = {}
    m.calibrated = lambda f, live, mean, var, n, mask: (mean, var)
    mean, var = m.left_out(f, cast(m.rows(X, y, ep["k"])))
    for j in (0, 4, 8):
        keep = [i for i in range(9) if i != j]
        mu, v = m.forecast(f, cast(m.rows(X[:, keep], y[:, keep], ep["k"])), X[:, [j]])
        assert torch.allclose(mean[:, :, j], mu[:, :, 0], atol=1e-8)
        assert torch.allclose(var[:, :, j], v[:, :, 0] + f["noise"].exp() + 1e-2, atol=1e-8)


def test_later_rows_change_nothing_before(ep):
    m, X, y = model(), ep["X"].clone(), ep["y"].clone()
    a = forecasts(m, ep)
    X[:, 12:] = 5.0
    y[:, 12:] = 0
    b = forecasts(m, dict(ep, X=X, y=y))
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and not torch.allclose(a[2], b[2], atol=1e-3)


def test_names_and_orders_do_not_matter(ep):
    m, a = model(), None
    a = forecasts(m, ep)
    p = torch.randperm(RE.D, generator=torch.Generator().manual_seed(1))
    b = forecasts(m, dict(ep, X=ep["X"][:, :, p], Xq=ep["Xq"][:, :, p]))
    q = torch.tensor([2, 0, 1, 3])
    c = forecasts(m, dict(ep, y=q[ep["y"]]))
    for x, u, v in zip(a, b, c):
        assert torch.allclose(x, u, atol=2e-3)
        assert torch.allclose(x[:2, :, :3], v[:2][:, :, q[:3]], atol=2e-3)


def test_gradient_through_several_revisions_is_right(ep):
    """Finite differences in double precision, through three consecutive learning decisions"""
    m = model().double()
    e = {q: v.double() if v.is_floating_point() else v for q, v in ep.items()}
    start, rows = m.start, m.rows
    m.start = lambda B: {q: v.double() for q, v in start(B).items()}
    def loss():
        out, _ = m.acquire(e["X"], e["y"], e["k"], CUTS, e["Xq"])
        return -RE.right(out[-1][0], e["yq"]).mean()
    m.zero_grad()
    loss().backward()
    r = torch.Generator().manual_seed(2)
    for p in (m.cell.weight_ih, m.out.weight, m.look[0].weight, m.a0, m.h0):
        v = torch.randn(p.shape, generator=r, dtype=p.dtype)
        v /= v.norm()
        want, h = float((p.grad * v).sum()), 1e-5
        with torch.no_grad():
            p += h * v
            up = float(loss())
            p -= 2 * h * v
            down = float(loss())
            p += h * v
        assert abs((up - down) / (2 * h) - want) < 1e-5 + 1e-3 * abs(want), (want, (up - down) / (2 * h))


@pytest.mark.parametrize("rule", ["learned", "descent", "none"])
def test_every_rule_runs_and_only_revision_moves_the_form(ep, rule):
    m = model(rule=rule)
    _, f = m.acquire(ep["X"], ep["y"], ep["k"], CUTS, ep["Xq"], graph=False)
    same = torch.allclose(f["a"], m.start(3)["a"])
    assert same == (rule == "none") and torch.isfinite(f["logw"]).all()


def test_the_state_in_bytes_is_the_same_learner_as_in_training(ep):
    """The four calls of the driver, one problem at a time, against ``acquire`` on the batch; coordinates given"""
    from swm2.v3cpu import learner as LE
    from swm2.v3cpu import state as ST
    from swm2.v3cpu import work as WO
    m, i, cuts = model(), 1, (8, 16)
    out, f = m.acquire(ep["X"], ep["y"], ep["k"], cuts, ep["Xq"], graph=False)
    a = LE.Sequential(m, 3, RE.D, WO.Table({"relate": {"8": 5}, "relate ahead": {"8": 1}}), coords="given")
    X, y, Xq = ep["X"][i].double().numpy(), ep["y"][i].numpy(), ep["Xq"][i].double().numpy()
    xy = [(x, c) for x, c in zip(X, y)]
    b, _ = a.start(xy[:8], 0)
    for j in range(2):
        g = ST.unpack(a.predict(b, list(Xq))[0])
        p = np.log((np.exp(g["lp"]) * np.exp(g["logw"])[:, None, None]).sum(0))
        assert np.allclose(p, out[j][0][i, :, :3].detach().numpy(), atol=2e-3)
        if j == 0:
            before = b
            z, _ = a.predict(b, [x for x, _ in xy[8:16]])
            b, _ = a.update(b, z, xy[8:16], True)
    z, _ = a.predict(before, [x for x, _ in xy[:8]])
    rep = ST.unpack(a.update(before, z, xy[:8], True)[0])
    assert len(rep["y"]) == 8 and np.allclose(rep["logw"], ST.unpack(before)["logw"])        # repeated rows are neither evidence nor weight
    for cut in LE.CUTS[1:]:
        c = LE.Sequential(m, 3, RE.D, a.work, coords="given", cut=cut)
        s, _ = c.start(xy[:8], 0)
        z, _ = c.predict(s, [x for x, _ in xy[8:16]])
        assert np.isfinite(ST.unpack(c.update(s, z, xy[8:16], True)[0])["a"]).all()


def test_problems_without_any_varying_input_are_survived(ep):
    """Real tables contain them: then only the shares of the classes can be learned"""
    m, X = model(), ep["X"].clone()
    X[0] = 0
    l, _ = RE.lesson(m, dict(ep, X=X, Xq=torch.where(torch.arange(3)[:, None, None] == 0, 0 * ep["Xq"], ep["Xq"])), CUTS)
    l.backward()
    assert torch.isfinite(l) and all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_only_the_messages_after_row_eight_are_exchanged():
    """R000034/F80: same bytes, same forecast of rows 9 to 16, then other messages; own messages change nothing; a learner without messages does not feel the exchange"""
    from swm2.v3cpu import host as H
    from swm2.v3cpu import panel as PA
    from swm2.v3cpu import work as WO
    h, work = H.Host("mech", 12, 2000), WO.Table()
    i = next(i for i in range(12) if not h.repeats[i])
    torch.manual_seed(3)
    for late in ("full", "blind"):
        m = RE.Relations(K=2, M=2, H=8, late=late)
        with torch.no_grad():
            for p in (m.out.weight, m.global_[-1].weight):
                p.normal_(0, 0.3)
        out = {r["arm"]: r for r in PA.related(h, i, m.eval(), work, 0, "x")}
        assert out["late open"]["end"] == out["active32"]["end"] and abs(out["late open"]["loss"] - out["active32"]["loss"]) < 1e-9
        assert len({out[a]["start"] for a in out if a.startswith("late")} | {out["active8"]["start"]}) == 1
        assert out["late own"]["exchanged"] == 0 and (out["late donor"]["exchanged"] > 0) == (late == "full")
        assert h.source[int(out["late donor"]["donor"].split()[1])] != h.source[i]
        assert (out["late donor"]["end"] != out["late own"]["end"]) == (late == "full")          # the rival has no messages to exchange
    f = m.start(2)
    ep = dict(X=torch.randn(2, 16, m.D), y=torch.randint(0, 2, (2, 16)), k=torch.tensor([2, 2]))
    R = m.rows(ep["X"], ep["y"], ep["k"])
    S = m.rows(ep["X"], 1 - ep["y"], ep["k"])                                                # the blind rival cannot tell right from wrong labels after row 8
    a, b = m.revise(f, R, False), m.revise(f, S, False)
    assert torch.equal(a["a"], b["a"]) and torch.equal(a["h"], b["h"])
    f8 = (m.revise(f, m.rows(ep["X"][:, :8], ep["y"][:, :8], ep["k"]), False), m.revise(f, m.rows(ep["X"][:, :8], torch.tensor([[0, 1] * 4] * 2), ep["k"]), False))
    assert not torch.equal(f8[0]["a"], f8[1]["a"])


def test_every_rule_can_go_on_longer_than_it_was_trained():
    """The arm "restart32 long" asks for ten rounds; ordinary descent has step sizes for four (relate-dev stopped there on 2026-12-28)"""
    for rule in ("learned", "descent"):
        m = RE.Relations(D=5, K=2, M=2, rule=rule)
        R = m.rows(torch.randn(1, 12, 5), torch.randint(0, 2, (1, 12)), torch.tensor([2]))
        f = m.start(1)
        for t in range(m.first + 3 * m.again):
            f = m.revise(f, R, False, None, t)
        assert all(torch.isfinite(v).all() for v in f.values())
