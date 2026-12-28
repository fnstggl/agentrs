"""Mechanisms added after the first diagnoses: remembered evidence, multiplicative activations, evidence weights, new activations grown inside a world."""
import copy

import numpy as np
import pytest
import torch

from swm2.discovery import episodes as EP
from swm2.discovery import grow as GR
from swm2.discovery import neural as N


@pytest.fixture(scope="module")
def data():
    fams = ("power", "regime", "nlperm", "cut")
    return EP.groups([EP.episode(("unit", f, i, "mech", 0), K=6, Q=2)[0] for f in fams for i in range(2)])


def test_recall_with_full_trust_is_the_closed_form_belief(data):
    a, b = N.Learner("solve", seed=0), N.Learner("recall", seed=0)
    N.adopt(b, N.save(a))
    with torch.no_grad():
        b.fast.net[4].bias.fill_(30.0)
    assert np.allclose(N.curves(a, data)[1], N.curves(b, data)[1], atol=2e-3)


def test_recall_can_ignore_a_run_completely(data):
    """With weight zero on the first runs the belief must be the one built from the last run alone."""
    m = N.Learner("recall", seed=0)
    g = data[("kin", 1)]
    b = N.batch(g, np.arange(2))

    class Last(torch.nn.Module):
        def forward(self, x):                                                  # x[..., 12] = 1 for the newest run
            return (x[..., 12:13] - 0.5) * 80

    m.fast.net = Last()
    c = m.adapt(b["runs"], b["dt"], [6])[6]
    one = {k: v[:, 5:6] for k, v in b["runs"].items()}
    d = N.Learner("solve", seed=0)
    N.adopt(d, N.save(m))
    e = d.adapt(one, b["dt"], [1])[1]
    x, y = (q[0] * q[1].view(-1, 1, 1, 1) for q in (c, e))
    seen = b["runs"]["pres"][:, 5].amax(1) > 0
    assert torch.allclose(x[seen], y[seen], atol=0.02 * float(y.abs().max()))


def test_multiplicative_activations_run_in_both_forms(data):
    """Step form (rollouts) and whole-run form (training) must agree, and the exponents must get a gradient."""
    m = N.Learner("solve", seed=0, logs="wide", trust=True)
    for g in data.values():
        b = N.batch(g, np.arange(2), None, 2, np.random.default_rng(0))
        l, _ = m.loss(b, horizon=8, rel=0.5, rng=np.random.default_rng(1))
        m.zero_grad()
        l.backward()
        assert float(m.slow.expo.weight.grad.abs().sum()) > 0 and torch.isfinite(l)
        assert m.kappa.grad is not None and torch.isfinite(m.kappa.grad)


def test_new_activations_leave_the_old_learner_untouched_and_rejection_returns_it(data):
    m = N.Learner("solve", seed=0)
    before = copy.deepcopy(m.state_dict())
    b = N.batch(data[("kin", 1)], np.array([0]))
    g, log = GR.grow2(m, GR.fresh(), b["runs"], b["dt"], steps=4, keep_out=False)
    assert g.slow.B == m.slow.B + 6 and all(torch.equal(v, before[k]) for k, v in m.state_dict().items())
    old = {k: v for k, v in g.slow.old.state_dict().items()}
    assert all(torch.equal(v, before["slow." + k]) for k, v in old.items())
    h, log = GR.grow2(m, GR.fresh(), b["runs"], b["dt"], steps=0, keep_out=True)
    assert log["adopted"] or h is m


def test_grown_learner_predicts_step_by_step_as_over_the_whole_run(data):
    """The enlarged network also has two forms; the hidden state of old and new parts must not mix."""
    m = N.Learner("solve", seed=0)
    g = GR.sprout(m, GR.fresh())
    b = N.batch(data[("lvl", 1)], np.array([0]))
    d, r, w = N.prepare({k: v[0] for k, v in b["runs"].items()}, b["dt"].repeat(6))
    f, act, *_ = N.relations(d)
    whole = g.slow(f, act)
    s = torch.zeros(f.shape[1:3] + (g.slow.mem,))
    for t in range(3):
        h, st, c = g.slow.pre(f[t:t + 1])
        s = g.slow.cell(h[0], c[0] * act[t][:, None, None], s)
        assert torch.allclose(torch.cat([st[0] * act[t][:, None, None], s], -1), whole[t], atol=1e-5)


@pytest.mark.parametrize("kind", ["solve", "recall"])
def test_growing_agent_completes_an_episode(kind):
    from swm2.discovery import neural_agent as NA
    from swm2.discovery import worlds as W
    w = W.World("unit", "power", 1, "mech", 0)
    j = W.Judge(w)
    m = N.Learner(kind, seed=0)
    r = NA.run_episode(m, w, j, 0, "random", start=None, when=(4, 6), steps=2)
    assert len(r["adopted"]) == 2 and np.isfinite(r["J"]) and r["e"][0] == NA.run_episode(m, w, j, 0, "random")["e"][0]


def test_full_equals_refine_when_every_run_is_trusted(data):
    a, b = N.Learner("refine", seed=0), N.Learner("full", seed=0)
    N.adopt(b, N.save(a))
    with torch.no_grad():
        b.fast.net[4].bias.fill_(30.0)
    assert np.allclose(N.curves(a, data)[1], N.curves(b, data)[1], atol=3e-3)


def test_hidden_state_scales_activations_the_same_in_training_and_rollout(data):
    m = N.Learner("solve", seed=0, logs="wide", touch=True)
    g = next(iter(data.values()))
    b = N.batch(g, np.arange(2), np.arange(4))
    q = {k: v[:, 0, 0] for k, v in b["q"].items()}
    with torch.no_grad():
        d, _, _ = N.prepare(q, b["dt"])
        psi, _, _ = m.activations(d)
        z = m.slow.touch.weight.clone()
        m.slow.touch.weight.zero_()
        plain, _, _ = m.activations(d)
        m.slow.touch.weight.copy_(z)
        Bs = m.slow.Bs
        assert not torch.allclose(psi[..., :Bs], plain[..., :Bs]) and torch.allclose(psi[..., Bs:], plain[..., Bs:])
        c = torch.randn(2, psi.shape[1], psi.shape[3], m.slow.B) * 0.02
        c0 = {"y0": q["y"][:, 0], "x0": q["x"][:, 0], **{k: q[k] for k in ("u", "on", "cl", "adj", "pres")}}
        _, Y = m.unroll(c, c0, 1, b["dt"])
        r = torch.einsum("lnsb,lnsb->ln", psi[:, :, 0], c)
        want = q["y"][:, 0, 0] + b["dt"][:, None] * r * q["pres"][:, 0]
        assert torch.allclose(Y[1][:, 0], want, atol=1e-4)


def test_revision_starts_as_solve_and_finds_a_change_when_told_what_counts(data):
    a = N.Learner("solve", seed=0)
    q = N.Learner("revise", seed=0)
    N.adopt(q, N.save(a))
    g = next(iter(data.values()))
    b = N.batch(g, np.arange(2), np.arange(6))
    with torch.no_grad():
        q.fast.stay.fill_(30.0)
        q.fast.left.bias.fill_(-30.0)
        x, y = a.adapt(b["runs"], b["dt"])[-1][0], q.adapt(b["runs"], b["dt"])[-1][0]
        assert torch.allclose(x, y, atol=1e-4)
        q.fast.stay.fill_(0.0)
        q.fast.lin.weight[0, 9] = 60.0                                         # "only the newest run counts"
        real = lambda o: o[0] * o[1].view(-1, 1, 1, 1)                         # the unit of the coefficients is the size of all rates seen so far
        x = real(a.adapt(b["runs"], b["dt"])[-1])
        z = real(q.adapt(b["runs"], b["dt"])[-1])
        w = real(a.adapt({k: v[:, 5:6] for k, v in b["runs"].items()}, b["dt"])[-1])
    assert (z - w).abs().max() < 0.05 * (x - w).abs().max()


def test_union_equals_refine_when_everything_is_kept(data):
    a, b = N.Learner("refine", seed=0), N.Learner("union", seed=0)
    N.adopt(b, N.save(a))
    with torch.no_grad():
        b.fast.stay.fill_(30.0)
        b.fast.left.bias.fill_(30.0)
    assert np.allclose(N.curves(a, data)[1], N.curves(b, data)[1], atol=3e-3)
