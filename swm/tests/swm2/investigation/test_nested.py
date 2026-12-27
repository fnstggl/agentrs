"""The three-level mechanism: vector arithmetic equals the rule per tensor, gradients are right at every level, copies are copies."""
import numpy as np
import pytest
import torch

from swm2.investigation import child as CH
from swm2.investigation import nested as N
from swm2.investigation import rule as R


def test_vector_step_equals_rule_per_tensor():
    g = torch.Generator().manual_seed(0)
    sh = [(5, 7), (1, 7), (7, 3), (1, 3)]
    dep, isw = [0, 0, 1, 1], [1, 0, 1, 0]
    lay = N.Layout(sh, dep, isw)
    P = [torch.randn(3, *s, generator=g) for s in sh]
    z = torch.rand(3, 4, R.D, generator=g) * 2 - 1
    m, v = [torch.zeros_like(p) for p in P], [torch.zeros_like(p) for p in P]
    x, a, b = lay.join(P), torch.zeros(3, 66), torch.zeros(3, 66)
    c = [R.decode(z[:, i], dep, [bool(i) for i in isw], 20) for i in range(4)]
    d = N.decode(z, lay, 20)
    for t in range(6):
        G = [torch.randn(p.shape, generator=g) for p in P]
        P, m, v = CH.step(c, P, G, m, v, torch.full((3,), t))
        x, a, b = N.step(d, lay, x, lay.join(G), a, b, t)
        assert torch.allclose(lay.join(P), x, atol=1e-5) and torch.allclose(lay.join(v), b, atol=1e-6)


@pytest.fixture
def exact():
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(torch.float32)


class Bowl:
    """A tiny differentiable trainee in 64 bits: B quadratic problems with curvature of their own; judging uses another centre."""
    B, T = 3, 16

    def __init__(self):
        self.layout = N.Layout([(4, 2), (1, 2)], [0, 1], [1, 0])
        self.layout.count, self.layout.dep, self.layout.isw = (x.double() for x in (self.layout.count, self.layout.dep, self.layout.isw))
        g = torch.Generator().manual_seed(1)
        self.A, self.c, self.q, self.x = torch.rand(3, 10, generator=g) * 3 + 0.2, torch.randn(3, 10, generator=g), torch.randn(3, 10, generator=g) * 0.3, torch.randn(3, 10, generator=g)

    def init(self, which=0):
        return self.x * (1 + which)

    def grad(self, P, t, graph, which=0):
        q = P if P.requires_grad else P.detach().requires_grad_(True)
        l = (self.A * (torch.tanh(q) - self.c) ** 2).mean(1)
        return l, torch.autograd.grad(l.sum(), q, create_graph=graph)[0]

    def judge(self, P):
        return (self.A * (torch.tanh(P) - self.c - self.q) ** 2).mean(1)


def test_gradient_through_experiments_and_constructed_algorithm(exact):
    """d(independent loss of the fresh target)/d(researcher) against a central difference, experiments included."""
    torch.manual_seed(0)
    w = N.Researcher(8)
    with torch.no_grad():
        w.out.weight.normal_(0, 0.1)
        w.base.mul_(0.5)                                                                     # away from the limits, where the passed gradient is the true derivative
    tr = Bowl()

    def value():
        h, _ = N.investigate(w, tr, 2, True)
        return tr.judge(N.drive(w, tr, tr.init(1).clone().requires_grad_(True), 16, h, False, 1, True)[0]).mean()
    par = list(w.parameters())
    g = torch.autograd.grad(value(), par)
    d = [torch.randn_like(p) for p in par]
    keep = [p.detach().clone() for p in par]

    def at(e):
        with torch.no_grad():
            for p, k, x in zip(par, keep, d):
                p.copy_(k + e * x)
        return float(value().detach())
    num, ana = (at(1e-6) - at(-1e-6)) / 2e-6, float(sum((a * b).sum() for a, b in zip(g, d)))
    assert abs(num - ana) < 1e-4 * max(abs(num), 1e-3)
    at(0)
    # the experiments matter for the gradient: without them (state thrown away) it is another number
    h0 = tr.judge(N.drive(w, tr, tr.init(1).clone().requires_grad_(True), 16, None, False, 1, True)[0]).mean()
    other = float(sum((a * b).sum() for a, b in zip(torch.autograd.grad(h0, par), d)))
    assert abs(other - ana) > 1e-4 * abs(ana)


def test_improver_learns_from_the_research_performance_of_what_it_modified():
    """Level 3: the gradient reaches the improver only through the modified researcher's independent results, and a step along it helps on the same problem."""
    torch.manual_seed(0)
    imp, res = N.Researcher(16, lr=1e-3), N.Researcher(8, lr=1e-3)
    with torch.no_grad():
        imp.out.weight.normal_(0, 0.02)
    before = N.digest(res)
    f = lambda: N.research(imp, N.Pupil(res, ("t",), 8, B=4), J=1)
    l = f()
    g = torch.autograd.grad(l, list(imp.parameters()))
    n = float(sum((x ** 2).sum() for x in g) ** 0.5)
    assert n > 0 and N.digest(res) == before                                                  # the recipient given is never changed in place
    with torch.no_grad():
        for p, x in zip(imp.parameters(), g):
            p.sub_(0.02 * x / n)
    assert float(f()) < float(l)


def test_same_numbers_same_result_and_names_do_not_matter():
    a = N.Researcher(8)
    b = N.clone(a)
    t = N.Targets(("same",), 4)
    x, y = (float(N.research(w, N.Targets(("same",), 4), graph=False)) for w in (a, b))
    assert x == y and N.digest(a) == N.digest(b)
    assert torch.equal(t.init(0), N.Targets(("same",), 4).init(0)) and not torch.equal(t.init(0), t.init(1))   # fresh targets are fresh


def test_blinding_the_researcher_changes_what_it_does():
    torch.manual_seed(0)
    a = N.Researcher(8)
    with torch.no_grad():
        a.out.weight.normal_(0, 0.3)
    t = N.Targets(("blind",), 4)
    hide = lambda f: torch.cat([f[..., :6], f[..., 6:] * 0], -1)
    assert float(N.research(a, t, graph=False)) != float(N.research(a, t, graph=False, seen=hide))


def test_a_rule_number_at_its_limit_is_not_dead():
    x = torch.tensor([-1.2, -1.0, 0.0, 1.0, 1.2], requires_grad=True)
    for sign, alive in ((1.0, [0, 1, 1, 1, 1]), (-1.0, [1, 1, 1, 1, 0])):                    # descent moves against the gradient: inward passes, outward does not
        g, = torch.autograd.grad((sign * R.hold(x, -1.0, 1.0)).sum(), x)
        assert (g != 0).int().tolist() == alive
    lay = N.Layout([(4, 3), (1, 3)], [0, 1], [1, 0])                                          # the usual starting point has six numbers on a limit: all twelve must have a gradient in one direction
    z0 = R.inverse(lr=1e-2, wd=1e-3).expand(1, 2, -1)
    got = torch.zeros(R.D)
    g = torch.Generator().manual_seed(0)
    for sign in (1, -1):
        z = z0.clone().requires_grad_(True)
        P, m, v = torch.randn(1, 15, generator=g), torch.zeros(1, 15), torch.zeros(1, 15)
        for t in range(5):
            P, m, v = N.step(N.decode(z, lay, 6), lay, P, torch.randn(1, 15, generator=g), m, v, t)
        got += torch.autograd.grad(sign * (P * torch.randn(1, 15, generator=g)).sum(), z)[0].abs().sum((0, 1))
    assert (got > 0).all(), dict(zip(R.NAMES, got.tolist()))


def test_a_run_that_diverges_is_the_worst_result_and_not_a_missing_one():
    t = N.Targets(("diverge",), 4, "unseen")
    t.judge = lambda P, f=t.judge: f(P) * torch.tensor([1.0, float("nan"), float("inf"), 1.0])
    r = float(N.research(N.Fixed(R.inverse(lr=1e-3, wd=1e-4)), t, 0, 8, graph=False))
    assert np.isfinite(r) and r > 1.5
    assert N.outcome(torch.tensor([0.5, 2.0, 1e9, float("nan")])).tolist() == pytest.approx([0.5, 2.0, 2 + np.log(10), 2 + np.log(10)])


def test_a_probe_leaves_no_trace_in_the_recipient():
    """R000005/F14: whatever was tried on a copy, the final training starts from the recipient, bit by bit."""
    from swm2.investigation import investigator as I
    torch.manual_seed(0)
    R0 = {"maker": I.Investigator(d=32, blocks=2, depth=1, slots=4, K=1, hidden=8, dec=32), "pupil": N.Researcher(8)}
    for name, r0 in R0.items():
        want, res = N.pack(r0), []
        for lr in (1e-4, 3e-2):
            tr = N.trainee(N.clone(r0), ("probe", name), 24, **({} if name == "maker" else {"B": 2}))
            assert torch.equal(tr.init(0), want)
            N.drive(N.Fixed(R.inverse(lr=lr, wd=1e-4)), tr, tr.init(0), N.CHUNK, None, True)
            assert torch.equal(tr.init(0), want) and torch.equal(tr.init(1), want)
            res.append(N.drive(N.Fixed(R.inverse(lr=1e-3, wd=1e-4)), tr, tr.init(1), 8, None, False, 1)[0])
        assert torch.equal(*res)
        assert torch.equal(N.pack(r0), want)
    tr = N.trainee(N.clone(R0["maker"]), ("probe", "old"), 24)
    tr.init = lambda which=0: N.pack(tr.net)                                                  # the old way is caught
    N.drive(N.Fixed(R.inverse(lr=3e-2, wd=1e-4)), tr, tr.init(0), N.CHUNK, None, True)
    assert not torch.equal(tr.init(1), N.pack(R0["maker"]))


@pytest.mark.parametrize("J", [0, 1, 2])
def test_every_arm_has_the_same_number_of_steps_in_practice_and_when_judged(monkeypatch, J):
    """R000005/F16."""
    seen, old = [], N.Targets.grad

    def count(self, P, t, graph, which=0):
        seen.append((self.T, which, t))
        return old(self, P, t, graph, which)
    monkeypatch.setattr(N.Targets, "grad", count)
    who, totals = N.Researcher(8), set()
    pup = N.Pupil(who, ("count",), 8, B=2, how={"J": J})
    for i in range(8):
        seen.clear()
        pup.value(pup.init(), ("count", i))
        T = seen[0][0]
        assert len(seen) == T + 16 and sum(w == 0 for _, w, _ in seen) == 8 * J
        totals.add((T, len(seen)))
    assert totals <= {(16, 32), (24, 40), (32, 48)} and len(totals) > 1
    ev = N.IndependentEvaluator(5, count=2, B=2)
    seen.clear()
    ev.measure(who, J, sets=("unseen",))
    assert len(seen) == sum(t.T + 16 for t in ev.new)
