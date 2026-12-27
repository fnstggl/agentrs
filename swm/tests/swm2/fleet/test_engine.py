"""The batched engine computes what the reference code computes, and its rows are independent."""
import numpy as np
import pytest
import torch

from swm2.fleet import engine as F
from swm2.fleet import pool as PO
from swm2.fleet import recurse as RC
from swm2.investigation import nested as N
from swm2.investigation import sources as S

DEV = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
f64 = torch.float64


class Same:
    """The problems of nested.Targets behind the interface of the batched engine."""

    def __init__(self, t, dev):
        c = lambda x: x.to(dev, f64) if x.is_floating_point() else x.to(dev)
        self.t, self.T, self.cut, self.layout = t, t.T, t.cut, F.net_layout(t.lay, t.hid, dev, f64)
        self.X, self.y, self.Xq, self.yq, self.mask, self.wsc, self.rows = (c(x) for x in (t.ep["X"], t.ep["y"], t.ep["Xq"], t.ep["yq"], t.mask, t.wsc, t.rows))
        self.ar, self.P0, self.B = torch.arange(t.B, device=dev)[:, None], {w: c(t.init(w)) for w in (0, 1)}, t.B

    def init(self, which=0):
        return self.P0[which]

    def grad(self, P, t, graph, which=0):
        i = self.rows[(t + 37 * which) % 80]
        l, G = F.child_grad(self.layout.split(P * self.wsc), self.X[self.ar, i], self.y[self.ar, i], self.mask)
        return l, self.layout.join(G) * self.wsc

    def judge(self, P):
        return F.child_loss(self.layout.split(P * self.wsc), self.Xq, self.yq, self.mask)

    def kept(self, P):
        return F.child_loss(self.layout.split(P * self.wsc), self.X[:, self.cut:], self.y[:, self.cut:], self.mask)


def double(t):
    """nested.Targets in 64 bits."""
    t.ep = {k: (v.double() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in t.ep.items()}
    k = t.layout.n
    t.layout.count = t.layout.count.double()
    t.layout.dep = torch.tensor([2 * (i // 2) / max(1, k - 2) for i in range(k)], dtype=f64)
    t.wsc = t.wsc.double()
    i = t.init
    t.init = lambda w=0: i(w).double()
    return t


def pair(seed, keep, dev, J):
    torch.manual_seed(seed)
    r = N.Researcher(16, sight=N.KEPT if keep else 0)
    torch.nn.init.normal_(r.out.weight, 0, 0.1)
    r = r.double()
    r.base = N.R.inverse(lr=r.cfg["lr"], wd=1e-4).double()
    t = double(N.Targets(("parity", seed), 3, "practice", keep))
    old = N.research(r, t, J, N.share(t, J))
    og = torch.cat([g.reshape(-1) for g in torch.autograd.grad(old, list(r.parameters()))])
    c = F.Controller(16, N.KEPT if keep else 0, dev, f64)
    th = N.pack(r).to(dev).requires_grad_(True)
    new = F.research(c.bind(th), Same(t, dev), J).mean()
    return old, og, new, torch.autograd.grad(new, th)[0][0]


@pytest.mark.parametrize("dev", DEV)
@pytest.mark.parametrize("seed,keep,J", [(0, 0.0, 0), (1, 0.0, 2), (2, 0.25, 0), (3, 0.25, 1)])
def test_equals_the_reference_in_loss_and_meta_gradient(dev, seed, keep, J):
    old, og, new, g = pair(seed, keep, dev, J)
    assert abs(float(old) - float(new)) < 1e-9
    assert og.norm() > 1e-6 and (og - g.cpu()).norm() / og.norm() < 1e-6


@pytest.mark.parametrize("dev", DEV)
def test_written_out_gradient_equals_autograd_and_so_does_its_derivative(dev):
    torch.manual_seed(0)
    lay = F.net_layout(3, 8, dev, f64)
    P = torch.randn(5, lay.N, dtype=f64, device=dev, requires_grad=True)
    X, y = torch.randn(5, 9, F.D, dtype=f64, device=dev), torch.randint(0, 3, (5, 9), device=dev)
    mask, act = (torch.arange(5) < 3)[None].expand(5, -1).to(dev), torch.tensor([1, 0, 1, 0, 0], dtype=torch.bool, device=dev)[:, None, None]
    hm = (torch.arange(8)[None] < torch.tensor([8, 4, 6, 8, 3])[:, None]).double()[:, None].to(dev)
    l, G = F.child_grad(lay.split(P), X, y, mask, act, hm)
    g = torch.autograd.grad(F.child_loss(lay.split(P), X, y, mask, act, hm).sum(), P, create_graph=True)[0]
    d = torch.randn_like(P)
    assert torch.allclose(lay.join(G), g, atol=1e-12)
    a, b = (torch.autograd.grad((q * d).sum(), P, retain_graph=True)[0] for q in (lay.join(G), g))
    assert b.norm() > 1e-3 and torch.allclose(a, b, atol=1e-11)


def world(dev, dtype=torch.float32, kind="develop"):
    try:
        return PO.Pool(kind, dev, dtype)
    except FileNotFoundError:
        pytest.skip("pools not built")


@pytest.mark.parametrize("dev", DEV)
def test_rows_are_independent_bit_by_bit(dev):
    p, c = world(dev), F.Controller(16, device=dev)
    th = c.fresh(0, 1, 2, 1) + 0.03 * torch.randn(1, c.layout.N, generator=torch.Generator().manual_seed(1)).to(dev)
    st = [("a", 0), ("b", 0), ("c", 0), ("b", 0)]

    def go(th, st):
        q = th.detach().requires_grad_(True)
        l = F.research(c.bind(q), F.Targets(p, st, ("s", 0), 4, "wide"), 1).reshape(4, -1).mean(1)
        return l.detach(), torch.autograd.grad(l.sum(), q)[0]
    l, g = go(th, st)
    assert torch.equal(l[1], l[3]) and torch.equal(g[1], g[3])                                # the same researcher under another name
    t2 = th.clone()
    t2[2] = float("nan")                                                                     # one row diverges completely
    l2, g2 = go(t2, st[:2] + [("z", 9)] + st[3:])
    for i in (0, 1, 3):
        assert torch.equal(l[i], l2[i]) and torch.equal(g[i], g2[i])


@pytest.mark.parametrize("dev", DEV)
def test_meta_gradient_equals_finite_difference_through_an_edit(dev, monkeypatch):
    """Level 3: how the edited researcher performs, differentiated in the editor. The pupil's gradient is held constant, so the difference is taken with it held constant too.
    ``rule.hold`` passes a gradient on purpose where a clamp has none (ledger V3), which no difference can show (1 to 14% here); the comparison therefore uses the true clamp."""
    monkeypatch.setattr(F, "hold", lambda x, lo=0.0, hi=1.0: x.clamp(lo, hi))
    p, c = world(dev, f64, "develop"), F.Controller(8, device=dev, dtype=f64)
    th = c.fresh(0) + 0.05 * torch.randn(1, c.layout.N, generator=torch.Generator().manual_seed(2), dtype=f64).to(dev)
    rec = c.fresh(5)
    w = RC.World(B=2, judge_B=2)
    tape = []

    class Taped(RC.Pupils):
        def grad(self, P, t, graph, which=0):
            if self.play:
                return tape[t]
            tape.append(super().grad(P, t, graph, which))
            return tape[-1]

    def f(x, play):
        q = Taped(c, rec, [("s", 0)], w, p, 8)
        q.play = play
        out, _, _ = RC.edit(c.bind(x), q, 8, 0, x.requires_grad)
        return q.judge(out).sum()
    q = th.clone().requires_grad_(True)
    l = f(q, False)
    g = torch.autograd.grad(l, q)[0]
    d = torch.randn(th.shape, generator=torch.Generator().manual_seed(3), dtype=f64).to(dev)
    e = 1e-6
    with torch.no_grad():
        num = (f(th + e * d, True) - f(th - e * d, True)) / (2 * e)
    assert abs(float(num)) > 1e-7 and abs(float((g * d).sum() - num)) < 1e-5 * abs(float(num))


@pytest.mark.skipif(len(DEV) < 2, reason="no GPU")
def test_cpu_and_gpu_agree():
    out = []
    for dev in DEV:
        p, c = world(dev, f64), F.Controller(16, device=dev, dtype=f64)
        q = (c.fresh(0, 1) + 0.01).requires_grad_(True)
        l = F.research(c.bind(q), F.Targets(p, [("a", 0), ("b", 0)], ("s", 1), 4, "wide_new"), 1)
        out.append((l.detach().cpu(), torch.autograd.grad(l.sum(), q)[0].cpu()))
    assert torch.allclose(out[0][0], out[1][0], atol=1e-8) and (out[0][1] - out[1][1]).norm() / out[0][1].norm() < 1e-5


def test_kept_rows_and_judging_rows_never_reach_a_gradient():
    p, c = world("cpu"), F.Controller(16, device="cpu")
    t = F.Targets(p, [("a", 0)], ("s", 0), 8, "wide")
    for s in range(12):
        X, _ = t.batch(s, 1)
        for b in range(8):
            rows = (X[b][:, None] == t.X[b][None]).all(-1).to(int).argmax(1)
            assert (rows < t.cut_[b]).all()
    P, _, _ = F.drive(c.bind(c.fresh(0)), t, t.init(1), 16, None)
    t.yq = (t.yq + 1) % 2
    t.Xq = t.Xq * 0
    assert torch.equal(P, F.drive(c.bind(c.fresh(0)), t, t.init(1), 16, None)[0])


@pytest.mark.parametrize("dev", DEV[-1:])
def test_a_long_edit_can_stop_and_continue_exactly(dev, tmp_path):
    p, c = world(dev), F.Controller(8, device=dev)
    w = RC.World(B=2, judge_B=2, deep=0.3, sub_steps=8)
    th, sub = c.fresh(0, 1), [(c, c.fresh(5, 6))]
    mk = lambda: RC.Pupils(c, th, [("s", 0), ("s", 1)], w, p, 16, sub)
    who = c.bind(c.fresh(7, 8) + 0.02)
    full = RC.course(who, mk(), 16)
    ref, _, _ = RC.edit(who, mk(), 16)
    half = RC.course(who, mk(), 16, stop=8)
    torch.save(half, tmp_path / "s.pt")
    rest = RC.course(who, mk(), 16, state=torch.load(tmp_path / "s.pt", map_location="cpu", weights_only=True))
    assert torch.equal(full["P"], ref) and torch.equal(full["P"], rest["P"]) and torch.equal(torch.cat(full["loss"], 1), torch.cat(rest["loss"], 1))
    lost = {k: (torch.zeros_like(x) if k in ("m", "v") else x) for k, x in half.items()}       # forgetting the moments must show
    assert not torch.equal(full["P"], RC.course(who, mk(), 16, state=lost)["P"])


def test_repeated_judging_rows_count_as_nothing_new():
    X, y = torch.randn(3, 4, 2), torch.tensor([[0, 1, 0, 1]] * 3)
    Xq, yq = X[:, [0, 1, 0, 1]].clone(), y[:, [0, 1, 0, 1]].clone()                            # all copies
    Xq[1, 2:] = 7.0                                                                          # one new row, twice
    yq[1, 2:] = 1
    Xq[2] = torch.arange(8.0).reshape(4, 2) + 50
    assert PO.novelty(dict(X=X, y=y, Xq=Xq, yq=yq, n=torch.tensor([4, 4, 4]))).tolist() == [0, 1, 4]


def test_only_problems_with_enough_new_rows_judge():
    p = world("cpu")
    assert (p.novel[p.index("x", shape=4096)] >= PO.LEAST).all() and (p.novel < PO.LEAST).any()


@pytest.mark.parametrize("dev", DEV)
def test_guard_changes_nothing_in_an_ordinary_training_and_confines_a_diverged_one(dev):
    """engine.Guard: with a limit nobody reaches the learning signal is the plain one bit by bit. One network driven to infinity costs its researcher the plain gradient (not finite)
    but not the guarded one, and the other researcher in the batch notices nothing. Judging never uses a guard."""
    c, pool = F.Controller(8, device=dev, dtype=f64), PO.Pool("practice", dev, f64)
    th = c.fresh("a", "b")

    def grad(guard, blow=False):
        t = F.Targets(pool, [("g", 0), ("g", 1)], ("g",), 4, "short", 0.25)
        t.guard = guard
        if blow:
            t.X = t.X.clone()
            t.X[1] = 1e200
        q = th.clone().requires_grad_(True)
        l = F.research(c.bind(q), t, 0, True).reshape(2, 4).mean(1)
        return l.detach(), torch.autograd.grad(l.sum(), q)[0]
    (l0, g0), (l1, g1) = grad(None), grad(F.Guard(1e30, 0.0))
    assert torch.equal(l0, l1) and torch.equal(g0, g1)
    (_, bad), (lb, good) = grad(None, True), grad(F.Guard(0.3, 0.1), True)
    assert not torch.isfinite(bad[0]).all()
    assert torch.isfinite(good).all() and good[0].norm() > 0 and torch.isfinite(lb).all()
    assert torch.equal(grad(F.Guard(0.3, 0.1))[1][1], good[1])


@pytest.mark.parametrize("dev", DEV)
def test_computing_chunks_again_gives_the_same_gradient(dev):
    c, pool = F.Controller(8, device=dev, dtype=f64), PO.Pool("practice", dev, f64)
    w = RC.World(family="short", B=2, deep=1.0, sub_steps=16, judge_B=2, guard=(0.3, 0.1))
    q = RC.Pupils(c, c.fresh("a", "b"), ["a", "b"], w, pool, 16, [(c, c.fresh("p", "q", "r"))])
    l1, g1 = q.grad(q.start, 0, False)
    f, old = RC.F.FAST, dict(RC.F.FAST)
    keep, RC.F.torch.utils.checkpoint.checkpoint = RC.F.torch.utils.checkpoint.checkpoint, lambda g, *a, use_reentrant, preserve_rng_state, determinism_check, **k: g(*a, **k)
    try:
        l2, g2 = q.grad(q.start, 0, False)
    finally:
        RC.F.torch.utils.checkpoint.checkpoint = keep
    assert torch.equal(l1, l2) and torch.equal(g1, g2) and g1.norm() > 0


@pytest.mark.parametrize("write", [False, True])
def test_recomputing_instead_of_storing_changes_no_number_of_a_practice_step(monkeypatch, write):
    """Networks with kept rows, a guard and a kind of training chosen per step: loss, gradient and count of updates are the same with FAST["again"]."""
    c, pool, out = F.Controller(8, device="cpu", dtype=f64, write=write), PO.Pool("practice", "cpu", f64), []
    used, usual = [], F.torch.utils.checkpoint.checkpoint
    monkeypatch.setattr(F.torch.utils.checkpoint, "checkpoint", lambda f, *a, **k: [used.append(1), usual(f, *a, **k)][1])
    for again in (False, True):
        monkeypatch.setitem(F.FAST, "again", again)
        q = RC.Pupils(c, c.fresh("a", "b"), ["a", "b"], RC.World(family="varied", B=2, guard=(0.3, 0.1)), pool, 16)
        out.append((*q.grad(q.start, 3, False), q.targets))
        assert bool(used) == again
    assert torch.equal(out[0][0], out[1][0]) and torch.equal(out[0][1], out[1][1]) and out[0][2] == out[1][2] and out[0][1].norm() > 0


@pytest.mark.parametrize("dev", DEV)
def test_written_update_function(dev, monkeypatch):
    """A new researcher that may write an update function starts exactly as one that may not; compiled and plain path agree when the function is in use; every written number is learned."""
    pool, plain, c = PO.Pool("practice", dev, f64), F.Controller(8, device=dev, dtype=f64), F.Controller(8, device=dev, dtype=f64, write=True)
    assert c.out == F.R.D + F.EXT and c.layout.N == plain.layout.N + 9 * F.EXT
    a, b = plain.fresh("a"), c.fresh("a")
    t = lambda: F.Targets(pool, [("w", 0)], ("w",), 6, "wide", 0.25)
    assert torch.equal(F.research(plain.bind(a), t(), 0, False), F.research(c.bind(b), t(), 0, False))
    r = np.random.default_rng(0)
    b = b.clone()
    b[:, -(8 + 1) * c.out:] = torch.as_tensor(r.normal(0, 0.3, (1, 9 * c.out)), device=dev)
    out = []
    monkeypatch.setattr(F.torch, "compile", lambda f, **k: f)                                # the function that gets compiled, without the compiler: the same arithmetic
    for on in (False, True):
        monkeypatch.setitem(F.FAST, "on", on)
        monkeypatch.setitem(F.FAST, "fn", {})
        q = b.clone().requires_grad_(True)
        l = F.research(c.bind(q), t(), 0, True).mean()
        out.append((l.detach(), torch.autograd.grad(l, q)[0]))
    assert abs(out[0][0] - out[1][0]) < 1e-9 and torch.allclose(out[0][1], out[1][1], rtol=1e-6, atol=1e-10)
    bias = out[0][1][0, -c.out:]
    assert (bias[F.R.D:].abs() > 0).all()


@pytest.mark.parametrize("dev", DEV)
def test_the_signal_along_an_edit_is_the_gradient_of_the_losses_on_the_way(dev):
    """World.along: <gradient, weights> summed over the steps teaches the editor what the pupil's own losses at the visited weights teach, computed here the long way."""
    c, pool = F.Controller(8, device=dev, dtype=f64), PO.Pool("practice", dev, f64)
    w, seen = RC.World(family="short", B=2, along=1.0), []

    class Kept(RC.Pupils):
        def grad(self, P, t, graph, which=0):
            seen.append((P, t, which))
            return super().grad(P, t, graph, which)
    th = c.fresh("e") + 0.05 * torch.randn(1, c.layout.N, generator=torch.Generator().manual_seed(2), dtype=f64).to(dev)
    q = th.requires_grad_(True)
    p = Kept(c, c.fresh("r"), [("s", 0)], w, pool, 16)
    RC.edit(c.bind(q), p, 16, 0, True)
    assert len(p.path) == 15 and all(float(x.detach().abs().max()) == 0 for x in p.path)     # step 0 does not depend on the editor; the value is zero
    a = torch.autograd.grad(torch.stack(p.path).sum(), q, retain_graph=True)[0]
    b = torch.autograd.grad(sum(p.value(P, which, t).sum() for P, t, which in seen if P.requires_grad), q)[0]
    assert a.norm() > 0 and torch.allclose(a, b, rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize("dev", DEV)
def test_only_new_rows_score_and_copies_do_not_move_a_score(dev):
    """R000007/F21: repeating learning rows among the judging rows must not change the loss."""
    pool = PO.Pool("develop", dev, f64)
    pool.t["fresh"] = torch.ones_like(pool.t["yq"], dtype=torch.bool)
    pool.t["fresh"][:, 64:] = False
    t = F.Targets(pool, [("n", 0)], ("n",), 4, "short", 0.25)
    P = t.init(1)
    a = t.judge(P)
    t.Xq, t.yq = t.Xq.clone(), t.yq.clone()
    t.Xq[:, 64:], t.yq[:, 64:] = t.X[:, :1], t.y[:, :1]
    assert torch.equal(a, t.judge(P))
    t.Xq[:, 0] += 1
    assert not torch.equal(a, t.judge(P))


def test_banks_give_every_unit_its_own_problems():
    from swm2.fleet import banks as BK
    novel = np.r_[np.full(700, 5), np.full(4200, 100)]
    x = BK.allot(novel, "bank_trial", 8)
    assert x.shape == (8, 6, 80) and len(np.unique(x)) == x.size and (novel[x] >= PO.LEAST).all()
    with pytest.raises(RuntimeError):
        BK.allot(novel, "bank_trial", 11)
    b = BK.Bank("bank_trial", "cpu")
    assert np.array_equal(b.index("wide", "R0", ("lineage", 3), 2, shape=80), b.plan[3, 2])
    with pytest.raises(ValueError):
        b.index("wide", "R0", ("lineage", 3), 2, shape=64)
    d = torch.load(PO.DIR + "/bank_trial.pt", weights_only=True)
    i = int(torch.nonzero(~d["fresh"].all(1))[0])                                            # a problem with copies: check the mask row by row
    row = lambda A, y: [(*a, float(b)) for a, b in zip(A.tolist(), y.tolist())]
    have, want = set(row(d["X"][i, :d["n"][i]], d["y"][i, :d["n"][i]])), []
    for r in row(d["Xq"][i], d["yq"][i]):
        want.append(r not in have)
        have.add(r)
    assert d["fresh"][i].tolist() == want


def test_minibatches_of_many_steps_are_those_of_single_steps():
    t = F.Targets(PO.Pool("practice", "cpu"), [("b", 0), ("b", 1)], ("b",), 3, "wide")
    X, y = t.batches(5, 8, 1)
    for k in range(8):
        x, z = t.batch(5 + k, 1)
        assert torch.equal(X[k], x) and torch.equal(y[k], z)


def test_early_sight_shows_the_size_of_the_weights_before_the_first_step_and_changes_nothing_else():
    lay, P = F.ctl_layout(8, 18, "cpu", f64), torch.randn(3, F.ctl_layout(8, 18, "cpu", f64).N, dtype=f64)
    a, b = (F.look(P, None, None, None, None, None, 0, 32, lay, False, e) for e in (False, True))
    d = (a != b).any(0).any(0)
    assert d.nonzero().flatten().tolist() == [10]
    m = torch.zeros_like(P)                                                                  # the same column that is used once training is seen
    full = F.look(P, m, m, None, torch.ones(3, 8, dtype=f64), torch.ones(3, dtype=f64), 8, 32, lay, False)
    assert torch.equal(full[..., 10], b[..., 10])


def test_the_final_loss_can_be_left_out_of_the_lesson_and_is_still_reported():
    """World.end: same reported value for every weight, and the gradients add up: whole = along only + end only."""
    c, pool = F.Controller(8, device="cpu", dtype=f64), PO.Pool("practice", "cpu", f64)
    th = c.fresh(("a", 0), ("a", 1))
    sub = [(c, c.fresh(("s", 0), ("s", 1), ("s", 2)))]
    val, g = {}, {}
    for name, end, along in (("whole", 1.0, 2.0), ("along", 0.0, 2.0), ("end", 1.0, 0.0), ("half", 0.5, 2.0)):
        w = RC.World(family="short", B=2, deep=1.0, sub_steps=16, judge_B=2, sub_B=2, along=along, end=end)
        q = RC.Pupils(c, th, [("end", 0), ("end", 1)], w, pool, 1, sub)
        x = th.clone().requires_grad_(True)
        with torch.enable_grad():
            l = q.value(x, 0, 0)
            g[name] = torch.autograd.grad(l.sum(), x)[0]
        val[name] = l.detach()
    assert all(torch.allclose(v, val["whole"], rtol=1e-12) for v in val.values())
    assert g["along"].abs().max() > 1e-8 and g["end"].abs().max() > 1e-8
    assert torch.allclose(g["whole"], g["along"] + g["end"], rtol=1e-8, atol=1e-12)
    assert torch.allclose(g["half"], g["along"] + 0.5 * g["end"], rtol=1e-8, atol=1e-12)


def test_what_an_editor_sees_first_survives_every_wrapper():
    """R000009/F26: the same editor bound directly, through the row mixer of the lineages and through the probe writes the same rules and leaves the same recipients; without its flag
    it does not, and a wrapper without a flag stops."""
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet"))
    import lineages as L
    c, pool = F.Controller(8, device="cpu", dtype=f64, early=True), PO.Pool("practice", "cpu", f64)
    th = c.fresh("a", "b") + 0.3 * torch.randn(2, c.layout.N, generator=torch.Generator().manual_seed(3), dtype=f64)
    sub, nan = c.fresh("r", "s"), torch.full((2, 12), float("nan"), dtype=f64)
    new = lambda: RC.Pupils(c, sub, [("x", 0), ("x", 1)], RC.World(family="short", B=2), pool, 16)
    run = lambda who: (lambda s: (torch.stack(s["rules"]), s["P"], s["h"]))(RC.course(who, new(), 16))
    direct, mixed, probed = run(c.bind(th)), run(L.Mixed(c, th, nan)), run(F.through(c.bind(th), lambda x: x))
    assert all(torch.equal(a, b) and torch.equal(a, d) for a, b, d in zip(direct, mixed, probed))
    lost = L.Mixed(c, th, nan)
    lost.early = False
    assert not torch.equal(direct[0][0], run(lost)[0][0])
    with pytest.raises(AttributeError):
        run(lambda f, h=None: c.bind(th)(f, h))


def test_updates_that_are_reported_are_updates_that_are_made(monkeypatch):
    """R000009/F28: a nominal length of 32 is 48 updates, also when an earlier checkpoint is kept; traced where the updates happen."""
    real, made = F.advance, []

    def advance(tr, c, *a, **k):
        made.append(k["steps"] if "steps" in k else a[4])
        return real(tr, c, *a, **k)
    monkeypatch.setattr(F, "advance", advance)
    pool = PO.Pool("practice", "cpu", f64)
    for J in (0, 2):
        made.clear()
        t = F.Targets(pool, [("u", 0)], ("u",), 2, "short", 0.25, dict(F.FAMILY["short"], layers=(1,), T=(32,)))
        with torch.no_grad():
            _, rec = F.research(F.Controller(8, device="cpu", dtype=f64).bind(F.Controller(8, device="cpu", dtype=f64).fresh("u")), t, J, False, record=True)
        assert t.T == 32 and sum(made) == F.updates(32) == 48 and len(rec["kept"]) > 1
    c = F.Controller(8, device="cpu", dtype=f64)
    q = RC.Pupils(c, c.fresh("a", "b"), [("a", 0), ("b", 0)], RC.World(family="short", B=3), pool, 1)
    made.clear()
    q.value(q.start, 0, 0)
    assert q.targets == 2 * 3 * sum(made)


def test_a_curved_lesson_is_the_true_slope_and_a_first_order_one_is_not():
    """World.curved: slope of what is reported after an edit along random directions of the editor's weights, against paired differences of the very same quantity. Away from kinks: no
    choice among checkpoints, and all twelve numbers inside their limits. At a limit (AdamW starts at several) a gradient jumps, and beyond one it is a helpful fiction (rule.hold), whose
    change is not a curvature (ledger G9)."""
    c, pool, gen = F.Controller(8, device="cpu", dtype=f64), PO.Pool("practice", "cpu", f64), torch.Generator().manual_seed(5)
    off = lambda x: x + 0.05 * torch.randn(*x.shape, generator=gen, dtype=f64)
    c.base = c.base.clamp(-0.5, 0.5)
    th, sub = off(c.fresh(("a", 0), ("a", 1))), [(c, off(c.fresh(("s", 0), ("s", 1))))]

    def ask(**k):
        return RC.Pupils(c, th, [("end", 0), ("end", 1)], RC.World(**{**dict(family="short", B=2, deep=1.0, sub_steps=24, judge_B=2, sub_B=2, keep=0.0), **k}), pool, 1, sub)

    def lesson(**k):
        q, x = ask(**k), th.clone().requires_grad_(True)
        with torch.enable_grad():
            g = torch.autograd.grad(q.value(x, 0, 0).sum(), x)[0]
        return g, q
    d, q = torch.randn(4, *th.shape, generator=gen, dtype=f64), ask()
    d = d / d.norm(dim=-1, keepdim=True)
    with torch.no_grad():
        true = torch.stack([(q.value(th + 1e-5 * x, 0, 0) - q.value(th - 1e-5 * x, 0, 0)) / 2e-5 for x in d])
    (exact, qe), (first, qf) = lesson(curved=1e-5), lesson()
    exact, first = ((d * g).sum(-1) for g in (exact, first))
    print("true", true.tolist(), "curved", exact.tolist(), "first order", first.tolist())
    assert (exact - true).abs().max() < 1e-2 * true.abs().max()
    assert (first - true).abs().max() > 5 * (exact - true).abs().max()
    assert qe.targets == qf.targets == qf.spent and qe.spent > 1.5 * qe.targets                 # the lesson costs more and says so


def test_broad_practice_draws_kinds_of_edits_and_nothing_else(monkeypatch):
    """World.broad with one kind is the usual lesson with that length and number; with several, steps differ in length and noise, all rows of a step share the kind, and the bill is right."""
    c, pool = F.Controller(8, device="cpu", dtype=f64), PO.Pool("practice", "cpu", f64)
    th, sub = c.fresh(("a", 0), ("a", 1)), [(c, c.fresh(*[("s", i) for i in range(3)]))]
    ask = lambda **k: RC.Pupils(c, th, [("broad", 0), ("broad", 1)], RC.World(**{**dict(family="short", B=2, deep=1.0, sub_steps=16, judge_B=4, sub_B=2, along=1.0, guard=(0.3, 0.1)), **k}), pool, 1, sub)
    for one, usual in ((dict(broad=((8, 2),)), dict(sub_steps=8)), (dict(broad=((16, 2),), sub_Q=2, slice=1), dict(sub_Q=2))):
        a, b = ask(**one), ask(**usual)
        (la, ga), (lb, gb) = a.slope(th, 0, 0), b.slope(th, 0, 0)
        assert torch.equal(la, lb) and torch.allclose(ga, gb, rtol=1e-9, atol=1e-14) and a.spent == b.spent and float(ga.abs().max()) > 0
    seen, real = [], RC.edit
    monkeypatch.setattr(RC, "edit", lambda who, p, M, *a, **k: (seen.append((M, p.w.B)), real(who, p, M, *a, **k))[1])
    kinds, q, made = ((8, 1), (8, 4), (16, 2)), None, F.MADE[0]
    q = ask(broad=kinds)
    for t in range(8):
        q.slope(th, 0, t)
    assert set(seen) == set(kinds) and len(seen) == 8 and q.spent == F.MADE[0] - made


def test_every_bill_is_the_number_of_updates_made():
    """R000010/F31: practice, lessons with curvature and judging against one counter that sits where updates happen."""
    c, pool = F.Controller(8, device="cpu", dtype=f64), PO.Pool("practice", "cpu", f64)
    w = RC.World(family="short", B=2, deep=1.0, sub_steps=16, judge_B=4, sub_B=2, curved=0.1, along=1.0)
    q, a = RC.Pupils(c, c.fresh("a", "b"), [("a", 0), ("b", 0)], w, pool, 1, [(c, c.fresh("r", "s"))]), F.MADE[0]
    q.grad(q.start, 0, False)
    assert q.spent == F.MADE[0] - a > q.targets > 0
    a, bill = F.MADE[0], [0]
    RC.evaluate(c.bind(q.start), pool, ["x", "y"], "short", 2, 3, bill=bill)
    assert bill[0] == F.MADE[0] - a > 0


@pytest.mark.parametrize("guard,end,along", [((), 1.0, 2.0), ((2e-3, 0.1), 1.0, 2.0), ((0.1, 0.1), 0.0, 40.0)])
def test_a_lesson_from_several_recipients_is_the_mean_of_the_single_lessons(monkeypatch, guard, end, along):
    """World.sub_Q: value and gradient of an editing step on three recipients against three steps on one each, with the same recipients, practice and problems;
    also with a guard whose limit is reached (its unit once depended on the number of recipients, ledger G15): on networks of the last evaluation (end = 1) and on the rules for each
    recipient, which is all that is left with end = 0."""
    import builtins

    class Only(int):
        """Counts as one recipient, and it is recipient number j."""
        j = 0
    monkeypatch.setattr(RC, "range", lambda *a: [a[0].j] if isinstance(a[0], Only) else builtins.range(*a), raising=False)
    c, pool = F.Controller(8, device="cpu", dtype=f64), PO.Pool("practice", "cpu", f64)
    th, sub = c.fresh(("a", 0), ("a", 1)), [(c, c.fresh(*[("s", i) for i in builtins.range(5)]))]

    def lesson(Q, limited=True):
        q = RC.Pupils(c, th, [("several", 0), ("several", 1)], RC.World(family="short", B=2, deep=1.0, sub_steps=16, judge_B=2, sub_B=2, along=along, end=end, sub_Q=Q, guard=guard if limited else ()), pool, 1, sub)
        x = th.clone().requires_grad_(True)
        with torch.enable_grad():
            l = q.value(x, 0, 0)
            return l.detach(), torch.autograd.grad(l.sum(), x)[0], q.spent
    one = []
    for j in builtins.range(3):
        n = Only(1)
        n.j = j
        one.append(lesson(n))
    l, g, spent = lesson(3)
    assert min(float((one[0][1] - one[k][1]).abs().max()) for k in (1, 2)) > 1e-8            # they do teach different things
    assert torch.allclose(l, sum(o[0] for o in one) / 3, rtol=1e-10) and torch.allclose(g, sum(o[1] for o in one) / 3, rtol=1e-8, atol=1e-12)
    assert spent == sum(o[2] for o in one)
    assert not guard or float((g - lesson(3, False)[1]).norm() / g.norm()) > 0.05              # the limit was reached
    if end == 0.0:                                                                           # and at the rules for each recipient, not only inside its lessons
        large, real = [], F.Guard.hook
        monkeypatch.setattr(F.Guard, "hook", lambda self, B, what="", limit=None: (lambda f: lambda x: (large.append(what == "rules" and x.shape[0] == 6 and float(x.flatten(1).norm(dim=1).max()) * 3 > limit), f(x))[1])(real(self, B, what, limit)))
        lesson(3)
        monkeypatch.setattr(F.Guard, "hook", real)
        assert any(large)
    for n in (1, 2):                                                                         # in slices: the same lesson and the same bill
        q = RC.Pupils(c, th, [("several", 0), ("several", 1)], RC.World(family="short", B=2, deep=1.0, sub_steps=16, judge_B=2, sub_B=2, along=along, end=end, sub_Q=3, slice=n, guard=guard), pool, 1, sub)
        a, b = q.slope(th, 0, 0)
        assert torch.allclose(a, l, rtol=1e-10) and torch.allclose(b, g, rtol=1e-8, atol=1e-12) and q.spent == spent


def test_varied_practice_draws_every_kind_and_changes_no_other_family():
    """One member per call, the same for all rows, by name; the families without members draw what they always drew."""
    pool = PO.Pool("practice", "cpu", torch.float64)
    seen, kinds = set(), F.FAMILY["varied"]["mix"]
    for i in range(60):
        t = F.Targets(pool, [("a", i), ("b", i)], ("shape", i), 2, "varied")
        hit = [j for j, m in enumerate(kinds) if t.mb == m["mb"] and t.layers in m["layers"] and t.T in m["T"] and t.hmax == max(m["hidden"])]
        assert hit and (t.hid >= min(kinds[hit[0]]["hidden"])).all()
        seen |= set(hit) if len(hit) == 1 else set()
    assert seen == set(range(len(kinds)))
    new = [m for m in kinds if max(m["hidden"]) > 64 or min(m["layers"]) > 3 and max(m["hidden"]) > 32 and m["scale"] > 2]
    assert not new                                                                           # the conditions of the registered looks stay unpractised
    t = F.Targets(pool, [("a", 0)], ("shape", 0), 4, "wide")
    r = S.rng("fleet shape", "wide", "shape", 0)
    assert (t.layers, t.T) == (int(r.choice((1, 2, 3))), int(r.choice((32, 64))))
