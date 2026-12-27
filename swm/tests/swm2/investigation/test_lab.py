"""R000001/F1 and F4: branches continue from the row that was chosen, nothing is shared between branches, splitting a run changes nothing, private answers are invisible."""
import dataclasses

import numpy as np
import pytest
import torch

from swm2.investigation import lab as L
from swm2.investigation import rule as R
from swm2.investigation import scorer as SC
from swm2.investigation import sources as S

torch.set_num_threads(1)
SPECS = [L.Spec("img:digits", 0, "mlp2", 16, "tanh", T=64, seed=5), L.Spec("img:digits", 0, "cnn", 16, "relu", T=64, seed=5), L.Spec("tab:Ecdat/Wages", 1, "resmlp", 16, "gelu", T=64, seed=7),
         L.Spec("seq:licenses", 0, "rnn", 16, "tanh", T=64, seed=9), L.Spec("seq:licenses", 0, "attn", 16, "relu", T=64, seed=9)]


def rules(n, seed=0):
    return torch.tensor(np.random.default_rng(seed).uniform(-0.7, 0.7, (n, R.D)), dtype=torch.float32)


def same(a, b, tol=0.0):
    return all(torch.allclose(x, y, atol=tol, rtol=0) for f in ("P", "m", "v") for x, y in zip(getattr(a, f), getattr(b, f))) and torch.equal(a.step, b.step)


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.arch)
def test_continue_from_the_chosen_row(spec):
    """Two runs diverge from one root. Row one is forked and continued; the reference trains row one alone without a stop."""
    t, z = L.Task(spec), rules(2)
    root, _ = L.advance(t, L.fresh(t, 3), rules(1, 9), 8)
    pair, _ = L.advance(t, L.fork(root, 0, 2), z, 10)
    assert not same(L.fork(pair, 0), L.fork(pair, 1), 1e-4)
    a, la = L.advance(t, L.fork(pair, 1), z[1:], 12)
    one, _ = L.advance(t, L.fork(root, 0), z[1:], 10)
    b, lb = L.advance(t, one, z[1:], 12)
    assert same(a, b, 2e-5) and torch.allclose(la, lb, atol=2e-5)
    assert [q[0] for q in a.line[0]] == [R.digest(rules(1, 9)[0]), R.digest(z[1]), R.digest(z[1])]
    wrong, lw = L.advance(t, L.fork(pair, 0), z[1:], 12)                                       # the old defect: always continue row zero
    assert not same(wrong, b, 2e-5) and not torch.allclose(lw, lb, atol=1e-4)


def test_splitting_a_run_changes_nothing_and_resetting_does():
    t, z = L.Task(SPECS[0]), rules(3)
    whole, l = L.advance(t, L.fresh(t, 1).__class__(**vars(L.fork(L.fresh(t, 1), 0, 3))), z, 30)
    x, l1 = L.advance(t, L.fork(L.fresh(t, 1), 0, 3), z, 13)
    keep = [p.clone() for p in x.P]
    y, l2 = L.advance(t, x, z, 17)
    assert same(whole, y) and torch.equal(l, torch.cat([l1, l2], 1))
    assert all(torch.equal(p, q) for p, q in zip(keep, x.P))                                   # the earlier state is still there
    for broken in (dict(m=[p * 0 for p in x.m]), dict(v=[p * 0 for p in x.v]), dict(step=x.step * 0), dict(order=x.order + 1)):
        q, _ = L.advance(t, dataclasses.replace(x, **broken), z, 17)
        assert not all(torch.allclose(a, b, atol=1e-5) for a, b in zip(q.P, whole.P)), list(broken)


def test_branches_share_no_memory():
    t = L.Task(SPECS[0])
    s, _ = L.advance(t, L.fresh(t, 1), rules(1), 4)
    k = L.fork(s, 0, 2)
    before = [p.clone() for p in s.P]
    k.P[0][0] += 1
    k.m[0][0] += 1
    assert all(torch.equal(a, b) for a, b in zip(before, s.P)) and not torch.equal(k.P[0][0], k.P[0][1]) and torch.equal(k.P[0][1], s.P[0][0])


def test_outside_randomness_does_not_depend_on_order_or_company():
    t, z = L.Task(SPECS[2]), rules(4)
    a, _ = L.advance(t, L.fresh(t, [0] * 4), z, 12)
    t2 = L.Task(SPECS[2])
    L.advance(t2, L.fresh(t2, [7] * 3), rules(3, 5), 12)                                       # other experiments first
    ix = [2, 0, 3, 1]
    b, _ = L.advance(t2, L.fresh(t2, [0] * 4), z[ix], 12)
    assert all(torch.allclose(p[ix], q, atol=1e-6) for p, q in zip(a.P, b.P))
    # an extra placebo row does not move the others
    c, _ = L.advance(t2, L.fresh(t2, [0] * 5), torch.cat([z, z[:1]]), 12)
    assert all(torch.allclose(p, q[:4], atol=1e-6) and torch.allclose(q[4], q[0], atol=1e-6) for p, q in zip(a.P, c.P))


def test_private_answers_cannot_be_seen_before_scoring():
    spec, z = SPECS[2], rules(3)
    out = []
    for flip in (False, True):
        sc = SC.Scorer(spec, flip=flip)
        t = L.Task(spec)
        s, l = L.advance(t, L.fresh(t, [0] * 3), z, 32)
        o = L.observe(t, s, l)
        out.append((s, o, sc.score(z, 1)))
    assert same(out[0][0], out[1][0]) and all(torch.equal(out[0][1][k], out[1][1][k]) for k in out[0][1])
    assert not np.allclose(out[0][2], out[1][2])                                               # and the scorer does use them
    src = open(L.__file__).read() + open(L.__file__.replace("lab.py", "investigator.py")).read()
    assert "Scorer" not in src and "[1]  # private" not in src


def test_changed_scorer_is_refused(monkeypatch):
    d = SC.digest()
    SC.Scorer(SPECS[2], frozen=d)
    d["lab.py"] = "0" * 64
    with pytest.raises(RuntimeError):
        SC.Scorer(SPECS[2], frozen=d)


@pytest.mark.parametrize("src", ["tab:Ecdat/Wages", "tab:Ecdat/Males", "seq:python", "seq:words", "img:digits", "img:flower"])
def test_no_training_row_in_the_other_parts(src):
    r = S.check(src)
    assert r["feedback"] == 0 and r["private"] == 0


def test_overlapping_windows_are_caught():
    """The check used above rejects a split made after cutting windows, the old defect."""
    ids = np.random.default_rng(0).integers(0, 3, 400)
    X = np.stack([ids[i:i + 12] for i in range(380)])
    p = np.random.default_rng(1).permutation(380)
    tr = {x.tobytes() for q in X[p[:300]] for x in (q[1:], q[:-1])}
    assert np.mean([x[1:].tobytes() in tr or x[:-1].tobytes() in tr for x in X[p[300:]]]) > 0.5


def test_scales_come_from_the_training_rows_only():
    a, pa = S.build.__wrapped__("tab:Ecdat/Wages", 1, "std", 3)
    old = S._table
    try:
        def moved(name):                                                                     # change only rows of the private part
            d = old(name).reset_index(drop=True)
            r = S.rng("split", name, 3)
            part = S._blocks(len(d), r, (0.6, 0.15, 0.25))
            num = d.select_dtypes("number").columns
            d[num] = d[num].astype(float)
            d.loc[part == 2, num] = d.loc[part == 2, num] * 3 + 5
            return d
        S._table = moved
        b, pb = S.build.__wrapped__("tab:Ecdat/Wages", 1, "std", 3)
    finally:
        S._table = old
    assert np.array_equal(a["X"], b["X"]) and np.array_equal(a["y"], b["y"]) and np.array_equal(a["Xf"], b["Xf"]) and not np.array_equal(pa["X"], pb["X"])
