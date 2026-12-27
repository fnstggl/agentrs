"""R000004: judging rows cannot influence anything but the score (F11), curves are one run (F12), the rule alone receives a gradient in every core (F5)."""
import copy

import numpy as np
import pytest
import torch

from swm2.investigation import child as CH
from swm2.investigation import episodes as E
from swm2.investigation import exam as X
from swm2.investigation import investigator as I
from swm2.investigation import meta as M
from swm2.investigation import rule as R


@pytest.fixture(scope="module")
def bank():
    return E.Bank("train", ["Ecdat/HI", "Ecdat/Wages", "ggplot2/diamonds", "psych/bfi", "Ecdat/Star"])


def spoiled(bank, it):
    """The raw table with every value of every column changed in all blocks that problem ``it`` uses for judging."""
    b = copy.copy(bank)
    b.tabs = [dict(t, cols=[(k, v.copy()) for k, v in t["cols"]]) for t in bank.tabs]
    t = next(t for t in b.tabs if t["name"] == it["table"])
    rows = np.flatnonzero(np.isin(t["block"], it["judge_blocks"]))
    r = np.random.default_rng(0)
    for j, (kind, v) in enumerate(t["cols"]):
        there = rows[np.isfinite(v[rows])] if kind == "num" else rows[v[rows] >= 0]
        if j != it["target"]:
            v[there] = r.permutation(v[there]) * (17.0 if kind == "num" else 1) + (1000 if kind == "num" else 50)
        elif kind == "num":
            v[there] = v[there].max() * 3 + 1                                                # every judging label is now the highest class
        else:
            v[there] = 999.0                                                                 # a name never met
    return b


def test_changing_raw_judging_rows_changes_only_the_score(bank):
    torch.manual_seed(0)
    m = I.Investigator(d=64, blocks=2, depth=2, slots=8, K=2, hidden=8, dec=32)
    seen = 0
    for i in range(12):
        key = ("leak", i)
        a = E.items(key, 1, 32, 64, 1.0, bank)[0]
        b = E.items(key, 1, 32, 64, 1.0, spoiled(bank, a))[0]
        assert np.array_equal(a["ids"][:32], b["ids"][:32]) and a["target"] == b["target"] and a["k"] == b["k"] and a["tag"] == b["tag"]
        pa, pb = E.pack([a], 32), E.pack([b], 32)
        assert all(np.array_equal(pa[k], pb[k]) for k in ("X", "y", "d", "k"))
        wa, wb = (m(I.tensors(p)) for p in (pa, pb))
        assert all(torch.equal(p, q) for p, q in zip(wa[0] + [wa[1], wa[2]], wb[0] + [wb[1], wb[2]]))
        seen += not np.array_equal(pa["yq"], pb["yq"]) and not np.array_equal(pa["Xq"], pb["Xq"])
    assert seen >= 10                                                                        # the change was real


def test_old_way_would_have_been_caught(bank):
    """Mutant: classes cut at quantiles of learning and judging rows together. The same falsifier must notice."""
    real = E._question

    def draw_mutant(bk, key):
        it = E.items(key, 1, 32, 64, 1.0, bk)[0]
        t = next(t for t in bk.tabs if t["name"] == it["table"])
        kind, v = t["cols"][it["target"]]
        f = real(kind, v[it["ids"]], 3)
        return None if f is None else f(v[it["ids"][:32]])
    diff = 0
    for i in range(12):
        a = E.items(("leak", i), 1, 32, 64, 1.0, bank)[0]
        x, y = draw_mutant(bank, ("leak", i)), draw_mutant(spoiled(bank, a), ("leak", i))
        diff += (x is None) != (y is None) or (x is not None and not np.array_equal(x, y))
    assert diff > 0


def test_problems_have_streams_of_their_own(bank):
    a = E.items(("own", 1), 6, 16, 32, 0.5, bank)
    b = E.items(("own", 1), 3, 16, 32, 0.5, bank)
    assert all(np.array_equal(x["ids"], y["ids"]) and np.array_equal(np.nan_to_num(x["X"]), np.nan_to_num(y["X"])) for x, y in zip(a, b))


def test_learning_and_judging_rows_come_from_different_blocks(bank):
    for i in range(20):
        a = E.items(("blocks", i), 1, 32, 64, 1.0, bank)[0]
        g = a["ids"] // 20
        assert not set(g[:32]) & set(g[32:])


def test_exam_is_nested_and_final_problems_stay_closed(bank, tmp_path, monkeypatch):
    ex = X.Exam("known", 6, bank=bank)
    a, b = ex.public(8), ex.public(64)
    assert torch.equal(a["y"], b["y"][:, :8]) and torch.equal(a["k"], b["k"]) and "yq" not in a and "Xq" not in a
    with pytest.raises(RuntimeError):
        X.Exam("final", 2, freeze_path=str(tmp_path / "none.json"))
    p = tmp_path / "f.json"
    monkeypatch.setitem(X.KINDS, "final", ("train", "all", 1.0, E.TRAIN_FAM))                 # never open the real one in a test
    monkeypatch.setattr(X, "digest", lambda split="final": {"code": {"episodes.py": "a"}, "raw": {"t": "1"}})
    X.freeze(str(p))
    X.Exam("final", 2, freeze_path=str(p), bank=bank)
    for changed in ({"code": {"episodes.py": "b"}, "raw": {"t": "1"}}, {"code": {"episodes.py": "a"}, "raw": {"t": "2"}}):
        monkeypatch.setattr(X, "digest", lambda split="final", c=changed: c)
        with pytest.raises(RuntimeError):
            X.Exam("final", 2, freeze_path=str(p), bank=bank)
    with pytest.raises(RuntimeError):
        X.freeze(str(p))


def test_one_run_is_not_two_budgets(bank):
    """4 + 4 updates with kept state = 8 updates, and their first four are the same; without the state or with another horizon they are not."""
    pub = X.Exam("known", 4, bank=bank).public(32)
    P = [p.double() for p in CH.random_init(E.D, 8, E.C, 4, torch.Generator().manual_seed(0))]
    z = R.inverse(lr=1e-2, warmup=0.1, cool=1.0)[None].expand(4, -1).double()
    a = (pub["X"].double(), pub["y"])
    kw = dict(mask=I.classes(pub), exact=False)
    full = CH.unroll(P, z, *a, 8, snaps=(0, 4, 8), **kw)
    half, _, st = CH.unroll(P, z, *a, 4, T=8, trace=True, **kw)
    same = lambda x, y: all(torch.equal(p, q) for p, q in zip(x, y))
    assert same(half, full[4]) and same(full[0], P)
    assert same(CH.unroll(half, z, *a, 4, T=8, state=st, start=4, **kw), full[8])
    assert not same(CH.unroll(half, z, *a, 4, T=8, start=4, **kw), full[8])
    assert not same(CH.unroll(P, z, *a, 4, **kw), full[4])                                     # horizon 4: a separate budget


@pytest.mark.parametrize("core", ["gated", "hrm", "flat"])
def test_the_rule_alone_gets_a_gradient_in_every_core(core):
    """Start weights and beliefs held fixed, three updates: the loss still depends on the parent through the rule, by the amount autodiff says, and a step on it lowers the loss."""
    torch.manual_seed(0)
    I.FAST[0] = False
    try:
        m = I.Investigator(core=core, d=64, blocks=2, depth=2, slots=8, K=2, hidden=8, dec=32).double()
        with torch.no_grad():
            m.rule[-1].bias.mul_(0.5)
            m.rule[-1].weight.normal_(0, 0.05)                                                # away from the all-zero start, where only the last layer could move
        ep = {k: (v.double() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in I.tensors(E.batch(("rule", 1), 4, 16, 32, 0.0)).items()}
        P0, w0, _ = m(ep)
        P0, w0 = [p.detach() for p in P0], w0.detach()

        def loss():
            z = m(ep)[2]
            return I.mixture(I.logp(I.study(P0, z, ep, 3, 2), ep["Xq"], ep, 2), w0, ep["yq"]).mean()
        par = [p for p in m.parameters()]
        g = torch.autograd.grad(loss(), par, allow_unused=True)
        assert all(a is None or a.abs().sum() == 0 for a, (n, _) in zip(g, m.named_parameters()) if n.startswith(("gen", "belief")))
        for part in ("core", "x_in", "rule"):
            assert sum(float(a.abs().sum()) for a, (n, _) in zip(g, m.named_parameters()) if n.startswith(part) and a is not None) > 0, part
        norm = sum(float((a ** 2).sum()) for a in g if a is not None) ** 0.5
        keep = [p.detach().clone() for p in par]

        def at(e):
            with torch.no_grad():
                for p, k, a in zip(par, keep, g):
                    p.copy_(k if a is None else k + e * a / norm)
            return float(loss().detach())
        num = (at(1e-5) - at(-1e-5)) / 2e-5
        assert abs(num - norm) < 1e-3 * norm
        assert at(-1e-3) < at(0)
        # mutant: a detached rule leaves nothing
        z = m(ep)[2].detach()
        assert not I.mixture(I.logp(I.study(P0, z, ep, 3, 2, exact=False), ep["Xq"], ep, 2), w0, ep["yq"]).requires_grad
    finally:
        I.FAST[0] = True


def test_no_judging_row_repeats_a_learning_row(bank):
    for i in range(20):
        a = E.items(("dup", i), 1, 64, 64, 1.0, bank)[0]
        row = lambda s: {x.tobytes() for x in np.nan_to_num(np.column_stack([a["X"][s], a["y"][s]]), nan=-1e30)}
        raw = lambda s: {x.tobytes() for x in np.nan_to_num(np.column_stack([a["X"][s], next(t for t in bank.tabs if t["name"] == a["table"])["cols"][a["target"]][1][a["ids"][s]]]), nan=-1e30)}
        assert not raw(slice(0, 64)) & raw(slice(64, None))


def test_names_in_judging_rows_cannot_change_the_order_of_other_names(monkeypatch):
    """R000005: categories were numbered by first appearance over all rows. The raw frame is changed BEFORE it is encoded."""
    import pandas as pd
    real, n = E.S._table, 0
    for name in ("ggplot2/diamonds", "Ecdat/HI"):
        a = E.Bank("train", [name])
        for i in range(15):
            x = E.items(("order", i), 1, 32, 32, 1.0, a)[0]

            def other(nm, x=x):
                d = real(nm).copy()
                m = len(d)
                s = int(E.S.rng("bank", nm).integers(0, m - 6000)) if m > 6000 else 0
                k = min(m, 6000)
                rows = s + np.flatnonzero(np.isin(np.arange(k) // E.S.BLOCK, x["judge_blocks"]))
                for c in d.columns:
                    if not pd.api.types.is_numeric_dtype(d[c]):
                        v = d[c].astype(object).to_numpy(copy=True)
                        u = list(dict.fromkeys(q for q in v if isinstance(q, str)))
                        swap = dict(zip(u, u[::-1]))
                        v[rows] = [swap.get(q, q) for q in v[rows]]
                        d[c] = v
                return d
            monkeypatch.setattr(E.S, "_table", other)
            y = E.items(("order", i), 1, 32, 32, 1.0, E.Bank("train", [name]))[0]
            monkeypatch.setattr(E.S, "_table", real)
            assert np.array_equal(x["ids"][:32], y["ids"][:32]) and x["target"] == y["target"] and x["k"] == y["k"]
            assert np.array_equal(x["X"][:32], y["X"][:32], equal_nan=True) and np.array_equal(x["y"][:32], y["y"][:32])
            n += not np.array_equal(x["X"][32:], y["X"][32:], equal_nan=True) or not np.array_equal(x["y"][32:], y["y"][32:])
    assert n >= 10


def test_repeated_judging_rows_are_counted_for_the_evaluator_and_nobody_else():
    """R000006/F19: all judging rows copied, and one new row that fills every position."""
    r = np.random.default_rng(0)
    A, y = r.normal(size=(20, 3)), r.integers(0, 2, 20)
    make = lambda ix: {"X": A[ix], "y": y[ix], "table": "t", "target": 0, "tag": "t", "k": 2}
    a = E.overlap([make(np.r_[0:16, r.integers(0, 16, 64)]), make(np.r_[0:16, np.full(64, 17)]), make(np.r_[0:16, 16:20])], 16)
    assert [(o["novel"], o["distinct"]) for o in a] == [(0, 0), (64, 1), (4, 4)]
    from swm2.investigation import nested as N
    t = N.Targets(("overlap", 0), 4, "unseen")
    assert len(t.overlap) == 4 and not {"overlap", "novel", "distinct"} & set(t.ep)
    x = X.Exam("tables", 6, salt=1)
    assert len(x.overlap) == 6 and not {"overlap", "novel"} & set(x.public(16))


def test_a_changed_policy_or_runner_closes_the_final_examination(tmp_path, monkeypatch):
    import shutil
    d = [tmp_path / "package", tmp_path / "runners"]
    for a, b in zip(X.CODE, d):
        shutil.copytree(a, b, ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setattr(X, "CODE", tuple(map(str, d)))
    monkeypatch.setitem(X.KINDS, "final", ("train", "all", 1.0, E.TRAIN_FAM))                 # never open the real one in a test
    monkeypatch.setattr(E, "manifest", lambda split: {"t": "1"})
    p = tmp_path / "freeze.json"
    X.freeze(str(p))
    keep = X.digest()
    for f in (d[0] / "decide.py", d[1] / "run.py"):                                          # neither makes nor judges a problem
        old = f.read_text()
        f.write_text(old + "\n")
        assert X.digest() != keep
        with pytest.raises(RuntimeError, match="stay closed"):
            X.Exam("final", 2, freeze_path=str(p))
        f.write_text(old)
    assert X.digest() == keep
