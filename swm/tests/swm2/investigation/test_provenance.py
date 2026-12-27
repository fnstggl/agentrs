"""The recorded proposal collapse of the first track as a regression fixture, and what may count as an autonomous change."""
import json
import os
import random

import numpy as np
import pytest
import torch

from swm2.investigation import invent as V
from swm2.investigation import provenance as P

FIX = os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "swm3", "discovery", "tables", "lineage.json")


def rounds():
    for l in json.load(open(FIX)):
        if l["strategy"] == "apprentice":
            for r in l["rounds"]:
                c = r["learner"]["children"]
                yield l["seed"], r["round"], c[0]["program"], [x["program"] for x in c[1:]], [x["gain"] for x in c[1:]]


def test_historical_collapse_is_seen():
    kinds = [k for _, _, p, q, _ in rounds() for k in P.screen(p, q)]
    t = P.tally(kinds)
    assert (t["proposals"], t["parent_copies"], t["duplicates"], t["unique_nonparent"]) == (18, 5, 5, 8)


def test_round_of_copies_earns_nothing_although_its_noise_was_positive():
    p, q, g = next((p, q, g) for s, r, p, q, g in rounds() if (s, r) == (1, 1))
    k = P.screen(p, q)
    assert max(g) > 0.01 and P.tally(k)["unique_nonparent"] == 0 and P.credit(k, g) == [None] * 3


def test_order_and_names_do_not_matter_and_a_real_change_survives():
    for s, r, p, q, _ in rounds():
        n = P.tally(P.screen(p, q))["unique_nonparent"]
        for seed in range(5):
            x = [dict(random.Random(seed).sample(list(a.items()), len(a)), name=f"new{i}") for i, a in enumerate(q)]
            random.Random(seed).shuffle(x)
            assert P.tally(P.screen(p, x))["unique_nonparent"] == n
        assert P.screen(p, [dict(p, lr=p["lr"] * 2)])[0][0] == "distinct"


def test_same_behaviour_in_another_form_is_a_copy():
    x = np.random.default_rng(0).normal(size=20)
    behave = lambda f: tuple(np.round(eval(f, {"x": x, "np": np}), 6))                       # fixed strings of this test only
    assert [k for k, _ in P.screen("x*2", ["x+x", "x*3", "3*x", "x**2", None], behave=behave)] == ["parent", "distinct", "duplicate", "distinct", "abstain"]


def test_inventor_never_pays_for_copies():
    pb = V.Problems(("t",), 3, slots=3)
    q = [[("mul", 0, 1), ("mul", 1, 0), ("max", 2, 2), ("abs", 3, 3), None]] * 3
    g = pb.evaluate(q, 8)
    for x in g:
        assert np.isfinite(x[0]) and np.isnan(x[1]) and not (np.isfinite(x[2]) and x[2] != 0) and np.isfinite(x[3]) and x[4] == 0
    assert pb.count["evaluated"] == 6 and pb.count["duplicate"] == 3


def test_labels_of_all_nodes_equal_single_evaluations():
    pb = V.Problems(("all",), 5, slots=3)
    for _ in range(2):
        g = pb.everything()
        prop = [[V.unindex(int(k), pb.M) for k in np.flatnonzero(np.isfinite(x))] for x in g]
        one = pb.evaluate(prop, 10 ** 6)
        for x, y in zip(g, one):
            x = x[np.isfinite(x)]
            k = np.isfinite(y)                                                                # nan: the same computation as an earlier one of the list
            assert k.mean() > 0.9 and np.allclose(x[k], y[k], atol=1e-6)
        pb.accept(prop, one)
    assert (pb.m > V.D).all()


def test_inventor_reads_learning_rows_only():
    a, b = V.Problems(("u",), 4), V.Problems(("u",), 4)
    b.y[:, V.NTR:] += 5
    b.Z[:, :, V.NTR:] *= -1
    b.fit()
    net = V.Inventor()
    for x, y in zip(net(*a.view()), net(*b.view())):
        assert torch.equal(x, y)


def test_lineage_refuses_what_is_not_autonomous_or_not_shown(tmp_path):
    L = P.Lineage(str(tmp_path / "l.jsonl"), "h1")
    ok = dict(start="a", information="i", generator="g", change="c", artifact="b", validation={"independent": True}, cost=1, functional_change="f", transfer={}, human=False)
    L.add("H", **ok)
    for cls, f in (("H", dict(ok, artifact="a")), ("F", dict(ok, human=True)), ("G", dict(ok, validation={})), ("I", ok), ("Z", ok)):
        with pytest.raises(ValueError):
            L.add(cls, **f)
    with pytest.raises(ValueError):
        P.Lineage(L.path, "h2").add("H", **ok)
    assert len(L.rows()) == 1


def test_state_nodes_follow_their_definition_and_start_anew_in_every_sequence():
    r = np.random.default_rng(0)
    seg = [(3, 5), (2, 9)]
    a, b = r.normal(size=(2, 33)), r.normal(size=(2, 33))
    for op in V.FOLDS:
        got, i = V.fold(op, a, b, seg), 0
        for c, L in seg:
            for _ in range(c):
                for k in range(2):
                    h, want = 1.0 if op == "flip" else 0.0, []
                    for t in range(L):
                        x, y = a[k, i + t], b[k, i + t]
                        if op == "hold":
                            h = x if y > 0 else h
                        elif op == "flip":
                            h = -h if x > 0 else h
                        elif op == "peak":
                            h = x if y > 0 or t == 0 else max(h, x)
                        elif op == "leak":
                            h = 0.7 * h + x
                        want.append(h if op != "prev" else (a[k, i + t - 1] if t else 0.0))
                    assert np.allclose(got[k, i:i + L], want), op
                i += L


def test_long_sequences_and_judging_rows_change_nothing_the_inventor_sees():
    a, b = V.Long(("w",), 3), V.Long(("w",), 3)
    assert a.far is not None and all(any(f in t for t in x for f in V.FOLDS) for x in a.truth)
    n = V.Sequences.ntr
    b.Z[:, :, n:] = 0
    b.y[:, n:] = 7
    b.fit()
    net = V.Inventor(ops=V.Long.ops)
    for x, y in zip(net(*a.view()), net(*b.view())):
        assert torch.equal(x, y)
    prop = [[("flip", 0, 0), ("hold", 1, 2), ("mul", 0, 3)]] * 3
    single = [V.std(V.compute(op, a.Z[0, i], a.Z[0, j], a.seg), n) for op, i, j in prop[0]]
    g = a.evaluate(prop, 8)
    for k, c in enumerate(single):                                                            # batched state loops give the same nodes as single ones
        p = a._solve(np.concatenate([a.Z[:1], c[None, None]], 1), a.y[:1])[0]
        assert np.isclose(g[0][k], np.log(a.va[0] / ((a.y[0] - p) ** 2)[n:n + V.Sequences.nva].mean()))
