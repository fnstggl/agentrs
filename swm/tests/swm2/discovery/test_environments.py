"""Engines: replay, convergence, balances, invariances, exact reference values, access boundary."""
import inspect
import json
import re

import numpy as np
import pytest

from swm2.discovery import controls as C
from swm2.discovery import engine_bodies as EA
from swm2.discovery import engine_fields as EB
from swm2.discovery import worlds as W
from swm2.discovery.core import rng_of

PHYS = W.TRAIN_FAMILIES + W.COMBO_FAMILIES + W.HELDOUT_FAMILIES + ("wake", "kinetics")


def test_scalar_pair_from_the_assignment():
    u = [1, 1, 1, 0, -1]
    a, b = C.visible_or_hidden(u, False), C.visible_or_hidden(u, True)
    assert a == [1, 1, 1, 0, -1] and b == [1, 1, 1, 0.5, -0.25]
    assert a[:3] == b[:3] and a[3:] != b[3:]


def test_two_node_transport_reference():
    K = [[0, 0.5], [0.5, 0]]
    q, b = EB.euler_reference([1, 0], [0, 0], K, 0, 0, [0, 0], 0.5)
    assert np.allclose(q, [0.75, 0.25]) and np.allclose(b, 0)
    q, b = EB.euler_reference([1, 0], [0, 0], K, 0.1, 0.0, [0, 0], 1.0 * 0.5)
    assert np.allclose(sum(q) + sum(b), 1)
    q, b = EB.euler_reference([1, 0], [0, 0], K, 0.2, 0.0, [0, 0], 0.5)        # capture dt*c = 0.1
    assert np.allclose(q, [0.65, 0.25]) and np.allclose(b, [0.1, 0])
    q, b = EB.euler_reference([1, 0], [0, 0], K, 0.1, 0.0, [0, 0], 0.5)
    assert np.allclose(q, [0.70, 0.25]) and np.allclose(b, [0.05, 0])


def test_store_engine_agrees_with_independent_reference_and_conserves():
    N = 4
    r = np.random.default_rng(3)
    p = EB.draw_law("store", N, r)
    p.update(leak=np.zeros(N), cap_i=np.ones(N))
    T = 8
    act = {"y0": r.uniform(0, 1, (1, N)), "u": np.zeros((1, T, N)), "clamp": np.zeros((1, T, N)), "clamp_on": np.zeros((1, T, N)), "adj": np.tile(p["A"], (1, T, 1, 1))}
    y = EB.Fields("store", p).run(act, 0, 40)[0, -1]
    q, b = list(act["y0"][0]), [0.0] * N
    n = 4000
    for _ in range(n):
        q, b = EB.euler_reference(q, b, p["K"].tolist(), p["capt"], p["rel"], [0] * N, T * EB.DT / n)
    assert np.abs(y - q).max() < 2e-3
    assert abs(sum(q) + sum(b) - act["y0"].sum()) < 1e-9


@pytest.mark.parametrize("fam", PHYS)
def test_seeded_replay_and_timestep(fam):
    a, b = W.World("t", fam, 1), W.World("t", fam, 1)
    r = np.random.default_rng(0)
    acts = [W.sample_action(a.spec(), r, a.T_long, "probe") for _ in range(3)]
    ya, yb = a.simulate(acts, a.T_long, 0)[1], b.simulate(acts, a.T_long, 0)[1]
    assert np.array_equal(ya, yb)
    ok = [W.check_world(W.World("t", fam, i)) for i in range(3)]               # single worlds may fail (close passes); they are rejected and logged
    assert sum(c["ok"] for c in ok) >= 2, ok


def test_balances_where_the_law_has_them():
    r = np.random.default_rng(1)
    N, T = 4, 10
    p = EA.draw_law("power", N, r)
    p["gam"] = 0.0
    act = {"x0": np.array([[[-1, 0], [1, 0.2], [0, 1.4], [0.3, -1.2]]]), "v0": r.normal(0, 0.3, (1, N, 2)), "u": np.zeros((1, T, N, 2)), "pres": np.ones((1, T, N))}
    x, v = EA.Bodies("power", p).run(act, 0, 40)
    assert np.abs(v.sum(2) - v.sum(2)[:, :1]).max() < 1e-8                      # pair forces act and react: momentum is constant
    A = np.zeros((N, N))
    A[0, 1] = A[1, 0] = A[1, 2] = A[2, 1] = A[2, 3] = A[3, 2] = 1
    for fam in ("nlperm", "valve", "inertia", "cut"):
        q = EB.draw_law(fam, N, r)
        q.update(leak=np.zeros(N), cap_i=np.ones(N))
        z = {"y0": r.uniform(0, 1.5, (1, N)), "u": np.zeros((1, T, N)), "clamp": np.zeros((1, T, N)), "clamp_on": np.zeros((1, T, N)), "adj": np.tile(q["A"], (1, T, 1, 1))}
        y = EB.Fields(fam, q).run(z, 0, 10)
        assert np.abs(y.sum(-1) - y[0, 0].sum()).max() < 1e-9, fam


def test_symmetries_the_laws_have_and_do_not_have():
    r = np.random.default_rng(2)
    act = {"x0": np.array([[[-1, 0.1], [1, 0], [0.2, 1.3]]]), "v0": r.normal(0, 0.4, (1, 3, 2)), "u": r.normal(0, 0.5, (1, 6, 3, 2)), "pres": np.ones((1, 6, 3))}
    th = 0.7
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    rot = {k: (v @ R.T if k != "pres" else v) for k, v in act.items()}
    for fam, inv in (("power", True), ("gyro", True), ("trail", True), ("terrain", False)):
        p = EA.draw_law(fam, 3, np.random.default_rng(5))
        a, b = EA.Bodies(fam, dict(p)).run(act)[0] @ R.T, EA.Bodies(fam, dict(p)).run(rot)[0]
        assert (np.abs(a - b).max() < 1e-9) == inv, fam
    p = EA.draw_law("power", 3, np.random.default_rng(5))
    q = [2, 0, 1]
    P = {k: v[:, q] if v.ndim == 3 and k != "pres" else v[:, :, q] for k, v in act.items()}
    a = EA.Bodies("power", dict(p)).run(act)[0][:, :, q]
    assert np.abs(a - EA.Bodies("power", dict(p, c=p["c"][q])).run(P)[0]).max() < 1e-12


def test_public_description_does_not_reveal_the_law():
    """Same fields, same types, ranges shared by all families of an engine; prices depend on the action alone."""
    S = {f: W.World("t", f, 3).spec() for f in PHYS}
    for face in "AB":
        ks = [tuple(sorted(s)) for s in S.values() if s["engine_face"] == face]
        assert len(set(ks)) == 1
    txt = json.dumps([{k: v for k, v in s.items() if k != "adj"} for s in S.values()])
    for w in ("family", "seed", "law", "regime", "split", "key"):
        assert f'"{w}"' not in txt
    a = W.sample_action(S["power"], np.random.default_rng(0), 24)
    assert W.action_price(S["power"], a, 24) == W.action_price(S["trail"], a, 24)


def test_lab_hides_the_world_and_charges():
    w = W.World("t", "trail", 0)
    lab = W.Lab(w)
    for n, v in vars(lab).items():
        assert not isinstance(v, (W.World, W.Judge)), n
    a = lab.sample(np.random.default_rng(0), 1)[0]
    tr = lab.run(a)
    assert abs(lab.spent() - W.action_price(w.spec(), a, w.T)) < 1e-9
    assert set(tr) == {"x0", "y0", "u", "clamp_on", "clamp", "adj", "pres", "y", "x", "price", "spent", "sigma"}
    with pytest.raises(W.Illegal):
        lab.run(dict(a, segs=[[0, 0, 5, 99.0, 0.0]]))
    small = W.Lab(w, budget=0.4)
    with pytest.raises(W.Illegal):
        small.run(a)


def test_learner_code_never_touches_private_modules():
    from swm2.discovery import dsl, learner, model, updaters
    for m in (dsl, learner, model, updaters):
        src = inspect.getsource(m)
        assert not re.search(r"engine_(bodies|fields|train|coupled|reactions|crucible)|Judge\(|World\(|\.truth|draw_law", src), m.__name__


def test_final_splits_are_separate_names():
    a = rng_of("world", "dev", "train", "power", 0, 0).integers(1 << 60)
    b = rng_of("world", "final", "train", "power", 0, 0).integers(1 << 60)
    assert a != b
    assert not set(W.TRAIN_FAMILIES) & set(W.HELDOUT_FAMILIES + W.COMBO_FAMILIES + W.INDEPENDENT_FAMILIES)


def test_twins_need_the_right_intervention():
    """trail (hidden decaying field) and its twin (extra push proportional to the current drive): almost equal while a drive is on, different after it ends."""
    w = W.World("t", "trail", 5, clean=True)
    p = w.sim.p
    tw = W.World("t", "trail_twin", 5, clean=True, law={**{k: v for k, v in p.items() if k not in ("lag",)}, "gain": p["kap"]})
    T = 36
    base = {"x0": np.stack([[3.0 * i, 0.0] for i in range(w.N)]), "v0": np.zeros((w.N, 2)), "remove": []}
    on = dict(base, segs=[[0, 0, T, 0.8, 0.0]])
    pulse = dict(base, segs=[[0, 0, 24, 0.8, 0.0]])
    d = {}
    for n, a in (("on", on), ("pulse", pulse)):                                # change of velocity over the six steps after the pulse would end
        g = [np.diff(z.simulate([a], T, 0)[1][[24, 30], 0, 0, 0]) for z in (w, tw)]
        d[n] = float(np.abs(g[0] - g[1])[0])
    assert d["pulse"] > 3 * d["on"]
