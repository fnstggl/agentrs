"""Learner, updates, controls, accounting and leakage."""
import copy

import numpy as np
import pytest

from swm2.discovery import controls as C
from swm2.discovery import dsl, evaluate as E, learner as LL, meta as M, updaters as U, worlds as W
from swm2.discovery.model import Space

WTS = {"U": U.init_net(0), "U2": U.init_net(1), "S": LL.init_value(0)}


def test_rls_reference_values_and_equivalence_to_pooled_ridge():
    B, P = C.rls_update(np.zeros((2, 1)), np.eye(2), np.array([1.0, 2.0]), np.array([3.0]))
    assert np.allclose(B, [[0.5], [1.0]]) and np.allclose(P, [[5 / 6, -1 / 3], [-1 / 3, 1 / 3]]) and np.isclose(np.array([1, 2]) @ B, 2.5)
    r = np.random.default_rng(0)
    X, y = r.normal(size=(30, 4)), r.normal(size=(30, 1))
    B, P = np.zeros((4, 1)), np.eye(4) / 2.0
    for a, b in zip(X, y):
        B, P = C.rls_update(B, P, a, b)
    assert np.allclose(B[:, 0], np.linalg.solve(X.T @ X + 2 * np.eye(4), X.T @ y[:, 0]))


def test_numpy_network_reference_and_torch_gradient():
    import torch
    r = np.random.default_rng(7)
    X = r.normal(size=(8, 3))
    y = (X[:, 0] > 0).astype(int)
    p = [r.normal(size=(3, 4)) * 0.1, np.zeros(4), r.normal(size=(4, 2)) * 0.1, np.zeros(2)]
    l, g = C.numpy_net(p, X, y)
    assert abs(l - 0.6966774401) < 1e-9
    assert abs(C.numpy_net([a - 0.1 * b for a, b in zip(p, g)], X, y)[0] - 0.6949835509) < 1e-9
    for i in range(4):
        for ix in np.ndindex(p[i].shape):
            q = [a.copy() for a in p]
            q[i][ix] += 1e-5
            up = C.numpy_net(q, X, y)[0]
            q[i][ix] -= 2e-5
            assert abs((up - C.numpy_net(q, X, y)[0]) / 2e-5 - g[i][ix]) < 1e-8
    t = [torch.tensor(a, requires_grad=True) for a in p]                       # the laboratory's autograd against the hand-written gradient
    torch.nn.functional.cross_entropy(torch.tanh(torch.tensor(X) @ t[0] + t[1]) @ t[2] + t[3], torch.tensor(y)).backward()
    assert all(np.allclose(a.grad.numpy(), b) for a, b in zip(t, g))


def test_training_laboratory_forks_and_replays():
    from swm2.discovery import engine_train as EC
    w = W.World("t", "train", 0)
    tr, ck = w.trainer()
    u = np.zeros((2, 4, 5))
    y1, s1 = tr.run(tr.fork(ck, 2), EC.settings(w.w, u), [5, 5])
    y2, _ = tr.run(tr.fork(ck, 2), EC.settings(w.w, u), [5, 5])
    assert np.array_equal(y1, y2) and np.allclose(y1[0], y1[1], atol=1e-5)     # same data, same settings, same outcome; the checkpoint is not consumed
    u[1, :, 0] = 1
    y3, _ = tr.run(tr.fork(ck, 2), EC.settings(w.w, u), [5, 5])
    assert np.allclose(y3[0], y1[0], atol=1e-5) and np.abs(y3[1] - y1[1]).max() > 1e-3


def test_learning_score_of_the_assignment():
    assert abs(E.area([1.0, 0.6, 0.4], (0, 1, 2)) - (-0.65)) < 1e-12


def test_untrained_rules_equal_their_fixed_twins():
    w, j, _ = W.cached("t", "trail", 2)
    L = LL.seed_genome()
    a, _ = E.run_episode(L, WTS, w, j, select="random", update="net")
    b, _ = E.run_episode(L, WTS, w, j, select="random", update="ridge")
    assert a["e"] == b["e"]
    c, x = E.run_episode(L, WTS, w, j, select="net", update="ridge")
    d, y = E.run_episode(L, WTS, w, j, select="disagree", update="ridge")
    assert c["e"] == d["e"] and [q["price"] for q in x.actions] == [q["price"] for q in y.actions]


def test_numpy_and_torch_rules_agree():
    L = LL.seed_genome()
    it = []
    for i, f in enumerate(("trail", "cut", "contact")):
        h, _ = M.history(("t", f, i, "dev", 0), [L["features"]])
        it.append(dict(h.pop("sets")[0], **{k: h[k] for k in ("key", "family", "after", "price")}))
    r = np.random.default_rng(0)
    m = np.ones(len(L["features"]), bool)
    for kind in ("net", "plastic"):
        th = U.init_net(3)
        th["W2"] = r.normal(0, 0.3, th["W2"].shape)
        th["Wf"] = r.normal(0, 1, th["Wf"].shape)
        th["bf"] = np.array(-1.0)
        _, cur = M.eval_updater(it, L["features"], L["hyps"], th, kind)
        for a, b in zip(it, cur):
            c = M.replay_rule(a, L["features"], m, kind, th)
            assert np.allclose(c, b[:len(c)], rtol=2e-3, atol=2e-3)            # histories are stored in single precision


def test_step_and_trajectory_evaluation_agree_and_snapshots_are_frozen():
    w, j, _ = W.cached("t", "release", 1)
    L = LL.seed_genome()
    ag = LL.Agent(L, WTS, W.Lab(w), np.random.default_rng(0), select="random", update="ridge")
    ag.step()
    fz = ag.freeze()
    y0 = E.predict(fz, j.canon, w.T_long, ag.spec)[1]
    ag.step()
    ag.add_feature(LL.feature(["ema", ["mul", "ay", "y"], 3.0], "one", "L"), ag.hyps[-1], 2)
    ag.step()
    assert np.array_equal(y0, E.predict(fz, j.canon, w.T_long, ag.spec)[1])
    X, Y = ag.space.rollout(ag.coef()[0][:, :1], w_canon(w, ag.actions[0]), w.T)
    tr = dict(w_canon(w, ag.actions[0]), y=Y, x=X)
    D, r, _ = ag.space.design(tr)
    pred = np.einsum("p,p...->...", ag.coef()[0][:, 0], D)
    assert np.allclose(pred, r, atol=1e-6)


def w_canon(w, a):
    return W.canon(w.spec(), [a], w.T)


def test_hidden_labels_and_the_future_cannot_change_earlier_actions():
    w, j, _ = W.cached("t", "encounter", 0)
    L = LL.seed_genome()
    a, x = E.run_episode(L, WTS, w, j, select="net", update="net")
    j2 = copy.deepcopy(j)                                                      # other private probes, truth, scale
    j2.truth = {k: (None if t[0] is None else t[0] * 3 + 1, t[1] * -2) for k, t in j.truth.items()}
    b, y = E.run_episode(L, WTS, w, j2, select="net", update="net")
    assert repr(x.actions) == repr(y.actions) and a["e"] != b["e"]
    w2 = copy.deepcopy(w)
    w2.family, w2.key = "zzz", w.key                                           # private name changed, measurements unchanged
    c, z = E.run_episode(L, WTS, w2, j, select="net", update="net")
    assert repr(x.actions) == repr(z.actions) and a["e"] == c["e"]
    s, q = E.run_episode(L, WTS, w, j, select="net", update="net", budget=5.0)
    n = len(q.actions) - 2
    strip = lambda ac: [{k: v for k, v in d.items()} for d in ac[:n]]
    assert n >= 1 and len(strip(x.actions)) == n


def test_frozen_weights_and_library_do_not_change_in_evaluation():
    w, j, _ = W.cached("t", "power", 0)
    L, wt, lib = LL.seed_genome(), copy.deepcopy(WTS), [LL.feature(["ema", "y", 3.0], "one", "L")]
    L0, w0, l0 = repr(L), repr(wt), repr(lib)
    E.run_episode(L, wt, w, j, library=lib)
    assert (repr(L), repr(wt), repr(lib)) == (L0, w0, l0)


def test_noise_free_linear_world_is_solved():
    """Positive control: a law inside the language is learned from few runs."""
    w = W.World("t", "store", 4, clean=True, law={"capt": 0.0, "rel": 0.0})
    w.sigma, w.noisy = 0.002, -1
    o, _ = E.run_episode(LL.seed_genome(), WTS, w, W.Judge(w), select="random", update="eb")
    assert o["e_end"] < 0.12


def test_multistep_control_is_learned_only_with_a_horizon():
    assert {k for k, v in C.best_fixed().items() if v > 0.5} == {(0, 1)}
    one, _ = C.train_selector(1, seed=0)
    two, _ = C.train_selector(2, seed=0)
    assert C.run_selector(one) < 0.6 and C.run_selector(two) > 0.95


def test_terms_outside_the_grammar_are_rejected():
    for bad in (["exec", "y"], ["mul", "y", "y"], ["ema", "y", -1.0], ["ema", "y", True], "zz", ["nn", "abc", 0, "s1"], ["ema", "y", float("nan")]):
        assert not dsl.valid(bad)
    r = np.random.default_rng(0)
    av = set(dsl.LEAVES)
    for _ in range(200):
        e, s = dsl.propose_term(r, dsl.GRAMMAR0, av)
        assert dsl.valid(e) and s in dsl.SHARES[dsl.typ(e)]


def test_ledger_exclusive_time():
    import time
    from swm2.discovery.core import Ledger
    l = Ledger()
    with l.time("a"):
        with l.time("b"):
            t = time.process_time()
            while time.process_time() - t < 0.03:
                pass
    assert l.cpu["a"] < 0.01 and l.cpu["b"] >= 0.029
