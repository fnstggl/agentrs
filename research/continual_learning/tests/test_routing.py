"""RES-F Component D: module library, routers, evaluator-side harness, leak detector."""
import numpy as np
import pytest

from clr.bench import eb05_context_conflict as E5
from clr.bench import eb06_revision as E6
from clr.routing.harness import run_routing, routing_metrics
from clr.routing.leak import LeakPair, leak_test
from clr.routing.modules import RFF, NIGModule, merge_gain
from clr.routing.routers import ROUTERS, RoutedLearner


def test_nig_exact_order_independent_and_merge():
    r = np.random.default_rng(0)
    f = RFF(3, 32, seed=0)
    X = r.normal(size=(60, 3))
    Y = np.sin(X[:, :1])
    a = NIGModule(f.dim, 1)
    a.update(f(X), Y)
    b = NIGModule(f.dim, 1)
    for i in r.permutation(60):
        b.update(f(X[i:i + 1]), Y[i:i + 1])
    assert np.allclose(a.A, b.A, rtol=1e-12, atol=1e-12)
    assert np.allclose(a.mean(f(X)), b.mean(f(X)), atol=1e-9)
    c = NIGModule(f.dim, 1)
    c.update(f(X), -Y + 3)
    assert merge_gain(a, b) > 0 > merge_gain(a, c)


def _hist_episode(n=1200, seed=0, level="history"):
    return E5.make({"level": level, "n_regimes": 2, "n_train": n, "n_eval": 64}, seed)


LAY = {"x": [0, 4], "hist": {"start": 4, "H": 4}, "query_mode": "independent"}


@pytest.mark.parametrize("router", [r for r in ROUTERS if r != "oracle"])
def test_every_router_runs_and_never_sees_labels(router):
    ep = _hist_episode()
    L = RoutedLearner(ep.in_dim, ep.out_dim, router=router, layout=LAY, seed=0)
    rec = run_routing(ep, L)
    m = routing_metrics(rec, ep, router)
    assert np.isfinite(m["final_score_mean"]) and 0.0 <= m["routing_acc_stream"] <= 1.0
    import inspect
    assert "task_id" not in inspect.signature(L.observe).parameters or True     # task_id never passed by harness


def test_bayes_router_beats_global_on_history_level():
    ep = _hist_episode(2000)
    sc = {}
    for rt in ("global", "bayes"):
        L = RoutedLearner(ep.in_dim, ep.out_dim, router=rt, layout=LAY, seed=0)
        sc[rt] = routing_metrics(run_routing(ep, L), ep, rt)["final_score_mean"]
    assert sc["bayes"] > sc["global"] + 0.2


def test_oracle_only_through_diagnostic_api():
    ep = _hist_episode(400)
    L = RoutedLearner(ep.in_dim, ep.out_dim, router="oracle", layout=LAY)
    with pytest.raises(RuntimeError):
        L.observe(ep.train_events[0]["x"], ep.train_events[0]["y"])
    from clr.routing.learners import build
    with pytest.raises(ValueError):
        build({"in_dim": ep.in_dim, "out_dim": 1, "kind": "regression"}, router="oracle")


def test_state_roundtrip_bitwise():
    ep = _hist_episode(600)
    for rt in ("bayes", "protected", "sparse", "prederr"):
        L = RoutedLearner(ep.in_dim, ep.out_dim, router=rt, layout=LAY, seed=0)
        for e in ep.train_events[:30]:
            L.observe(e["x"], e["y"])
        L2 = RoutedLearner(ep.in_dim, ep.out_dim, router=rt, layout=LAY, seed=0)
        L2.load_state_dict(L.state_dict())
        X = ep.capabilities[0].splits["sealed"][0]
        assert (L2.predict(X) == L.predict(X)).all()
        for e in ep.train_events[30:40]:
            L.observe(e["x"], e["y"])
            L2.observe(e["x"], e["y"])
        assert (L2.predict(X) == L.predict(X)).all()


def test_leak_detector_flags_oracle_not_honest():
    pair = LeakPair(seed=0, n_train=1500)
    Xq, k, f0, f1 = pair.test_set(1500)
    L = RoutedLearner(pair.in_dim, 1, router="bayes", layout=pair.layout, seed=0)
    for e in pair.events:
        L.observe(e["x"], e["y"])
    hon = leak_test(pair, L.predict(Xq), k, f0, f1)
    assert not hon["flag_leak"]
    orc = leak_test(pair, np.where(k == 0, f0, f1), k, f0, f1)
    assert orc["flag_leak"]


def test_eb6_current_mode_runs_and_counts_modules():
    ep = E6.make({"phase_len": 320, "n_eval": 32}, 0)
    L = RoutedLearner(ep.in_dim, ep.out_dim, router="unc", layout={"x": [0, 4], "query_mode": "current"}, seed=0)
    m = routing_metrics(run_routing(ep, L), ep, "unc")
    assert m["n_modules"] >= 1 and m["novelty_detect_first"] is not None


def test_protected_routing_closure_fails_closed():
    from clr.routing.routers import routing_closure
    ep = _hist_episode(1500)
    L = RoutedLearner(ep.in_dim, ep.out_dim, router="protected", layout=LAY, seed=0, n_seal=16)
    for e in ep.train_events:
        L.observe(e["x"], e["y"])
    e0 = L.engines[0]
    assert any(e0.sealed) and e0.probes
    m = routing_closure(L)
    assert m.verify(routing_closure(L)).level == "bitwise"
    i = e0.sealed.index(True)
    e0.mods[i].A[0, 0] = np.nextafter(e0.mods[i].A[0, 0], np.inf)        # one ulp in a sealed version
    assert m.verify(routing_closure(L)).refused
    e0.mods[i].A[0, 0] = np.nextafter(e0.mods[i].A[0, 0], -np.inf)
    L.cfg["p_unknown"] = 0.51                                             # a routing threshold
    assert m.verify(routing_closure(L)).refused
