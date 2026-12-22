"""Controlled worlds leak nothing to the learner; the writer and reader learn what the evidence supports."""
import copy

import numpy as np

from swm2.sl.learner import SUCCESS_ACTIONS, Policy, StructureLearner
from swm2.sl.policy import (LearnedPolicy, Reader, Trace, W_NAMES, Writer, reader_features, writer_features)
from swm2.sl.solver import SolverConfig
from swm2.sl.worlds import make_world
from swm2.ws.program import Registry, parse, run_safe
from test_learner import make, write


def pool(n=30, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        gs = []
        for _ in range(12):
            g = np.zeros((int(rng.integers(7, 11)), int(rng.integers(7, 11))), dtype=np.int8)
            for _ in range(5):
                r, c = int(rng.integers(g.shape[0] - 2)), int(rng.integers(g.shape[1] - 2))
                g[r:r + int(rng.integers(1, 3)), c:c + int(rng.integers(1, 3))] = int(rng.integers(1, 5))
            gs.append(g)
        out.append(gs)
    return out


def test_worlds_are_deterministic_correct_and_leak_free():
    P = pool()
    a, b = make_world("compose", 0, 5, P, 6, 4), make_world("compose", 0, 5, P, 6, 4)
    assert [t.program for t in a.tasks] == [t.program for t in b.tasks] and len(a.tasks) == 10
    for t in a.tasks:
        e = parse(t.program)
        assert all(np.array_equal(run_safe(e, x, Registry()), y) for x, y in zip(t.task.demo_in, t.task.demo_out))
        assert all(np.array_equal(run_safe(e, x, Registry()), y) for x, y in zip(t.task.test_in, t.test_out))
        assert set(vars(t.task)) == {"uid", "demo_in", "demo_out", "test_in", "alt_demos"}      # nothing else reaches it
        assert t.program not in repr(t.task.uid) and "compose" not in t.task.uid
    fam = [t for t in a.tasks if t.family >= 0 and t.phase == "test"]
    assert len({t.program for t in fam}) == len(fam)                                           # unseen compositions


def test_task_ids_are_unique_across_world_kinds():
    P = pool()
    ids = [t.task.uid for k in ("rebind", "compose", "change", "negative") for t in make_world(k, 0, 9, P, 4, 2).tasks]
    assert len(ids) == len(set(ids))


def test_forbidden_operator_pairs_keep_held_out_families_disjoint():
    P = pool()
    used = {frozenset(f) for i in range(3) for f in make_world("rebind", i, 7, P, 4, 2).info["families"]}
    new = {frozenset(f) for i in range(3) for f in make_world("rebind", i, 8, P, 4, 2, forbid=frozenset(used)).info["families"]}
    assert not used & new


def test_writer_learns_a_state_dependent_choice_and_shuffled_rewards_do_not():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, len(W_NAMES)))
    X[:, 0] = 1
    R = np.zeros((300, len(SUCCESS_ACTIONS)))
    R[:, SUCCESS_ACTIONS.index("template")] = X[:, 3]                    # worth it only when this feature is high
    R[:, SUCCESS_ACTIONS.index("exact")] = -0.2
    w = Writer().fit(X, R)
    hi, lo = np.zeros(X.shape[1]), np.zeros(X.shape[1])
    hi[0] = lo[0] = 1
    hi[3], lo[3] = 2, -2
    assert w.choose(hi) == "template" and w.choose(lo) == "ignore"
    s = Writer().fit(X, R[rng.permutation(300)])
    assert abs(s.w["template"][3]) < 0.35 * abs(w.w["template"][3])


def test_learned_policy_changes_what_survives():
    t, _ = make("(map_fg (rot90 x) c3)", 2)
    base = StructureLearner(SolverConfig(macro_share=0.0), Policy("template"))
    A = base.solve(t, 6000, verify=True)
    X, R = np.zeros((4, len(W_NAMES))), np.zeros((4, len(SUCCESS_ACTIONS)))
    X[:, 0] = 1
    stores = {}
    for act in ("ignore", "template", "fragments"):
        R2 = R.copy()
        R2[:, SUCCESS_ACTIONS.index(act)] = 1.0 if act != "ignore" else 0.0
        L = StructureLearner(SolverConfig(macro_share=0.0), LearnedPolicy(Writer().fit(X, R2)))
        L.trace = Trace()
        assert L.observe(t, copy.copy(A))["success"] == act
        stores[act] = sorted(h.kind for h in L.store.items)
    assert stores["ignore"] == [] and stores["template"] == ["template"] and set(stores["fragments"]) == {"fragment"}


def test_reader_prefers_probable_cheap_candidates_and_can_stop():
    L = StructureLearner(SolverConfig(macro_share=0.0))
    write(L, "(map_fg (rot90 x) c3)", 2, "template")
    h = L.store.items[0]
    X = [reader_features(h, d, 10) for d in (0.0, 0.05, 3.0, 4.0)] * 20
    r = Reader().fit(X, [1, 1, 0, 0] * 20, None, 1e-3)
    assert r.rate(h, 0.0, 10) > r.rate(h, 4.0, 10) and r.rate(h, 0.0, 10) > r.rate(h, 0.0, 240)
    q, _ = make("(rot90 (map_fg x c5))", 3)
    L.solver.reader, L.solver.cfg.order = r, "learned"
    assert L.solve(q, 400).evals > 0
    r.stop_rate = 1.0                                                     # nothing stored is worth reading
    assert L.solve(q, 400).tried == []


def test_writer_features_use_only_permitted_observations():
    L = StructureLearner(SolverConfig(macro_share=0.0))
    L.trace = Trace()
    t, _ = make("(map_fg (rot90 x) c3)", 2)
    A = L.solve(t, 6000, verify=True)
    phi = writer_features(L.store, L.trace, A, L.scale())
    assert phi.shape == (len(W_NAMES),) and np.isfinite(phi).all()
    t.test_in = []                                                         # hidden parts cannot change the decision
    assert np.array_equal(phi, writer_features(L.store, L.trace, A, L.scale()))
