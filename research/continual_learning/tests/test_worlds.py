"""Tests for the causal worlds (clr.worlds) and the planner / online world models (clr.planning).
Run: PYTHONPATH=src OMP_NUM_THREADS=2 python -m pytest -q tests/test_worlds.py"""
import numpy as np
import pytest

from clr import worlds as W
from clr import planning as P
from clr.analytic import ridge_joint


# ---------------------------------------------------------------------------------------------------------------------
# Determinism by seed
# ---------------------------------------------------------------------------------------------------------------------
def test_transition_stream_deterministic_by_seed():
    a = W.transition_stream(n_tasks=6, n_variants=3, n_train=40, n_test=50, seed=3)
    b = W.transition_stream(n_tasks=6, n_variants=3, n_train=40, n_test=50, seed=3)
    c = W.transition_stream(n_tasks=6, n_variants=3, n_train=40, n_test=50, seed=4)
    assert a.fingerprint() == b.fingerprint()
    assert a.fingerprint() != c.fingerprint()
    for ta, tb in zip(a.tasks, b.tasks):
        assert np.array_equal(ta.meta["x_test_ood"], tb.meta["x_test_ood"])
        assert ta.meta["mech_ids"] == tb.meta["mech_ids"]


@pytest.mark.parametrize("regime", ["observational", "interventional"])
def test_trajectory_regimes_deterministic(regime):
    s = W.WorldSpec(n_hidden=1, seed=2)
    a = W.transition_stream(s, n_tasks=3, n_variants=2, n_train=50, n_test=20, regime=regime, seed=2)
    b = W.transition_stream(s, n_tasks=3, n_variants=2, n_train=50, n_test=20, regime=regime, seed=2)
    assert a.fingerprint() == b.fingerprint()


def test_control_stream_deterministic_by_seed():
    a = W.make_control_stream(n_tasks=5, kind="variant", context="codes", seed=1)
    b = W.make_control_stream(n_tasks=5, kind="variant", context="codes", seed=1)
    for ta, tb in zip(a.tasks + a.unseen, b.tasks + b.unseen):
        assert np.array_equal(ta.eval_inits, tb.eval_inits)
        assert ta.objective == tb.objective
        assert np.array_equal(ta.mech_ids, tb.mech_ids)
        assert np.array_equal(ta.ctx, tb.ctx)


def test_env_step_deterministic():
    f = W.WorldFamily(W.WorldSpec(n_hidden=1, delay=1, seed=5))
    v = f.random_variant(np.random.default_rng(0))
    outs = []
    for _ in range(2):
        rng = np.random.default_rng(9)
        S = f.sample_init(16, rng)
        for _ in range(10):
            S = f.step(v, S, rng.uniform(-1, 1, (16, f.m)), rng)
        outs.append(S)
    assert np.array_equal(outs[0], outs[1])


# ---------------------------------------------------------------------------------------------------------------------
# Ground-truth consistency
# ---------------------------------------------------------------------------------------------------------------------
def test_true_model_depends_exactly_on_recorded_parents():
    f = W.WorldFamily(W.WorldSpec(seed=0))
    for s in range(3):
        v = f.random_variant(np.random.default_rng(s))
        pred = P.TrueDeltaModel(f, v).predict
        adj = f.adjacency()
        sens = W.sensitivity_matrix(pred, f, np.zeros(0), n=300, seed=s)
        eff = W.effect_matrix(pred, f, np.zeros(0), n=300, seed=s)
        assert np.all(sens[~adj] < 1e-9) and np.all(eff[~adj] < 1e-9), "true delta depends on a non-parent"
        assert np.all(eff[adj] > 0), "a recorded parent has no effect"


def test_stream_targets_match_recorded_mechanisms():
    st = W.transition_stream(n_tasks=4, n_variants=3, n_train=60, n_test=60, seed=1)
    fam = W.WorldFamily(W.WorldSpec(**st.meta["spec"]))
    for t in st.tasks:
        v = np.array(t.meta["mech_ids"])
        X = t.x_test
        S, A = X[:, :fam.n], X[:, fam.n:fam.n + fam.m]
        pred = fam.step(v, S, A, noise=False) - S
        resid = t.y_test - pred
        assert np.abs(resid).max() < 6 * fam.spec.noise + 1e-12
        # context = per-variable code of the recorded mechanism
        assert np.allclose(X[0, fam.n + fam.m:], fam.lib.codes[v].ravel())


def test_mechanisms_recur_across_variants():
    f = W.WorldFamily(W.WorldSpec(seed=4))
    rng = np.random.default_rng(0)
    S = f.sample_init(200, rng, "in")
    A = rng.uniform(-1, 1, (200, f.m))
    v1 = np.array([0, 1, 2, 3, 4, 5])
    v2 = np.array([0, 7, 6, 3, 2, 1])              # variables 0 and 3 share mechanisms with v1
    d1 = f.step(v1, S, A, noise=False)
    d2 = f.step(v2, S, A, noise=False)
    assert np.array_equal(d1[:, [0, 3]], d2[:, [0, 3]])
    assert not np.allclose(d1[:, 1], d2[:, 1])


def test_intervention_sets_value_read_by_mechanisms():
    f = W.WorldFamily(W.WorldSpec(n_hidden=1, seed=0))
    v = f.random_variant(np.random.default_rng(1))
    env = W.CausalEnv(f, np.repeat(v[None], 8, 0), seed=0)
    env.reset(f.sample_init(8, np.random.default_rng(2)))
    mask = np.zeros((8, f.n_full), bool)
    mask[:, 2] = True
    vals = np.full((8, f.n_full), 1.25)
    before, after = env.step(np.zeros((8, f.m)), mask, vals)
    assert np.allclose(before[:, 2], 1.25)


def test_hidden_confounder_structure_recorded():
    f = W.WorldFamily(W.WorldSpec(n_hidden=1, hidden_fanout=2, seed=3))
    kids = f.hidden_children[0]
    assert len(kids) == 2
    for j in kids:
        assert f.n in f.parents[j]                 # hidden index n is a parent of each child
    for ps in f.parent_sets():
        assert all(p < f.n + f.m for p in ps)      # hidden parents are not learner inputs


def test_heldout_objectives_are_unseen_combinations_of_seen_primitives():
    f = W.WorldFamily(W.WorldSpec(seed=0))
    prims, train, held = W.objective_library(f, seed=0)
    assert len(held) > 0
    tr = {o.prims for o in train}
    seen = {p for o in train for p in o.prims}
    for o in held:
        assert o.prims not in tr
        assert all(p in seen for p in o.prims)


def test_objective_bank_matches_objective_reward():
    f = W.WorldFamily(W.WorldSpec(seed=0))
    _, train, _ = W.objective_library(f, seed=0)
    objs = train[:5]
    rng = np.random.default_rng(0)
    S = rng.uniform(-3, 3, (5, 7, f.n))
    A = rng.uniform(-1, 1, (5, 7, f.m))
    bank = W.ObjectiveBank(objs).reward(S, A)
    ref = np.stack([o.reward(S[e], A[e]) for e, o in enumerate(objs)])
    assert np.allclose(bank, ref)


# ---------------------------------------------------------------------------------------------------------------------
# Online world models
# ---------------------------------------------------------------------------------------------------------------------
def test_losse_encoding_sparsity():
    fe = P.LosseFeatures(8, d=50, n_bins=9, seed=0)
    X = np.random.default_rng(0).uniform(-3, 3, (100, 8))
    Z = fe.dense(X)
    assert np.all((Z != 0).sum(1) <= 100)
    assert np.allclose(Z.reshape(100, 50, 9).sum(2), 1.0)


def test_losse_exact_mode_equals_joint_ridge():
    r = np.random.default_rng(0)
    X, Y = r.uniform(-2, 2, (300, 8)), r.standard_normal((300, 3))
    m = P.LosseFTL(8, 3, d=30, n_bins=7, reg=0.01, mode="exact")
    for a in range(0, 300, 37):
        m.observe(X[a:a + 37], Y[a:a + 37])
    Wj = ridge_joint(m.f.dense(X), Y, 0.01)
    assert np.linalg.norm(m.exact_W() - Wj) / np.linalg.norm(Wj) < 1e-8
    m._solve()
    assert np.allclose(m.W, Wj, atol=1e-8 * np.abs(Wj).max())


def test_losse_sparse_update_solves_active_block():
    """Eq. 4: after a sample, the active block of the ridge normal equations holds exactly."""
    r = np.random.default_rng(1)
    X, Y = r.uniform(-2, 2, (200, 8)), r.standard_normal((200, 2))
    m = P.LosseFTL(8, 2, d=20, n_bins=5, reg=0.005, mode="sparse")
    m.observe(X, Y)
    s = m.f.encode(X[-1:])[0][0]
    lhs = (m.A[np.ix_(s, s)] + m.reg * np.eye(len(s))) @ m.W[s] + m.A[s] @ m.W - m.A[np.ix_(s, s)] @ m.W[s]
    assert np.allclose(lhs, m.B[s], atol=1e-8)


# ---------------------------------------------------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------------------------------------------------
def test_planner_with_true_model_is_near_oracle():
    cs = W.make_control_stream(n_tasks=6, kind="objective", seed=0, n_eval_eps=2, ep_len=25, n_unseen=0)
    P.calibrate(cs, seed=0)
    f = cs.family
    agent = P.ModelBasedAgent(P.TrueDeltaModel(f, cs.tasks[0].mech_ids), P.PlannerCfg(), f, explore_std=0)
    raw = P._evaluate(agent, cs, cs.tasks, seed=11)
    norm = np.array([P.normalized(r, t) for r, t in zip(raw, cs.tasks)])
    assert norm.mean() > 0.9, norm
    assert norm.min() > 0.75, norm
    rnd = P._evaluate(P.RandomAgent(f, seed=3), cs, cs.tasks, seed=12)
    assert np.mean([P.normalized(r, t) for r, t in zip(rnd, cs.tasks)]) < 0.2


def test_agents_only_see_objective_and_context():
    cs = W.make_control_stream(n_tasks=1, kind="objective", seed=0, n_eval_eps=1, ep_len=3, n_unseen=0)
    v = P._views(cs.tasks)[0]
    assert set(vars(v)) == {"objective", "ctx"}


def test_losse_state_dict_roundtrip_bitwise():
    import pickle
    r = np.random.default_rng(2)
    X, Y = r.uniform(-2, 2, (120, 8)), r.standard_normal((120, 3))
    for mode in ("sparse", "exact"):
        m = P.LosseFTL(8, 3, d=20, n_bins=9, mode=mode, seed=4)
        m.observe(X, Y)
        blob = pickle.dumps(m.state_dict())
        m2 = P.LosseFTL(8, 3, d=20, n_bins=9, mode=mode, seed=4)
        m2.load_state_dict(pickle.loads(blob))
        assert np.array_equal(m.predict(X[:30]), m2.predict(X[:30]))


def test_mechlib_reuses_modules_for_recurring_mechanisms():
    from clr import ORACLE, RunConfig, run_stream
    st = W.transition_stream(n_tasks=12, n_variants=3, context="none", n_train=100, n_test=50, seed=5)
    ln = P.MechLibLearner(st.in_dim, st.out_dim, d=200, seed=0)
    run_stream(ln, st, ORACLE, RunConfig(batch_size=50, eval_every=12, curve_points=1, seed=0, eval_unseen=False))
    pairs = {(j, int(t.meta["mech_ids"][j])) for t in st.tasks for j in range(st.out_dim)}
    assert ln.n_modules() <= len(pairs) + 2          # growth bounded by distinct (variable, mechanism) pairs
    assert ln.purity([t.meta["mech_ids"] for t in st.tasks])["purity"] > 0.9


def test_mechlib_code_routing_is_task_agnostic_and_composes():
    from clr import BOUNDARIES, RunConfig, run_stream
    from clr.streams import split_heldout
    st = W.transition_stream(n_tasks=16, n_variants=4, context="codes", n_train=100, n_test=80,
                             n_heldout_variants=2, seed=6)
    train, held = split_heldout(st)
    ln = P.MechLibLearner(st.in_dim, st.out_dim, d=200, seed=0, ctx_layout=(6, 2, 3))
    run_stream(ln, train, BOUNDARIES, RunConfig(batch_size=50, eval_every=16, curve_points=1, seed=0,
                                                eval_unseen=False))
    seen = {(j, int(t.meta["mech_ids"][j])) for t in train.tasks for j in range(6)}
    for t in held:                                   # held-out variants whose mechanisms were all seen: composes
        if all((j, int(t.meta["mech_ids"][j])) in seen for j in range(6)):
            assert t.score(ln.predict(t.x_test)) > 0.6
