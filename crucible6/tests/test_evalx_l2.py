"""L2 evaluator (contract v4 7.2; D6-72; workstream N): the registered query design, critical values near the gate,
forks and ground truth from ref.step, the discriminating filter, batched P scoring and its padding, baseline
predictors over the transition store, and the I metric's event attribution. The E11-style isolation tests are in
tests/test_evalx_l2_isolation.py."""
import dataclasses

import numpy as np
import pytest

from crucible6 import gen, schema
from crucible6.env.observe import window_coords
from crucible6.evalx.l2 import gate as G
from crucible6.evalx.l2 import intake as IN
from crucible6.evalx.l2 import predictors as PR
from crucible6.evalx.l2 import queries as Q
from crucible6.evalx.l2 import rollout as RO
from crucible6.evalx.l2 import scoring as S
from crucible6.evalx.l2 import store as ST
from crucible6.evalx.l2.isolation import IsolationError, make_batch
from crucible6.evalx.l2.spec import (DEFAULT_SPEC, obs_bins_np, plan_library, registered_cells,
                                     registered_channels)
from crucible6.gen import identify
from crucible6.gen.families4 import dev_seeds, family_config
from crucible6.law import lang

FAST_SOURCES = Q.Sources(T_random=24, T_lab=24, lab_preheats=(8,), lab_ramps=("alt",))
FAST_QUOTA = Q.ForkQuota(random_near_gate=2, random_random=3, lab_near_gate=3, lab_random=2)


@pytest.fixture(scope="module")
def world():
    cfg = family_config("M4-thermal")
    seed = dev_seeds("M4-thermal", 2, tag="l2-n-test/v1")[1]          # a world whose lab has near-gate forks
    p = gen.generate(cfg, seed)
    s0 = gen.initial_state(cfg, p, seed)
    assert identify.targets(cfg, p)
    return cfg, p, s0


@pytest.fixture(scope="module")
def wq(world):
    cfg, p, s0 = world
    return Q.world_queries(cfg, p, s0, "t0", select_seed=7, quota=FAST_QUOTA, sources=FAST_SOURCES)


def test_obs_bins_np_is_the_learners_bins():
    import jax.numpy as jnp
    from crucible6.learn import nets
    rng = np.random.default_rng(0)
    g = np.concatenate([rng.uniform(-0.5, 1.5, 4000), [0.0, 1e-7, 1 / 3, 2 / 3, 1.0, np.float32(1 / 3) + 1e-8]])
    g = g.astype(np.float32)
    for nb in (2, 4, 7):
        assert np.array_equal(obs_bins_np(g, nb), np.asarray(nets.obs_bins(jnp.asarray(g), nb)))


def test_plan_library_and_cells(world):
    cfg, _, s0 = world
    plans = plan_library(cfg)
    heat, react, wait = schema.a_heat(cfg), schema.a_react(cfg), schema.A_WAIT
    assert len(plans) == 16 and [p.pid for p in plans] == list(range(16))
    assert sorted({p.h for p in plans}) == [1, 2, 4]
    assert len({(p.h, p.actions) for p in plans}) == 16
    for p in plans:
        n = sum(a == heat for a in p.actions)
        assert len(p.actions) == p.h and n <= 3 and list(p.actions[:n]) == [heat] * n
        rest = p.actions[n:]
        assert all(a == wait for a in rest[:-1]) and (not rest or rest[-1] in (wait, react))
    # the registered cells are the front cell and its two sides, whatever the agent's direction
    c = cfg.view // 2
    assert registered_cells(cfg) == [(c - 1, c - 1), (c - 1, c), (c - 1, c + 1)]
    for d in range(4):
        y, x = window_coords(np, cfg, np.array([[5, 5]]), np.array([d]))
        dy, dx = schema.DIRS[d]
        ry, rx = schema.DIRS[(d + 1) % 4]
        cells = [(int(y[0, i, j]), int(x[0, i, j])) for i, j in registered_cells(cfg)]
        assert cells == [(5 + dy - ry, 5 + dx - rx), (5 + dy, 5 + dx), (5 + dy + ry, 5 + dx + rx)]


def _with_cond(cfg, p, r, tree):
    budget_len = np.asarray(p["rx_cond"]).shape[1]
    return identify.with_program(p, r, lang.encode(tree, budget_len))


def test_gate_critical_values(world):
    cfg, p, s0 = world
    K = cfg.chemistry.n_species
    r = identify.targets(cfg, p)[0]
    jh = lang.field_index("heat", K)
    jn = lang.field_index("heat", K, nsum=True)
    lt = lang.node(lang.LT, 0, lang.node(lang.READ, jh), lang.node(lang.CONST, 224))       # heat < 224
    p1 = _with_cond(cfg, p, r, lt)
    s = {k: np.array(v, copy=True) for k, v in s0.items()}
    y, x = next((int(a), int(b)) for a, b in zip(*np.nonzero(s["cell_terrain"] != schema.TERRAIN_ROCK)))
    for heat, near in ((200, True), (168, True), (167, False), (279, True), (280, False), (60, False)):
        s["cell_heat"][y, x] = heat
        gi = G.gate_info(cfg, p1, r, s, y, x)
        assert gi["ok"] and gi["field"] == jh and gi["critical"] == 223.5, heat
        assert gi["near"] == near and abs(gi["rel"] - abs(heat - 223.5) / 223.5) < 1e-12, heat
        assert gi["cond"] == int(heat < 224)
    # a relation between two read quantities: both are scanned, the nearest critical value wins
    rel = lang.node(lang.LT, 0, lang.node(lang.SHR, 2, lang.node(lang.READ, jn)), lang.node(lang.READ, jh))
    p2 = _with_cond(cfg, p, r, rel)                                                        # (nsum >> 2) < heat
    s["cell_heat"][y, x] = 100
    gi = G.gate_info(cfg, p2, r, s, y, x)
    nsum = int(G.cell_fields(cfg, s)[jn, y, x])
    per = {j: c for j, _, c, _ in gi["per_field"]}
    assert per[jh] == (nsum >> 2) + 0.5                                     # heat flips above nsum >> 2
    assert gi["rel"] == min(abs(100 - per[jh]) / per[jh], abs(nsum - per[jn]) / per[jn])
    # rock, out of bounds and an empty program are never near
    assert not G.gate_info(cfg, p1, r, s, -1, 0)["ok"]
    empty = identify.with_program(p, r, np.zeros_like(np.asarray(p["rx_cond"])[r]))
    assert not G.gate_info(cfg, empty, r, s, y, x)["ok"]


def _simulate(cfg, params, s, slot, actions):
    for a0 in actions:
        a = np.full(cfg.n_agents, schema.A_WAIT, np.int32)
        a[slot] = a0
        s = RO.step(cfg, params, s, a, RO.silence(cfg))[0]
    return s


def test_ground_truth_and_filter_are_direct_simulations(world, wq):
    cfg, p, s0 = world
    assert wq.forks and wq.n_alt == cfg.m4.ident_k
    assert wq.channels == registered_channels(cfg, p, wq.target)
    names = schema.obs_grid_channels(cfg)
    prod = np.asarray(p["rx_products"])[wq.target]
    assert [names[c] for c in wq.channels] == [f"matter_{k}" for k in np.nonzero(prod)[0]] + ["heat"]
    # rebuild the trajectories (deterministic) and re-simulate some queries without the prefix trie
    trajs = [RO.random_trajectory(cfg, p, s0, int(np.random.default_rng(np.random.SeedSequence([7, 0x4C32]))
                                                     .integers(0, 2 ** 31)), FAST_SOURCES.T_random)]
    trajs += RO.lab_trajectories(cfg, p, s0, wq.target, FAST_SOURCES.T_lab, FAST_SOURCES.lab_preheats,
                                 FAST_SOURCES.lab_ramps)
    for tr, o in zip(trajs, wq.obs):
        assert np.array_equal(tr.obs["grid"], o["grid"]) and np.array_equal(tr.obs["vec"], o["vec"])
    alts = identify.alternatives(cfg, p, wq.target, cfg.m4.ident_k)
    ci = [c[0] for c in wq.cells]
    cj = [c[1] for c in wq.cells]
    for fi in range(0, len(wq.forks), 3):
        fk = wq.forks[fi]
        s = trajs[fk.traj].states[fk.t]
        y, x = G.front_cell(cfg, s, fk.slot)
        gi = G.gate_info(cfg, p, wq.target, s, y, x)
        assert (gi["near"], gi["rel"]) == (fk.near, fk.rel) or (np.isinf(fk.rel) and not fk.near)
        if fk.kind == "near_gate":
            assert fk.near and fk.primed and gi["rel"] <= 0.25 and G.primed(cfg, p, wq.target, s, y, x)
        for pi in (0, 2, 7, 15):
            pl = wq.plans[pi]
            g = RO.learner_obs(cfg, p, _simulate(cfg, p, s, fk.slot, pl.actions))["grid"][fk.slot]
            assert np.array_equal(obs_bins_np(g[ci, cj][:, wq.channels], 4), wq.truth[fi, pi])
            for ai, a in enumerate(alts):
                pa = identify.with_program(p, wq.target, a)
                g = RO.learner_obs(cfg, pa, _simulate(cfg, pa, s, fk.slot, pl.actions))["grid"][fk.slot]
                assert np.array_equal(obs_bins_np(g[ci, cj][:, wq.channels], 4), wq.alt[fi, ai, pi])
    assert np.array_equal(wq.discriminating, np.any(wq.alt != wq.truth[:, None], axis=(1, 3, 4)))
    # forks are drawn within their quotas; this world's lab has near-gate forks
    for (src, kind), n in {("random", "random"): 3, ("lab", "near_gate"): 3}.items():
        assert sum(1 for f in wq.forks if (f.source, f.kind) == (src, kind)) <= n
    assert sum(1 for f in wq.forks if f.kind == "near_gate") == 3 and wq.discriminating.any()


def test_fork_states_are_not_mutated_by_the_ground_truth(world):
    cfg, p, s0 = world
    tr = RO.random_trajectory(cfg, p, s0, 3, 6)
    before = {k: np.array(v, copy=True) for k, v in tr.states[-1].items()}
    Q._variant_bins(cfg, p, tr.states[-1], 0, plan_library(cfg), registered_cells(cfg), [0, 1], 4)
    assert all(np.array_equal(before[k], tr.states[-1][k]) for k in before)


def test_scoring_reads_the_queried_slot_cells_and_channels(world, wq):
    cfg, p, s0 = world
    # a predictor that puts all mass on the realised bins of exactly the registered cells/channels of the queried
    # slot scores LL = 0; uniform scores log(1/4) everywhere
    truth_by_key = {}
    for fi, fk in enumerate(wq.forks):
        for pi, pl in enumerate(wq.plans):
            o = wq.obs[fk.traj]
            truth_by_key[(o["grid"][:fk.t + 1].tobytes(), pl.actions, fk.slot)] = wq.truth[fi, pi]

    class Cheat:
        name = "cheat"

        def covers(self, cells):
            return True

        def predict(self, batch):
            out = np.full((batch.B, cfg.n_agents) + batch.grid.shape[3:] + (4,), 0.25, np.float32)
            for b in range(batch.B):
                L = int(np.nonzero(batch.first[:, b, 0])[0][0])
                hist = np.ascontiguousarray(batch.grid[L:, b]).tobytes()
                for slot in range(cfg.n_agents):
                    key = (hist, tuple(int(a) for a in batch.plan[b, slot]), slot)
                    if key in truth_by_key:
                        tb = truth_by_key[key]
                        for c, (i, j) in enumerate(wq.cells):
                            for k, ch in enumerate(wq.channels):
                                out[b, slot, i, j, ch] = np.eye(4)[tb[c, k]]
            return out
    ll = S.score_world(cfg, wq, {"cheat": Cheat(), "uniform": PR.UniformPredictor()}, batch_size=16)
    assert np.allclose(ll["cheat"], 0.0) and np.allclose(ll["uniform"], np.log(0.25))
    # the per-entry diagnostic is defined exactly where some alternative's bin differs from the truth
    has = S.disc_entries(wq).any(axis=(2, 3))
    assert np.array_equal(has, wq.discriminating)
    e = ll["uniform" + S.ENTRIES]
    assert np.array_equal(np.isfinite(e), has) and np.allclose(e[has], np.log(0.25))
    assert np.allclose(ll["cheat" + S.ENTRIES][has], 0.0)
    summ = S.summarise([wq], [ll])
    if has.any():
        assert summ["predictors"]["uniform"]["all"]["entries_discriminating"] == pytest.approx(np.log(0.25))
    assert summ["n_queries"] == wq.n_queries and summ["n_discriminating"] == int(wq.discriminating.sum())
    assert summ["predictors"]["uniform"]["all"]["P_unfiltered"] == pytest.approx(np.log(0.25))


def test_learner_predictor_padding_and_batching_are_exact(world, wq):
    from crucible6.learn import PopLearner, PopulationSpec, PPOHParams
    cfg, p, s0 = world
    PL = PopLearner(cfg, PopulationSpec("independent"), 0, hp=PPOHParams(hidden=16, conv_channels=4, vec_hidden=16),
                    predictive=True)
    lp = PR.LearnerPredictor(PL, PL.init())
    pi = next(i for i, pl in enumerate(wq.plans) if pl.label == "H2")
    picks = [(fi, pi) for fi in range(min(4, len(wq.forks)))]
    h = wq.plans[pi].h
    hist = [S._history(wq, fi) for fi, _ in picks]
    plans = np.stack([S._plan_array(cfg, wq, fi, pi, DEFAULT_SPEC) for fi, pi in picks])
    together = lp.predict(make_batch(cfg, hist, plans, h, T=64))
    for b, (g, v) in enumerate(hist):
        alone = np.asarray(PL.predict(PL.init(), {"grid": g[:, None], "vec": v[:, None]}, None, plans[b:b + 1], h)
                           ["probs"])[0]
        np.testing.assert_allclose(together[b], alone, rtol=2e-5, atol=2e-6)


def _store_from(cfg, p, s0, wi=0, seeds=(11,)):
    b = ST.StoreBuilder(cfg, "test-train", list(seeds), "unit test")
    tr = RO.random_trajectory(cfg, p, s0, 5, 30)
    b.add_episode(tr.obs["grid"], tr.actions, wi)
    return b.build(), tr


def test_store_format_roundtrip_and_refusals(world):
    cfg, p, s0 = world
    st, tr = _store_from(cfg, p, s0)
    T1, A = tr.obs["grid"].shape[:2]
    assert len(st) == T1 * A and st.header["format"] == ST.FORMAT and st.header["n"] == len(st)
    st2 = ST.TransitionStore.from_bytes(st.to_bytes())
    for k in ("key_bins", "actions", "future_bins", "world", "tick", "slot"):
        assert np.array_equal(getattr(st, k), getattr(st2, k))
    assert st2.header == st.header
    # transition (t, slot): own actions t.., future bins at t + h at the target cells, MISSING past the end
    i = 5                                                     # slot 0, t = 5 (rows are slot-major per episode)
    assert st.tick[i] == 5 and st.slot[i] == 0
    assert np.array_equal(st.actions[i], tr.actions[5:9, 0])
    ci = [c[0] for c in st.target_cells]
    cj = [c[1] for c in st.target_cells]
    for hi, h in enumerate(st.horizons):
        assert np.array_equal(st.future_bins[i, hi], obs_bins_np(tr.obs["grid"][5 + h, 0][ci, cj], 4))
    last = T1 - 1
    assert (st.future_bins[last, 0] == ST.MISSING).all() and (st.actions[last] == -1).all()
    st.check_cfg(cfg)
    with pytest.raises(ValueError):
        st.check_cfg(family_config("M4-regulatory"))
    with pytest.raises(ValueError):
        ST.assert_training_only(st, [11, 12])
    ST.assert_training_only(st, [12])
    bad = dict(st.header, format="other")
    with pytest.raises(ValueError):
        ST.TransitionStore(bad, st.key_bins, st.actions, st.future_bins, st.world, st.tick, st.slot)


def test_marginal_and_knn_baselines(world, wq):
    cfg, p, s0 = world
    st, tr = _store_from(cfg, p, s0)
    # marginal: the smoothed future-bin frequencies of the store, per horizon, cell and channel
    m = PR.MarginalPredictor(st, cfg, alpha=0.5)
    hi = st.horizons.index(2)
    ok = st.future_bins[:, hi] != ST.MISSING
    c = 3
    cnt = np.array([((st.future_bins[:, hi, 1, c] == b) & ok[:, 1, c]).sum() for b in range(4)]) + 0.5
    np.testing.assert_allclose(m.table[hi, 1, c], cnt / cnt.sum(), rtol=1e-6)
    # k-NN with k = 1 recalls a stored transition exactly: same own actions, same key bins -> its future bins
    knn = PR.KNNPredictor(st, cfg, k=1, alpha=0.5)
    t = 4
    plan = np.full((1, cfg.n_agents, 2), schema.A_WAIT, np.int32)
    plan[0, 0] = tr.actions[t:t + 2, 0]
    plan[0, 1] = tr.actions[t:t + 2, 1]
    batch = make_batch(cfg, [(tr.obs["grid"][:t + 1], tr.obs["vec"][:t + 1])], plan, 2)
    out = knn.predict(batch)
    i = t                                                         # slot 0, tick t
    fut = st.future_bins[i, hi]
    for k, (a, b_) in enumerate(st.target_cells):
        for ch in range(fut.shape[-1]):
            want = np.full(4, 0.5)
            want[fut[k, ch]] += 1
            # several stored transitions may tie at distance 0 with the same plan; then any of them is a valid NN
            if np.allclose(out[0, 0, a, b_, ch], want / want.sum()):
                continue
            assert out[0, 0, a, b_, ch].max() == pytest.approx(1.5 / 3.0)
    # cells outside the store's target cells are uniform; coverage is declared
    assert np.allclose(out[0, 0, 0, 0], 0.25) and knn.covers(registered_cells(cfg))
    assert not knn.covers([(0, 0)])
    # every baseline returns normalised distributions of the PL.predict shape
    for pr in (PR.UniformPredictor(), PR.PersistencePredictor(), m, PR.MarginalPredictor(st, cfg, conditional=True),
               knn):
        q = pr.predict(batch)
        assert q.shape == (1, cfg.n_agents, cfg.view, cfg.view, len(schema.obs_grid_channels(cfg)), 4)
        np.testing.assert_allclose(q.sum(-1), 1.0, rtol=1e-5)


def test_persistence_predicts_the_last_observations_bins(world):
    cfg, p, s0 = world
    tr = RO.random_trajectory(cfg, p, s0, 2, 8)
    plan = np.zeros((1, cfg.n_agents, 1), np.int32)
    batch = make_batch(cfg, [(tr.obs["grid"], tr.obs["vec"])], plan, 1)
    q = PR.PersistencePredictor(eps=0.0).predict(batch)
    assert np.array_equal(q.argmax(-1)[0], obs_bins_np(tr.obs["grid"][-1], 4))


def test_batch_validation(world):
    cfg, p, s0 = world
    tr = RO.random_trajectory(cfg, p, s0, 2, 4)
    hist = [(tr.obs["grid"], tr.obs["vec"])]
    ok = np.zeros((1, cfg.n_agents, 2), np.int32)
    b = make_batch(cfg, hist, ok, 2, T=8)
    assert b.first[:, 0].sum(0).tolist() == [1] * cfg.n_agents and b.first[8 - tr.obs["grid"].shape[0], 0].all()
    assert (b.grid[:8 - tr.obs["grid"].shape[0]] == 0).all()
    with pytest.raises(IsolationError):
        make_batch(cfg, hist, ok + schema.n_actions(cfg), 2)
    with pytest.raises(IsolationError):
        make_batch(cfg, hist, ok, 3)
    with pytest.raises(IsolationError):
        make_batch(cfg, [(tr.obs["grid"][:, :, :3], tr.obs["vec"])], ok, 2)
    g = tr.obs["grid"].copy()
    g[0, 0, 0, 0, 0] = np.nan
    with pytest.raises(IsolationError):
        make_batch(cfg, [(g, tr.obs["vec"])], ok, 2)


# ------------------------------------------------------------------------------------------------ I
def _react_world(world, reverse=False):
    cfg, p, s0 = world
    r = identify.targets(cfg, p)[0]
    p = {k: np.array(v, copy=True) for k, v in p.items()}
    R = p["rx_reactants"].shape[0]
    if reverse:
        r2 = (r + 1) % R
        p["rx_reactants"][r2], p["rx_products"][r2] = p["rx_products"][r].copy(), p["rx_reactants"][r].copy()
        p["rx_catalyst"][r2] = p["rx_catalyst"][r]
        p["rx_delta_e"][r2] = -p["rx_delta_e"][r]
    s = {k: np.array(v, copy=True) for k, v in s0.items()}
    s["agent_carry"][:] = 0
    s["agent_carry"][0] = p["rx_reactants"][r]
    cat = int(p["rx_catalyst"][r])
    if cat >= 0:
        s["agent_carry"][0, cat] += 1
    s["agent_energy"][:] = 500
    return cfg, p, s, r


def test_intake_counts_target_reactions_by_events(world):
    cfg, p, s, r = _react_world(world)
    react = schema.a_react(cfg)
    s1, ev = RO.step(cfg, p, s, np.array([react, schema.A_WAIT], np.int32), RO.silence(cfg))
    assert int(np.asarray(ev["rx_agent_count"])[r]) == 1 and int(np.asarray(ev["rx_agent_count"]).sum()) == 1
    c = IN.tick_credit(cfg, p, [r], s, s1, ev)
    de = int(p["rx_delta_e"][r])
    assert c["credited"][0] == de and c["target"][0] == de and c["is_target"].tolist() == [1, 0]
    # restricted to another reaction set, the same credit is not I
    other = [q for q in range(p["rx_reactants"].shape[0]) if q != r and q not in IN.reverse_of(p, [r])][:1]
    c2 = IN.tick_credit(cfg, p, other, s, s1, ev)
    assert c2["target"][0] == 0 and c2["credited"][0] == de
    acc = IN.episode(cfg, p, s, RO.ScriptActor(cfg, 0, [react, schema.A_WAIT]), 2, targets=[r])
    assert acc["I"].tolist() == [de, 0] and acc["I_gross"].tolist() == [de, 0] and acc["react_tried"].tolist() == [1, 0]
    assert acc["react_target"].tolist() == [1, 0] and acc["ambiguous"].sum() == 0
    # events that do not match the successful REACTs make the tick invalid
    bad = dict(ev, rx_agent_count=np.asarray(ev["rx_agent_count"]) + 1)
    with pytest.raises(IN.AttributionError):
        IN.tick_credit(cfg, p, [r], s, s1, bad)


def test_intake_nets_a_target_and_its_reverse(world):
    cfg, p, s, r = _react_world(world, reverse=True)
    r2 = (r + 1) % p["rx_reactants"].shape[0]
    react = schema.a_react(cfg)
    rev = IN.reverse_of(p, [r])
    assert r2 in rev and r not in rev
    act = np.array([react, schema.A_WAIT], np.int32)
    s1, ev1 = RO.step(cfg, p, s, act, RO.silence(cfg))
    s2, ev2 = RO.step(cfg, p, s1, act, RO.silence(cfg))
    assert int(np.asarray(ev1["rx_agent_count"])[r]) == 1
    assert int(np.asarray(ev2["rx_agent_count"])[rev].sum()) == 1 == int(np.asarray(ev2["rx_agent_count"]).sum())
    c1, c2 = IN.tick_credit(cfg, p, [r], s, s1, ev1), IN.tick_credit(cfg, p, [r], s1, s2, ev2)
    de = int(p["rx_delta_e"][r])
    assert (c1["target"][0], c1["reverse"][0]) == (de, 0) and (c2["target"][0], c2["reverse"][0]) == (0, -de)
    acc = IN.episode(cfg, p, s, RO.ScriptActor(cfg, 0, [react, react]), 2, targets=[r])
    assert acc["I"][0] == 0 and acc["I_gross"][0] == de and acc["intake_all"][0] == 0 and acc["react_ok"][0] == 2


def test_intake_episode_summaries(world):
    cfg, p, s0 = world
    accs = [IN.episode(cfg, p, s0, IN.WaitActor(cfg), 5), IN.episode(cfg, p, s0, RO.RandomActor(cfg, 1), 5)]
    sm = IN.summarise(accs)
    assert sm["n_agent_episodes"] == 2 * int((np.asarray(s0["agent_alive"]) > 0).sum())
    assert accs[0]["react_tried"].sum() == 0 and accs[0]["I"].sum() == 0


def test_dataclass_spec_digest_is_stable():
    a, b = Q.ForkQuota(), Q.ForkQuota()
    assert a == b and DEFAULT_SPEC.digest() == dataclasses.replace(DEFAULT_SPEC).digest()
    assert DEFAULT_SPEC.digest() != dataclasses.replace(DEFAULT_SPEC, near_gate_rel=0.3).digest()


def test_supplied_actors_are_fork_sources_and_I_actors(world):
    from crucible6.learn import PopLearner, PopulationSpec, PPOHParams
    cfg, p, s0 = world
    PL = PopLearner(cfg, PopulationSpec("independent"), 0, hp=PPOHParams(hidden=16, conv_channels=4, vec_hidden=16),
                    predictive=True)
    tr = RO.run(cfg, p, s0, RO.LearnerActor(PL, PL.init(), 3), 10, "learner", "learner/ep0")
    assert tr.T == 10 and tr.obs["grid"].shape[0] == 11 and tr.actions.shape == (10, cfg.n_agents)
    quota = Q.ForkQuota(0, 0, 0, 0, other=(("learner", "random", 3),))
    wq = Q.world_queries(cfg, p, s0, "x", 1, quota=quota, sources=Q.Sources(random=False, lab=False),
                         extra_trajectories=[tr])
    assert len(wq.forks) == 3 and {f.source for f in wq.forks} == {"learner"} and wq.n_queries == 3 * 16
    acc = IN.episode(cfg, p, s0, RO.LearnerActor(PL, PL.init(), 4), 4)
    assert acc["ticks_alive"].sum() == 4 * int((np.asarray(s0["agent_alive"]) > 0).sum())


def test_lab_loads_the_regulators_the_candidates_read(world):
    from crucible6 import law
    cfg_t, p_t, _ = world
    assert RO.lab_regulators(cfg_t, p_t, identify.targets(cfg_t, p_t)[0]) == []          # thermal: heat reads only
    cfg = family_config("M4-regulatory")
    K = cfg.chemistry.n_species
    seen = 0
    for seed in dev_seeds("M4-regulatory", 2, tag="l2-n-test/v1"):
        p = gen.generate(cfg, seed)
        s0 = gen.initial_state(cfg, p, seed)
        r = identify.targets(cfg, p)[0]
        progs = [np.asarray(p["rx_cond"])[r]] + identify.alternatives(cfg, p, r, cfg.m4.ident_k)
        regs = RO.lab_regulators(cfg, p, r)
        assert regs == sorted({k for prog in progs for k, _ in law.reads(prog, K)})
        trs = RO.lab_trajectories(cfg, p, s0, r, 12, preheats=(0,), ramps=("none",))
        labels = [t.label for t in trs]
        for k in regs:
            mine = [t for t in trs if t.label.endswith(f"/reg{k}")]
            assert mine and all(int(t.states[0]["agent_carry"][0, k]) >= RO.REGULATOR_UNITS for t in mine)
            seen += 1
        assert sum(1 for lb in labels if "/reg" not in lb) == len(labels) // (1 + len(regs))
    assert seen > 0
