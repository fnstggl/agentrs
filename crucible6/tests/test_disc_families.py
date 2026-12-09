"""Discovery world families (WS-FAM): determinism, isolation of hidden parameters, privileged feasibility, detector
equivalence (reference vs jax), and reproducibility of the calibration numbers. Development seeds only."""
from __future__ import annotations

import json

import numpy as np
import pytest

from crucible6 import ref, schema
from crucible6.env.public import WITHHELD, public_params
from crucible6.gen import disc
from crucible6.gen.disc import common as C
from crucible6.gen.disc import controllers as CT
from crucible6.gen.disc.detect import detect, jax_detector, new_mem

A_FAMS = ["A-intake", "A-thermal", "A-ignition", "A-mixing", "A-catalysis"]
C_FAMS = ["C-fuel-front", "C-fuel", "C-heat", "C-mixheat", "C-catmixheat"]
B_FAMS = ["B-mixheat", "B-catheat", "B-position"]


def _world(fam, i=0, split="train"):
    return disc.generate(fam, disc.dev_seeds(fam, i + 1, split)[i], split)


def test_catalogue_lists_built_and_design_families():
    names = {f["name"]: f for f in disc.list_families()}
    for f in A_FAMS + ["A-mixed"] + C_FAMS + B_FAMS:
        assert names[f]["status"] == "built"
    for f in [n for n, v in names.items() if v["letter"] in "DEF"]:     # built (D-F) or design-only placeholders
        assert names[f]["status"] == "built" or names[f]["status"].startswith("design only")
    assert {v["letter"] for v in names.values()} >= set("ABC")
    assert names["C-L2"]["generator"] == "crucible6.gen.l2"


@pytest.mark.parametrize("fam", A_FAMS + C_FAMS + B_FAMS)
def test_generation_is_deterministic(fam):
    a, b = _world(fam), _world(fam)
    assert a.seed_used == b.seed_used
    assert a.world_hash() == b.world_hash()
    assert a.record_hash() == b.record_hash()
    assert a.record["params_sha256"] == C.array_hash(a.params)
    assert a.record["state0_sha256"] == C.array_hash(a.state0)


def test_dev_seeds_deterministic_and_splits_disjoint():
    from crucible6.env.pool import assert_disjoint
    s = {sp: disc.dev_seeds("A-thermal", 64, sp) for sp in disc.SPLITS}
    assert s["train"] == disc.dev_seeds("A-thermal", 64, "train")
    assert all(x < 2 ** 31 for v in s.values() for x in v)          # development seeds: top bit clear
    assert_disjoint(*s.values())


def test_novel_split_uses_the_other_mechanism_region():
    for fam in ("A-thermal", "C-heat"):
        assert _world(fam, 0, "train").record["region"] == "A"
        assert _world(fam, 0, "test-novel").record["region"] == "B"
        assert C.region_of(_world(fam, 1, "test-novel").record["signature"]) == "B"


@pytest.mark.parametrize("fam", A_FAMS + C_FAMS + B_FAMS)
def test_params_and_state_are_schema_exact(fam):
    w = _world(fam)
    R = w.params["rx_reactants"].shape[0]
    assert list(w.params) == [n for n, _, _ in schema.param_fields(w.cfg, R, 0)]
    assert list(w.state0) == [n for n, _, _ in schema.state_fields(w.cfg)]
    for n, dt, sh in schema.state_fields(w.cfg):
        assert w.state0[n].dtype == np.dtype(dt) and w.state0[n].shape == tuple(sh)
    assert not set(public_params(w.params)) & set(WITHHELD)


def test_hidden_parameters_never_reach_observations():
    """Worlds that differ only in the hidden law give identical learner observations until a consequence of the law
    occurs (WAIT-only play: none occurs); the learner's observation function never receives hidden params."""
    from crucible6.discovery.calibration import alternatives
    for fam in ("A-thermal", "A-mixing", "A-catalysis", "C-heat"):
        w = _world(fam)
        alts = alternatives(w, 2) if fam.startswith("A") else []
        if fam.startswith("C"):
            q = {k: np.array(v, copy=True) for k, v in w.params.items()}
            q["rx_activation"][1] = int(q["rx_activation"][1]) + 3
            q["rx_delta_e"][:] = q["rx_delta_e"] + 1
            alts = [{"params": q}]
        assert alts
        for alt in alts:
            s1, s2 = w.state0, w.state0
            for t in range(40):
                o1 = CT.learner_obs(w.cfg, w.params, s1)
                o2 = CT.learner_obs(w.cfg, alt["params"], s2)
                assert np.array_equal(o1["grid"], o2["grid"]) and np.array_equal(o1["vec"], o2["vec"]), (fam, t)
                acts = np.zeros(w.cfg.n_agents, np.int32)
                s1, _ = ref.step(w.cfg, w.params, s1, acts)
                s2, _ = ref.step(w.cfg, alt["params"], s2, acts)
    from crucible6.env.observe import observe
    w = _world("A-intake")
    with pytest.raises(ValueError):
        observe(np, w.cfg, w.params, w.state0)                      # hidden params are refused outright


def test_pool_carries_no_mechanism_information():
    pool, recs = disc.build_pool("A-mixed", 12, "train")
    banned = {"record", "roles", "plan", "mtype", "family", "laws", "signature", "detector"}
    for s in pool.summaries:
        assert not banned & set(s), s
    man = json.dumps(pool.manifest(), default=str)
    for key in banned:
        assert f'"{key}"' not in man
    assert len({r["mtype"] for r in recs}) >= 4                      # the mixed family draws several types
    for p in pool.params:
        assert set(p) == {n for n, _, _ in schema.param_fields(pool.cfg, p["rx_reactants"].shape[0], 0)}


@pytest.mark.parametrize("fam", A_FAMS + C_FAMS + B_FAMS)
def test_privileged_controller_succeeds_and_control_does_not(fam):
    for i in range(2):
        w = _world(fam, i)
        res = [CT.privileged(w.cfg, w.params, w.state0, w.record, j) for j in range(w.cfg.n_agents)]
        assert any(r["success"] and r["label"] == CT.PRIVILEGED_LABEL for r in res), (fam, i)
        ctrl = [CT.privileged(w.cfg, w.params, w.state0, w.record, j, control=True) for j in range(w.cfg.n_agents)]
        assert not any(r["success"] for r in ctrl), (fam, i)


@pytest.mark.parametrize("fam", ["A-intake", "A-thermal", "A-mixing", "B-mixheat", "B-position", "C-heat"])
def test_observation_only_experimenter_finds_the_mechanism(fam):
    w = _world(fam)
    from crucible6.discovery.calibration import protocol_of
    proto = protocol_of(w.record) if not fam.startswith("C") else ("react", "heat", "mix")
    res = [CT.ObsExperimenter(w.cfg, w.params, w.state0, w.record, j, protocols=proto,
                              energy=w.cfg.agent_energy_cap, horizon=4 * w.cfg.horizon,
                              stop_on_first=not fam.startswith("C")).experiment() for j in range(w.cfg.n_agents)]
    assert all(r["label"] == CT.OBS_LABEL for r in res)
    if not fam.startswith("C"):
        assert any(r["confirmed"] for r in res)
        assert not any(r["false_positive"] for r in res)
    else:
        # one experiment kind at a time cannot burn fuel; the stage it reaches (fuel made) is perceived
        assert any("cell_firing" in c["manifestations"] or "agent_react" in c["manifestations"]
                   for r in res for c in r["claims"])


def test_chain_needs_the_gate():
    """Family C (L2 property): the ungated route (carry the precursor, REACT r*, REACT the fuel) nets <= 0."""
    for fam in ("C-heat", "C-mixheat"):
        for i in range(2):
            w = _world(fam, i)
            rec = w.record
            reac = {int(k): v for k, v in rec["laws"][1]["reactants"].items()}
            plan = [("grasp", k, n) for k, n in reac.items()] + [("react",), ("react",), ("react",)]
            run = CT.Run(w.cfg, w.params, w.state0, rec, rec["feasibility"]["best"]["slot"])
            CT.run_plan(run, plan)
            assert run.first is None, (fam, i)
            assert int(run.mem["cum"][run.slot]) <= 0


def _trajectory(w, slot, plan_ctrl=False, tail=40, seed=0):
    """A privileged run followed by random play: a list of (prev, next, events) with triggers in it."""
    rng = np.random.default_rng(seed)
    run = CT.Run(w.cfg, w.params, w.state0, w.record, slot)
    out = []
    orig = run.step

    def step(a):
        d = orig(a)
        out.append(run.last)
        return d
    run.step = step
    CT.run_plan(run, [tuple(x) for x in w.record["plan"]], control=plan_ctrl)
    nA = schema.n_actions(w.cfg)
    for _ in range(tail):
        if run.done():
            break
        run.step(int(rng.integers(nA)))
    return out


@pytest.mark.parametrize("fam", A_FAMS + C_FAMS)
def test_jax_detector_equals_reference_detector(fam):
    import jax
    import jax.numpy as jnp
    w = _world(fam)
    traj = _trajectory(w, w.record["feasibility"]["best"]["slot"])
    from crucible6.jaxb.layout import pad_params
    pj = {k: jnp.asarray(v)[None] for k, v in pad_params(w.cfg, w.params).items()}
    f = jax.jit(jax_detector(w.cfg, w.record))
    mem = new_mem(w.cfg)
    cum = jnp.zeros((1, w.cfg.n_agents), jnp.int64)
    n_trig = 0
    for prev, nxt, ev in traj:
        d = detect(w.cfg, w.params, w.record, prev, nxt, ev, mem)
        tr, ob, cum, st = f(pj, {k: jnp.asarray(v)[None] for k, v in prev.items()},
                            {k: jnp.asarray(v)[None] for k, v in nxt.items()},
                            {k: jnp.asarray(v)[None] for k, v in ev.items()}, cum)
        assert bool(tr[0]) == d["trigger"] and bool(ob[0]) == d["observed"] and bool(st[0]) == d["stage"]
        n_trig += int(d["trigger"])
    assert n_trig >= 1
    assert np.array_equal(np.asarray(cum[0]), mem["cum"]) or w.record["detector"]["kind"] != "chain_credit"


@pytest.mark.parametrize("fam", ["A-thermal", "C-mixheat"])
def test_reference_equals_jaxb_on_family_worlds(fam):
    from crucible6 import jaxb
    w = _world(fam)
    traj = _trajectory(w, w.record["feasibility"]["best"]["slot"], tail=30, seed=3)
    pj = jaxb.params_to_jax(w.cfg, w.params)
    s = jaxb.state_to_jax(w.cfg, w.state0)
    for prev, nxt, ev in traj:
        s, evj = jaxb.step(w.cfg, pj, s, np.asarray(nxt["agent_last_action"]) * np.asarray(prev["agent_alive"]))
        for k in nxt:
            assert np.array_equal(np.asarray(s[k]), nxt[k]), (fam, k)


def test_calibration_numbers_are_reproducible():
    from crucible6.discovery import calibration as CAL
    pool, recs = disc.build_pool("A-intake", 4, "train")
    a = CAL.discoverability(pool.cfg, pool, recs[0], "uniform", 2e4, n_slots=64, seed=5)
    b = CAL.discoverability(pool.cfg, pool, recs[0], "uniform", 2e4, n_slots=64, seed=5)
    assert json.dumps(a["summary"], sort_keys=True) == json.dumps(b["summary"], sort_keys=True)
    assert json.dumps(a["trigger"], sort_keys=True) == json.dumps(b["trigger"], sort_keys=True)
    w = _world("A-mixing")
    c1 = CAL.world_checks(w, identify=True)
    c2 = CAL.world_checks(w, identify=True)
    assert json.dumps(c1, sort_keys=True, default=str) == json.dumps(c2, sort_keys=True, default=str)
    assert c1["possible"] and c1["reachable"] and c1["control_clean"]


def test_statistics_helpers():
    from crucible6.discovery import calibration as CAL
    lo, hi = CAL.clopper_pearson(0, 100)
    assert lo == 0.0 and 0.03 < hi < 0.04
    assert CAL.p_within_analytic(0.0, 100, 1e6) == 0.0
    assert abs(CAL.p_within_analytic(0.01, 100, 1e4) - (1 - 0.99 ** 100)) < 1e-12
    L = np.full(1000, 100)
    first = np.where(np.arange(1000) % 10 == 0, 50, -1)
    p = CAL.p_within_renewal(L, first, 1000, 4000, 0)
    assert abs(p - (1 - 0.9 ** 10)) < 0.03


@pytest.mark.parametrize("fam", B_FAMS)
def test_multivariable_mechanisms_need_every_variable(fam):
    """Family B: each one-variable control plan (mix without heat, heat without the second species, the same
    heating at a cell that does not retain heat) leaves the mechanism silent; the full plan triggers it."""
    w = _world(fam)
    assert len(w.record["controls"]) >= 1 and len(w.record["variables"]) == 2
    for j in range(w.cfg.n_agents):
        for cp in w.record["controls"]:
            r2 = dict(w.record, plan=cp)
            assert not CT.privileged(w.cfg, w.params, w.state0, r2, j)["any_trigger"]
    assert any(CT.privileged(w.cfg, w.params, w.state0, w.record, j)["success"] for j in range(w.cfg.n_agents))


def test_observation_only_controller_reads_only_v5_fields():
    """The experimenter decodes its view from the v5 ObservationLayout fields (sensory_grid, internal_state,
    previous_action_success) of the packed observation (keys within LEARNER_BATCH_KEYS), takes action ids from
    env.capabilities.action_space, and the decoding is exact."""
    from crucible6.env.capabilities import action_space
    from crucible6.env.experience import LEARNER_BATCH_KEYS
    from crucible6.env.observation import ObservationLayout
    w = _world("A-mixing")
    ex = CT.ObsExperimenter(w.cfg, w.params, w.state0, w.record, 0)
    po = ex.packed_obs()
    assert set(po) <= LEARNER_BATCH_KEYS and set(po) == {"grid", "vec"}
    lay = ObservationLayout(w.cfg)
    assert lay.absent.keys() >= {"instrument_readings", "visible_artifact_state"}      # v1 profile
    v = ex.view()
    s = w.state0
    assert v.energy == int(s["agent_energy"][0])
    assert np.array_equal(v.carry, s["agent_carry"][0])
    y0, x0 = (int(t) for t in s["agent_pos"][0])
    dy, dx = schema.DIRS[int(s["agent_dir"][0])]
    fy, fx = y0 + dy, x0 + dx
    inb = 0 <= fy < w.cfg.height and 0 <= fx < w.cfg.width
    assert np.array_equal(v.matter[v.front()], s["cell_matter"][fy, fx] if inb else np.zeros(w.cfg.chemistry.n_species))
    assert bool(v.oob[v.front()]) == (not inb)
    sp = action_space(w.cfg)
    assert ex.ax.REACT == sp.ids_of("REACT")[0] and ex.ax.grasp(3) == sp.ids_of("GRASP")[3]
    assert ex.ax.release(2) == sp.ids_of("RELEASE")[2] and ex.ax.HEAT == sp.ids_of("APPLY_HEAT")[0]


def test_random_survival_reads_exactly_the_observed_energy():
    """random_survival reads the agent's own energy from the state; that number IS the internal_state energy entry
    of its v5 observation (energy / 1000, exact)."""
    from crucible6.env.observation import ObservationLayout
    w = _world("A-intake")
    lay = ObservationLayout(w.cfg)
    o5 = lay.split({k: np.asarray(v) for k, v in CT.learner_obs(w.cfg, w.params, w.state0).items()})
    idx = lay.fields["internal_state"].vec_names.index("energy")
    e = np.rint(np.asarray(o5.internal_state.vec)[:, idx].astype(np.float64) * 1000).astype(int)
    assert np.array_equal(e, w.state0["agent_energy"])


def test_family_pool_serves_vecenv_on_both_backends():
    """A family pool is an ordinary env.pool.WorldPool: VecEnv serves it (Phase 2 harness path) with the v5
    observation layout, and the two backends agree on a short random rollout."""
    from crucible6.env.vecenv import VecEnv
    pool, _ = disc.build_pool("A-mixed", 4, "train")
    rng = np.random.default_rng(0)
    acts = rng.integers(0, schema.n_actions(pool.cfg), size=(12, 4, pool.cfg.n_agents)).astype(np.int32)
    out = {}
    for be in ("jax", "ref"):
        E = VecEnv(pool.cfg, backend=be, n_worlds=4, mode="intake", pool=pool, order="sequential", horizon=64)
        import jax
        obs = E.reset(jax.random.PRNGKey(0))
        rs = []
        for t in range(12):
            obs, r, done, info = E.step(acts[t])
            rs.append(np.asarray(r))
        out[be] = (np.asarray(obs["grid"]), np.asarray(obs["vec"]), np.stack(rs))
        assert np.asarray(obs["grid"]).shape[-3:] == tuple(schema.obs_shapes(pool.cfg)["grid"])
    for a, b in zip(out["jax"], out["ref"]):
        assert np.allclose(a, b)
