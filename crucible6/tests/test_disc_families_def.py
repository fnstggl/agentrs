"""Discovery world family D (functional artifacts; WS-FAM): determinism, admission predicates (closed without
agents, privileged build-and-use from state0, construction and no-artifact controls, the D6-21 functional verdict),
isolation of hidden parameters, detector equivalence, ref == jaxb on family D worlds (v1 and v2 profiles), the
observation-only construction protocols and reproducible calibration numbers. Development seeds only."""
from __future__ import annotations

import json

import numpy as np
import pytest

from crucible6 import ref, schema
from crucible6.gen import disc
from crucible6.gen.disc import common as C
from crucible6.gen.disc import controllers as CT
from crucible6.gen.disc import family_d as D
from crucible6.gen.disc import functional as FN
from crucible6.gen.disc.detect import detect, jax_detector, new_mem

D_FAMS = ["D-hearth", "D-vessel"]
_CACHE: dict = {}


def _world(fam, i=0, split="train"):
    key = (fam, i, split)
    if key not in _CACHE:
        _CACHE[key] = disc.generate(fam, disc.dev_seeds(fam, i + 1, split)[i], split)
    return _CACHE[key]


def test_catalogue_lists_family_d_built():
    names = {f["name"]: f for f in disc.list_families()}
    assert names["D-hearth"]["status"] == "built" and names["D-hearth"]["profile"] == "v1"
    assert names["D-vessel"]["status"] == "built" and names["D-vessel"]["profile"] == "v2"
    assert "D-design" not in names
    assert disc.family_config("D-vessel").m2 is not None and disc.family_config("D-hearth").m2 is None
    # the v1 profile is unchanged (families A-C keep their configuration hash)
    assert disc.family_config("D-hearth").to_json() == C.disc_config("v1").to_json()


@pytest.mark.parametrize("fam", D_FAMS)
def test_generation_is_deterministic(fam):
    a = _world(fam)
    b = disc.generate(fam, disc.dev_seeds(fam, 1)[0])
    assert a.seed_used == b.seed_used and a.world_hash() == b.world_hash() and a.record_hash() == b.record_hash()
    assert a.record["params_sha256"] == C.array_hash(a.params)
    assert a.record["state0_sha256"] == C.array_hash(a.state0)


@pytest.mark.parametrize("fam", D_FAMS)
def test_admission_predicates_hold(fam):
    w = _world(fam)
    cfg, p, s0, rec = w.cfg, w.params, w.state0, w.record
    assert rec["schema"] == C.RECORD_SCHEMA and rec["family_letter"] == "D"
    from crucible6.gen.disc.family_a import closed_without_agents
    assert closed_without_agents(cfg, p, s0, rec, cfg.horizon)
    runs = [CT.privileged(cfg, p, s0, rec, j) for j in range(cfg.n_agents)]
    assert any(r["success"] for r in runs)
    for j in range(cfg.n_agents):
        assert not CT.privileged(cfg, p, s0, rec, j, control=True)["any_trigger"]
        for name, plans in rec["controls"].items():
            if name == "construction_replaced_by_wait":
                continue
            plans = plans if isinstance(plans[0][0], list) else [plans]
            for pl in plans:
                assert not CT.privileged(cfg, p, s0, dict(rec, plan=pl), j)["any_trigger"], name
    # no structure exists at the start (the generator never places structures)
    if "cell_bond" in s0:
        assert int(np.asarray(s0["cell_bond"]).sum()) == 0
    if rec["mtype"] == "hearth":                     # bed fuel and process deposits never share a cell
        m = np.asarray(s0["cell_matter"])
        assert not np.any((m[:, :, rec["roles"]["B"]] > 0) & (m[:, :, rec["roles"]["X"]] > 0))
        pr = rec["probes"]
        T = rec["hidden_parameters"]["process_threshold"]
        assert pr["direct_peak_two_agents_state0_energy"] + D.T_MARGIN <= T <= pr["bed_peak"] - D.T_MARGIN


@pytest.mark.parametrize("fam", D_FAMS)
def test_functional_verdict_and_its_controls(fam):
    w = _world(fam)
    cfg, p, s0, rec = w.cfg, w.params, w.state0, w.record
    fc = D.functional_check(cfg, p, s0, rec, rec["feasibility"]["best"]["slot"])
    assert fc["verdict"] == "functional" and fc["functional"] is True
    assert fc["null"]["ok"] and fc["invariants_ok"]
    assert fc["K"] == FN.K_PLACEBOS and all(pl["footprint_cells"] == fc["test"]["footprint_cells"]
                                            for pl in fc["placebos"])
    assert fc["test"]["delta"] > fc["placebo_max"] + fc["margin"]
    assert FN.compact(fc) == rec["functional_check"]               # recomputation reproduces the admission record
    assert rec["passive_check"]["ok"] and rec["passive_check"]["sitter_reached"] >= 1     # D4 (lead ruling (a))
    # a NEGATIVE control: the same test on loose matter that is not the artifact is not functional
    cp = D.construction_checkpoint(cfg, p, s0, rec, rec["feasibility"]["best"]["slot"])
    F = cp["footprint"]
    other = FN.loose_cells(cp["state"], F)[: int(F.sum())]
    G = np.zeros_like(F)
    for c in other:
        G[c] = True
    acts = np.zeros((FN.HORIZON, cfg.n_agents), np.int32)
    placed = {c: {int(k): int(cp["state"]["cell_matter"][c][k]) for k in np.flatnonzero(cp["state"]["cell_matter"][c])}
              for c in other}
    v = FN.verify(cfg, p, cp["state"], acts, G, int(rec["detector"]["reaction"]), mode="placed", placed=placed,
                  report_excise=False, exclude=[tuple(c) for c in np.argwhere(F)])
    assert v["verdict"] in ("not_functional", "unavailable")


def test_placed_excise_accounting_is_exact():
    """The species-selective removal books the removed atoms to ledger_atoms_out and their chemical energy to
    ledger_energy_out, exactly (the energy and atom identities hold across the removal)."""
    from crucible6.ref.invariants import total_atoms, total_energy
    w = _world("D-hearth")
    cp = D.construction_checkpoint(w.cfg, w.params, w.state0, w.record, w.record["feasibility"]["best"]["slot"])
    s0 = cp["state"]
    s1, sink = FN.placed_excise(w.params, s0, cp["placed"])
    e = lambda s: total_energy(w.params, s, w.cfg) + int(s["ledger_energy_out"]) - int(s["ledger_energy_in"])  # noqa
    a = lambda s: total_atoms(w.params, s) + np.asarray(s["ledger_atoms_out"]) - np.asarray(s["ledger_atoms_in"])  # noqa
    assert sink["matter_energy"] > 0 and sum(sink["matter_units"]) > 0
    assert e(s0) == e(s1)
    assert np.array_equal(a(s0), a(s1))
    B = w.record["roles"]["B"]
    cell = tuple(w.record["bed_cell"])
    assert int(s1["cell_matter"][cell][B]) == 0
    assert int(s1["cell_matter"][cell][w.record["roles"]["X"]]) == int(s0["cell_matter"][cell][w.record["roles"]["X"]])


@pytest.mark.parametrize("fam", D_FAMS)
def test_hidden_parameters_never_reach_observations(fam):
    """Worlds that differ only in a hidden law parameter give bit-identical learner observations under the same
    actions until the law's consequence occurs in one of them."""
    w = _world(fam)
    cfg, p, s0, rec = w.cfg, w.params, w.state0, w.record
    q = {k: np.array(v, copy=True) for k, v in p.items()}
    if rec["mtype"] == "hearth":
        q["rx_activation"][1] += 8
    else:
        q["rx_cond"][0] = D.vessel_condition(cfg, 3)
    run = CT.Run(cfg, p, s0, rec, rec["feasibility"]["best"]["slot"])
    CT.run_plan(run, [tuple(x) for x in rec["plan"]])
    sa, sb = s0, s0
    n_eq = 0
    for acts in run.actions_log:
        sa, ea = ref.step(cfg, p, sa, acts)
        sb, eb = ref.step(cfg, q, sb, acts)
        if int(np.asarray(ea["rx_cell_count"]).sum()) or int(np.asarray(eb["rx_cell_count"]).sum()):
            if int(np.asarray(ea["rx_cell_count"])[int(rec["detector"]["reaction"])]) != \
                    int(np.asarray(eb["rx_cell_count"])[int(rec["detector"]["reaction"])]):
                break
        oa, ob = CT.learner_obs(cfg, p, sa), CT.learner_obs(cfg, q, sb)
        assert np.array_equal(oa["grid"], ob["grid"]) and np.array_equal(oa["vec"], ob["vec"])
        n_eq += 1
    assert n_eq >= 10


def test_pool_carries_no_mechanism_information():
    pool, recs = disc.build_pool("D-vessel", 2, "train")
    man = json.dumps(pool.manifest(), sort_keys=True)
    for r in recs:
        for word in ("vessel", "hearth", "bond degree", "artifact"):
            assert word not in man
    assert all(set(s) == {"seed_requested", "seed_used", "tries"} for s in pool.summaries)


def _trajectory(w, slot, tail=30, seed=0):
    rng = np.random.default_rng(seed)
    run = CT.Run(w.cfg, w.params, w.state0, w.record, slot)
    out = []
    orig = run.step

    def step(a):
        d = orig(a)
        out.append(run.last)
        return d
    run.step = step
    CT.run_plan(run, [tuple(x) for x in w.record["plan"]])
    nA = schema.n_actions(w.cfg)
    for _ in range(tail):
        if run.done():
            break
        run.step(int(rng.integers(nA)))
    return out


@pytest.mark.parametrize("fam", D_FAMS)
def test_jax_detector_equals_reference_detector(fam):
    import jax
    import jax.numpy as jnp
    from crucible6.jaxb.layout import pad_params
    w = _world(fam)
    traj = _trajectory(w, w.record["feasibility"]["best"]["slot"])
    pj = {k: jnp.asarray(v)[None] for k, v in pad_params(w.cfg, w.params).items()}
    f = jax.jit(jax_detector(w.cfg, w.record))
    mem = new_mem(w.cfg)
    cum = jnp.zeros((1, w.cfg.n_agents), jnp.int64)
    n_trig = n_obs = 0
    for prev, nxt, ev in traj:
        d = detect(w.cfg, w.params, w.record, prev, nxt, ev, mem)
        tr, ob, cum, st = f(pj, {k: jnp.asarray(v)[None] for k, v in prev.items()},
                            {k: jnp.asarray(v)[None] for k, v in nxt.items()},
                            {k: jnp.asarray(v)[None] for k, v in ev.items()}, cum)
        assert bool(tr[0]) == d["trigger"] and bool(ob[0]) == d["observed"] and bool(st[0]) == d["stage"]
        n_trig += int(d["trigger"])
        n_obs += int(d["observed"])
    assert n_trig >= 1 and n_obs >= 1


@pytest.mark.parametrize("fam", D_FAMS)
def test_reference_equals_jaxb_on_family_d_worlds(fam):
    from crucible6 import jaxb
    w = _world(fam)
    traj = _trajectory(w, w.record["feasibility"]["best"]["slot"], tail=40, seed=3)
    pj = jaxb.params_to_jax(w.cfg, w.params)
    s = jaxb.state_to_jax(w.cfg, w.state0)
    for prev, nxt, ev in traj:
        s, evj = jaxb.step(w.cfg, pj, s, np.asarray(nxt["agent_last_action"]) * np.asarray(prev["agent_alive"]))
        for k in nxt:
            assert np.array_equal(np.asarray(s[k]), nxt[k]), (fam, k)


@pytest.mark.parametrize("fam,proto", [("D-hearth", ("bed",)), ("D-vessel", ("bond",))])
def test_observation_only_protocol_reveals_the_function(fam, proto):
    hits = 0
    for i in range(2):
        w = _world(fam, i)
        cfg = w.cfg
        for j in range(cfg.n_agents):
            r = CT.ObsExperimenter(cfg, w.params, w.state0, w.record, j, protocols=proto, energy=cfg.agent_energy_cap,
                                   horizon=4 * cfg.horizon).experiment()
            assert not r["false_positive"]
            hits += int(r["confirmed"])
    assert hits >= 1


def test_family_d_events_and_calibration_reproducible():
    from crucible6.discovery import calibration as CAL
    from crucible6.gen.disc import calib_def as CD
    pool, recs = disc.build_pool("D-hearth", 2, "train")
    worlds = [disc.generate("D-hearth", s) for s in pool.seeds]
    aux = CAL.stack_aux([CD.aux_d(w) for w in worlds])
    a = CAL.event_rollouts(pool.cfg, pool, CD.events_d(pool.cfg, recs[0]), "uniform", 4e3, 32, 5, aux=aux)
    b = CAL.event_rollouts(pool.cfg, pool, CD.events_d(pool.cfg, recs[0]), "uniform", 4e3, 32, 5, aux=aux)
    sa, sb = CD.summarise(a, CD.EVENTS_D["hearth"]), CD.summarise(b, CD.EVENTS_D["hearth"])
    assert json.dumps(sa, sort_keys=True) == json.dumps(sb, sort_keys=True)
    # from the privileged plan's lit stage the process manifests in most episodes (the bed works on its own)
    snaps, slot, ok = CD.staged_snapshots_d(worlds[0])
    assert ok and set(snaps) >= {"start", "kit", "built", "lit"}
    from crucible6.env.pool import WorldPool
    sub = WorldPool(pool.cfg, [worlds[0].seed_requested], [worlds[0].params], [snaps["lit"]], [{}])
    ro = CAL.event_rollouts(pool.cfg, sub, CD.events_d(pool.cfg, recs[0]), "uniform", 2e3, 16, 1,
                            aux=CAL.stack_aux([CD.aux_d(worlds[0])]))
    assert CD.summarise(ro, ("processed",))["processed"]["q"] > 0.5
