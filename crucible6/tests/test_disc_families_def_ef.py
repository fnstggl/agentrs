"""Discovery world families E (compositional mechanisms) and F (endogenous opportunities) (WS-FAM): matched variant
worlds, admission predicates (closure, privileged chain from state0, construction and step-skipping controls,
ablations), the evaluator-side opportunity graph and its trace, isolation, detector equivalence and ref == jaxb on
3-law and v2 chain worlds. Development seeds only."""
from __future__ import annotations

import numpy as np
import pytest

from crucible6 import ref, schema
from crucible6.gen import disc
from crucible6.gen.disc import chains as CH
from crucible6.gen.disc import common as C
from crucible6.gen.disc import controllers as CT
from crucible6.gen.disc.detect import detect, jax_detector, new_mem
from crucible6.gen.disc.family_a import closed_without_agents

E_TYPES = ["E-catmix", "E-heatmix", "E-ignheat"]
F_FAMS = ["F-chain3", "F-hearth", "F-vessel"]
_CACHE: dict = {}


def _world(fam, i=0, split="train"):
    key = (fam, i, split)
    if key not in _CACHE:
        _CACHE[key] = disc.generate(fam, disc.dev_seeds(fam, i + 1, split)[i], split)
    return _CACHE[key]


def test_catalogue_lists_families_e_and_f():
    names = {f["name"]: f for f in disc.list_families()}
    for t in E_TYPES:
        for v in ("", "/c1", "/c2", "/a1", "/a2"):
            assert names[t + v]["status"] == "built" and names[t + v]["letter"] == "E"
    for f in F_FAMS:
        assert names[f]["status"] == "built" and names[f]["letter"] == "F"
    assert names["F-vessel"]["profile"] == "v2k10r3" and names["F-chain3"]["profile"] == "v1r3"
    assert names["F-hearth"]["profile"] == "v1k10r4"
    assert disc.dev_seeds("E-catmix/c2", 5) == disc.dev_seeds("E-catmix", 5)    # variants are matched by seed


@pytest.mark.parametrize("fam", E_TYPES)
def test_e_variants_are_matched_and_admitted(fam):
    w = _world(fam)
    vs = {v: _world(f"{fam}/{v}") for v in ("c1", "c2", "a1", "a2")}
    for v, x in vs.items():
        assert x.seed_used == w.seed_used, v
        for k in ("species_comp", "species_mu", "species_mass", "species_cond", "species_mobility"):
            assert np.array_equal(x.params[k], w.params[k]), (v, k)
        assert np.array_equal(x.state0["cell_terrain"], w.state0["cell_terrain"])
        assert np.array_equal(x.state0["agent_pos"], w.state0["agent_pos"])
    assert int(np.asarray(w.params["rx_reactants"]).shape[0]) == 2
    assert vs["a2"].world_hash() == vs["c1"].world_hash()                       # a2 (law 1 removed) == c1
    cfg = w.cfg
    rec = w.record
    assert closed_without_agents(cfg, w.params, w.state0, rec, cfg.horizon)
    assert any(CT.privileged(cfg, w.params, w.state0, rec, j)["success"] for j in range(cfg.n_agents))
    for j in range(cfg.n_agents):
        assert not CT.privileged(cfg, w.params, w.state0, rec, j, control=True)["any_trigger"]
    for pl in rec["controls"].get("skip_step", []):
        assert not any(CT.privileged(cfg, w.params, w.state0, dict(rec, plan=pl), j)["any_trigger"]
                       for j in range(cfg.n_agents))
    for v in ("c1", "c2"):                                    # each component is discoverable alone
        x = vs[v]
        assert any(CT.privileged(x.cfg, x.params, x.state0, x.record, j)["success"] for j in range(cfg.n_agents)), v
    a1 = vs["a1"]                                            # ablation: the composite outcome is impossible
    assert not any(CT.privileged(a1.cfg, a1.params, a1.state0, a1.record, j)["any_trigger"] for j in range(cfg.n_agents))
    if fam != "E-ignheat":
        I = int(rec["roles"]["I"])
        assert int(np.asarray(w.state0["cell_matter"])[:, :, I].sum()) == 0      # no deposit holds the intermediate
        assert int(np.asarray(vs["c2"].state0["cell_matter"])[:, :, I].sum()) > 0
        assert int(np.asarray(a1.state0["cell_matter"])[:, :, I].sum()) == 0


@pytest.mark.parametrize("fam", ["E-catmix", "E-heatmix"])
def test_matched_variants_differ_only_after_law1(fam):
    """The composite and its component c1 (law 1 removed) give bit-identical learner observations under the same
    actions until law 1 manifests in the composite."""
    w, c1 = _world(fam), _world(f"{fam}/c1")
    assert w.world_hash() != c1.world_hash()
    run = CT.Run(w.cfg, w.params, w.state0, w.record, w.record["feasibility"]["best"]["slot"])
    CT.run_plan(run, [tuple(x) for x in w.record["plan"]])
    sa, sb = w.state0, c1.state0
    n = 0
    for acts in run.actions_log:
        sa, ea = ref.step(w.cfg, w.params, sa, acts)
        sb, eb = ref.step(c1.cfg, c1.params, sb, acts)
        if int(np.asarray(ea["rx_cell_count"])[1]) > 0:
            break
        oa, ob = CT.learner_obs(w.cfg, w.params, sa), CT.learner_obs(c1.cfg, c1.params, sb)
        assert np.array_equal(oa["grid"], ob["grid"]) and np.array_equal(oa["vec"], ob["vec"])
        n += 1
    assert n >= 5


@pytest.mark.parametrize("fam", F_FAMS)
def test_f_admission_and_opportunity_trace(fam):
    w = _world(fam)
    cfg, p, s0, rec = w.cfg, w.params, w.state0, w.record
    g = rec["opportunity_graph"]
    assert closed_without_agents(cfg, p, s0, rec, cfg.horizon)
    kinds = {n["id"]: n["kind"] for n in g["nodes"]}
    if fam == "F-chain3":
        assert set(kinds.values()) == {"law"} and len(g["nodes"]) == 3
    else:
        assert "invention" in kinds.values()
        assert rec["functional_check"]["verdict"] == "functional"
    assert rec["passive_check"]["ok"] and not rec["passive_check"]["sitter_primary"]       # D4
    deepest_r = int(rec["detector"]["reaction"])
    assert not [n for n in g["nodes"] if n["kind"] == "law" and n["reaction"] == deepest_r][0]["accessible_at_start"]
    for pl in rec["controls"]["skip_step"]:
        assert not any(CT.privileged(cfg, p, s0, dict(rec, plan=pl), j)["any_trigger"] for j in range(cfg.n_agents))
    run = CT.Run(cfg, p, s0, rec, rec["feasibility"]["best"]["slot"])
    states, events = [run.s], []
    orig = run.step

    def step(a):
        d = orig(a)
        states.append(run.s)
        events.append(run.last[2])
        return d
    run.step = step
    CT.run_plan(run, [tuple(x) for x in rec["plan"]])
    assert run.first is not None
    tr = CH.trace_opportunities(cfg, p, rec, states, events)
    assert tr["order_respects_edges"]
    assert tr["ever_accessible"] > tr["accessible_at_start"] and tr["opened"] >= 1   # the agent's changes opened laws
    if fam == "F-hearth":                    # the opened law's product comes from the process only (not the bed)
        assert rec["roles"]["I"] not in rec["roles"]["Q"]
    if fam != "F-chain3":                    # the embodied REACT route to the opened law is closed (pre-empted)
        assert g["embodied_bypass"]["closed"] and rec["embodied_route"]["check"]["ok"]
        assert g["embodied_bypass"]["node"] in kinds
    pre = [n for n in g["nodes"] if n.get("role", "").startswith("pre-empting")]
    assert tr["manifested"] == len(g["nodes"]) - len(pre)        # the pre-empting law needs an agent REACT on X
    for a, b, _ in g["edges"]:
        ta, tb = tr["nodes"][a]["manifested_first_tick"], tr["nodes"][b]["manifested_first_tick"]
        assert ta is not None and tb is not None and ta <= tb, (a, b)
    # the deepest law was NOT accessible at the start (its preconditions were absent)
    deepest = [n for n in g["nodes"] if n["kind"] == "law" and n["reaction"] == rec["detector"]["reaction"]][0]
    assert not deepest["accessible_at_start"] and tr["nodes"][deepest["id"]]["accessible_first_tick"] > 0


def _trajectory(w, tail=30, seed=0):
    rng = np.random.default_rng(seed)
    run = CT.Run(w.cfg, w.params, w.state0, w.record, w.record["feasibility"]["best"]["slot"])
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


@pytest.mark.parametrize("fam", ["F-chain3", "F-vessel", "E-catmix"])
def test_reference_equals_jaxb_and_detectors(fam):
    import jax
    import jax.numpy as jnp
    from crucible6 import jaxb
    from crucible6.jaxb.layout import pad_params
    w = _world(fam)
    traj = _trajectory(w, seed=2)
    pj = jaxb.params_to_jax(w.cfg, w.params)
    s = jaxb.state_to_jax(w.cfg, w.state0)
    pb = {k: jnp.asarray(v)[None] for k, v in pad_params(w.cfg, w.params).items()}
    f = jax.jit(jax_detector(w.cfg, w.record))
    mem = new_mem(w.cfg)
    cum = jnp.zeros((1, w.cfg.n_agents), jnp.int64)
    n_trig = 0
    for prev, nxt, ev in traj:
        s, evj = jaxb.step(w.cfg, pj, s, np.asarray(nxt["agent_last_action"]) * np.asarray(prev["agent_alive"]))
        for k in nxt:
            assert np.array_equal(np.asarray(s[k]), nxt[k]), (fam, k)
        d = detect(w.cfg, w.params, w.record, prev, nxt, ev, mem)
        tr, ob, cum, st = f(pb, {k: jnp.asarray(v)[None] for k, v in prev.items()},
                            {k: jnp.asarray(v)[None] for k, v in nxt.items()},
                            {k: jnp.asarray(v)[None] for k, v in ev.items()}, cum)
        assert bool(tr[0]) == d["trigger"] and bool(ob[0]) == d["observed"]
        n_trig += int(d["trigger"])
    assert n_trig >= 1


def test_chain_enumeration_respects_closure():
    cfg = C.disc_config("v1r3")
    n = 0
    for s in range(120):
        chem = C.base_chemistry(cfg, s)
        for steps, dep, inter in CH.enumerate_chains(chem, (None, None, None), 16):
            n += 1
            for i, I in enumerate(inter):
                assert I not in dep
                assert str(I) in steps[i + 1]["units"]
                assert all(I not in st["P"] for j, st in enumerate(steps) if j != i)
    assert n > 0


def test_e_and_f_calibration_events_run():
    from crucible6.discovery import calibration as CAL
    from crucible6.gen.disc import calib_def as CD
    pool, recs = disc.build_pool("F-chain3", 2, "train")
    ro = CAL.event_rollouts(pool.cfg, pool, CD.events_ef(pool.cfg, recs[0]), "uniform", 3e3, 16, 1)
    s = CD.summarise(ro, sorted(ro["first"]))
    assert {"law0", "law1", "law2", "primary", "primary_observed"} <= set(s)
    w = _world("F-chain3")
    sn, ok = CD._staged_ef(w)
    assert ok and list(sn)[:3] == ["start", "after_law0", "after_law1"]


@pytest.mark.parametrize("fam", ["F-hearth", "F-vessel"])
def test_embodied_route_is_preempted(fam):
    """REACT on carried X applies the pre-empting law, never the law the invention opens: the opened law's product
    exists only where the invention runs it in a cell (lead ruling (c), R1 round 2)."""
    w = _world(fam)
    cfg, p, rec = w.cfg, w.params, w.record
    opened = int(rec["artifact"]["outcome"]["reaction"])
    pre = int(rec["embodied_route"]["preempted_by"])
    assert pre < opened and rec["laws"][pre]["role"] == "embodied_preemption"
    assert int(np.asarray(p["rx_activation"])[pre]) == C.INERT_ACTIVATION       # never fires in cells
    X = int(rec["roles"]["X"])
    s = {k: np.array(v, copy=True) for k, v in w.state0.items()}
    s["agent_carry"][0] = 0
    s["agent_carry"][0, X] = int(np.asarray(p["rx_reactants"])[opened][X])
    acts = np.zeros(cfg.n_agents, np.int32)
    acts[0] = schema.a_react(cfg)
    s1, ev = ref.step(cfg, p, s, acts)
    assert int(np.asarray(ev["rx_agent_count"])[pre]) == 1 and int(np.asarray(ev["rx_agent_count"])[opened]) == 0
    I = int(rec["roles"]["I"])
    assert int(s1["agent_carry"][0, I]) == 0
    assert cfg.chemistry.n_species == 10 and cfg.chemistry.n_reactions == len(rec["laws"])


def test_d4_recorded_in_e_composites_not_variants():
    w = _world("E-catmix")
    assert w.record["passive_check"]["ok"]
    assert "passive_check" not in _world("E-catmix/c1").record
