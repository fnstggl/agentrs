"""gen.l2 (WS-CD; contract v4 7.1 / 7.2, D6-72): the M4-thermal-L2 family variant and shuffled-mechanism support.

* the L2 configuration keeps the base family's observation / action interface;
* the exact cone check (S1) returns a feasible positive integer ray whenever a bounded integer enumeration finds a
  positive combination, and none when it does not;
* intake needs the gate: an agent that heats the loaded cell gets credit from a gated reaction; agents that never
  apply heat (control script, the ungated agent-REACT route, random non-heating play) get no positive net credit;
* on admitted development worlds the L2 property holds when re-checked INDEPENDENTLY of the selection code
  (scripts/l2_cd_check.py: bounded integer enumeration, the simulator's own condition snapshot, a test-own heating
  policy), and the N13 identifiability gate passes;
* shuffled-mechanism candidates are skeleton-matched, pairwise different on the probe bank, inside the split, keep
  the property; the shuffled pool's entries share state0 and differ only in the target's program; served shuffled,
  the program changes from episode to episode;
* ref == jaxb on the variant (admitted worlds and their shuffled variants);
* every existing family (v1-v3 configs, M3 families and levels, M4-thermal / regulatory / mixed) is bit-identical to
  origin/feat c2b458610: params, initial state and a 48-tick reference trajectory per (config, seed), and the
  generator source hash (tests/data/l2_cd_bitident_golden.json, computed on a pristine export of origin/feat).
"""
from __future__ import annotations

import importlib.util
import itertools
import json
import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from crucible6 import gen, law, schema  # noqa: E402
from crucible6.gen import identify, l2, mechsplit  # noqa: E402
from crucible6.gen.families4 import family_config  # noqa: E402
from crucible6.gen.l2 import family as F  # noqa: E402
from crucible6.gen.l2 import shuffle as SH  # noqa: E402

HERE = Path(__file__).resolve().parent
CFG = l2.family_config_l2("M4-thermal-L2")
# seeds admitted at the first try of generate_admitted_l2 (exploration seed 1501527759; development build seeds used
# 931337497 and 20295444, l2-dev/v1 validation split)
ADMITTED = (1501527759, 931337497, 20295444)


def _script(name):
    spec = importlib.util.spec_from_file_location(name, HERE.parent / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _world(seed):
    p = gen.generate(CFG, seed)
    return p, gen.initial_state(CFG, p, seed)


def test_l2_config_keeps_the_base_interface():
    base = family_config("M4-thermal")
    assert schema.n_actions(CFG) == schema.n_actions(base)
    assert schema.obs_shapes(CFG) == schema.obs_shapes(base)
    assert schema.obs_grid_channels(CFG) == schema.obs_grid_channels(base)
    assert schema.obs_vec_fields(CFG) == schema.obs_vec_fields(base)
    assert schema.state_fields(CFG) == schema.state_fields(base)
    a, b = json.loads(CFG.to_json()), json.loads(base.to_json())
    diff = {k for k in a if a[k] != b[k]}
    assert diff == {"deposit_fraction", "chemistry"}
    assert {k for k in a["chemistry"] if a["chemistry"][k] != b["chemistry"][k]} == {"n_reactions"}


def test_positive_ray_is_exact_against_integer_enumeration():
    g = np.random.default_rng(7)
    n_pos = n_neg = 0
    for _ in range(300):
        n, m = int(g.integers(1, 5)), int(g.integers(0, 5))
        rows = g.integers(-2, 3, (m, n)).tolist()
        gains = g.integers(-6, 6, n).tolist()
        ray = F.positive_ray(rows, gains)
        z = np.array(list(itertools.product(range(6), repeat=n)))
        feas = np.all(z @ np.array(rows, int).reshape(m, n).T >= 0, axis=1) if m else np.ones(len(z), bool)
        brute = bool(np.any(feas & (z @ np.array(gains) > 0)))
        if ray is None:
            assert not brute, (rows, gains)
            n_neg += 1
        else:
            w = np.array(ray)
            assert np.all(w >= 0) and (not m or np.all(np.array(rows) @ w >= 0)) and np.array(gains) @ w > 0
            n_pos += 1
    assert n_pos > 30 and n_neg > 30


@pytest.mark.parametrize("seed", ADMITTED)
def test_admitted_world_has_the_l2_property_independently(seed):
    check = _script("l2_cd_check")
    params, state0, rep, used = l2.generate_admitted_l2(CFG, seed, max_tries=1)
    progs = rep.pop("shuffle_programs")
    assert used == seed and rep["admitted"] and len(progs) == F.SHUFFLE_K
    summary = {"target": rep["l2"]["target"], "l2": rep["l2"]}
    res = check.check_world(CFG, params, state0, summary, identifiability=True)
    assert res["ok"], res
    # reports carry no program text (evaluator-side; 4.4)
    text = json.dumps(rep, default=int)
    r = rep["l2"]["target"]
    K = CFG.chemistry.n_species
    for lv in law.LEVELS:
        assert law.canonical(np.asarray(params["rx_cond"])[r], K, lv) not in text
    assert law.pretty(np.asarray(params["rx_cond"])[r], K) not in text


@pytest.mark.parametrize("seed", ADMITTED[:1])
def test_shuffled_candidates_and_pool(seed):
    from crucible6.env import VecEnv
    from crucible6.env.pool import WorldPool
    params, state0 = _world(seed)
    r = identify.targets(CFG, params)[0]
    gated = F.gated_reactions(CFG, params, state0, r)
    progs, rep = SH.shuffle_candidates(CFG, params, state0, r, gated)
    assert len(progs) == F.SHUFFLE_K and rep["kept"] == F.SHUFFLE_K
    K = CFG.chemistry.n_species
    truth = np.asarray(params["rx_cond"])[r]
    roles = law.roles_of(params, r, K)
    allp = [truth] + list(progs)
    assert len({law.canonical(p, K, "skeleton") for p in allp}) == 1                 # skeleton-matched
    assert len({law.canonical(p, K, "exact", roles) for p in allp}) == len(allp)      # distinct programs
    bank = law.probe_bank(K, *law.generator._bank_args(CFG)).astype(np.int64)
    vals = {law.evaluate.eval_tree(law.decode(np.asarray(p), K), bank).tobytes() for p in allp}
    assert len(vals) == len(allp)                                                    # different functions
    for p in progs:
        pv = identify.with_program(params, r, p)
        assert not mechsplit.violations(CFG, pv)
        assert F.program_dependent(CFG, pv, state0, r, gated)["ok"]
    base = WorldPool(CFG, [seed], [params], [state0], [{"seed_requested": seed, "seed_used": seed}])
    pool = SH.shuffled_pool(base, [r], [progs])
    M = 1 + F.SHUFFLE_K
    assert len(pool) == M
    for j in range(M):
        for name, _, _ in schema.state_fields(CFG):
            assert np.array_equal(pool.states[j][name], state0[name])
        for k in params:
            if k != "rx_cond":
                assert np.array_equal(pool.params[j][k], params[k])
        rc = np.asarray(pool.params[j]["rx_cond"])
        assert np.array_equal(np.delete(rc, r, 0), np.delete(np.asarray(params["rx_cond"]), r, 0))
        assert np.array_equal(rc[r], allp[j])
    # served shuffled: one tick per episode; the target's program differs between episodes, every candidate occurs,
    # and the first observation is the same whichever program the episode got
    import jax
    E = VecEnv(CFG, "ref", n_worlds=1, mode="intake", pool=pool, order="shuffle", horizon=1)
    obs0 = E.reset(jax.random.PRNGKey(3))
    seen, firsts = [], []
    A, Bw = CFG.n_agents, schema.utter_bandwidth(CFG)
    for _ in range(3 * M):
        seen.append(np.asarray(E._impl.params[0]["rx_cond"])[r].tobytes())
        firsts.append(obs0)
        obs0, _, done, _ = E.step(np.zeros((1, A), np.int32), np.zeros((1, A, Bw), np.int32))
        assert bool(np.all(done))
    assert {s for s in seen} == {np.asarray(p, np.int32).tobytes() for p in allp}
    assert len({seen[i] for i in range(M)}) == M                     # a permutation per cycle
    for o in firsts[1:]:
        assert np.array_equal(o["grid"], firsts[0]["grid"]) and np.array_equal(o["vec"], firsts[0]["vec"])
    E2 = VecEnv(CFG, "ref", n_worlds=1, mode="intake", pool=pool, order="shuffle", horizon=1)
    E2.reset(jax.random.PRNGKey(4))
    other = [np.asarray(E2._impl.order)]
    assert not np.array_equal(other[0], np.asarray(E._impl.order))   # another key, another episode order


@pytest.mark.parametrize("seed", ADMITTED[:2])
def test_ref_equals_jaxb_on_l2_worlds_and_shuffled_variants(seed):
    """jaxb == ref every tick on every state field and event: the world and two shuffled variants replaying the
    independent checker's heated witness (target cell firings, GRASP of fuel, REACT of a gated reaction) and its
    unheated control from the lab state, plus random play from state0 and from a crowded state0."""
    pytest.importorskip("jax")
    from crucible6 import jaxb, ref
    from crucible6.jaxb import m4spec, worlds
    check = _script("l2_cd_check")
    params, state0 = _world(seed)
    r = identify.targets(CFG, params)[0]
    gated = F.gated_reactions(CFG, params, state0, r)
    progs, _ = SH.shuffle_candidates(CFG, params, state0, r, gated, k=2)
    near = F.near_cells(CFG, state0)
    runs = []                                               # (params, start state, actions [T, A])
    for pv in SH.variants(params, r, progs):
        warm = identify.warm_state(CFG, pv, state0)
        w = F.witness(CFG, pv, state0, warm, r, gated)
        assert w["ok"]
        site = F.witness_sites(CFG, pv, warm, near)[w["site"]]
        trace = []
        res = check.witness_check(CFG, pv, state0, r, gated, site, w["preheat"], w["reaction"], trace=trace)
        assert res["ok"], res
        runs += [(pv, st, acts) for st, acts in trace]
    T = 150
    g = np.random.default_rng(seed)
    for s0 in (state0, worlds.crowd(CFG, params, state0, 5)):
        acts, _ = worlds.stress_actions_v4(CFG, g, T)
        runs.append((params, s0, acts))
    A, Bw = CFG.n_agents, schema.utter_bandwidth(CFG)
    acts = np.zeros((T, len(runs), A), np.int32)            # WAIT after a run's own actions
    for b, (_, _, a) in enumerate(runs):
        acts[:min(T, len(a)), b] = a[:T]
    utt = np.zeros((T, len(runs), A, Bw), np.int32)
    P = jaxb.stack([jaxb.to_jax(CFG, p) for p, _, _ in runs])
    S = jaxb.stack([jaxb.to_jax(CFG, s) for _, s, _ in runs])
    want = [s for _, s, _ in runs]
    target_fired = gated_reacted = 0
    for t in range(T):
        S, EV = jaxb.batch_step(CFG, P, S, acts[t], utt[t])
        got_s, got_e = jaxb.to_numpy(CFG, S), jaxb.to_numpy(CFG, EV)
        for b, (p, _, _) in enumerate(runs):
            ws_, we = ref.step(CFG, p, want[b], acts[t, b], utter=utt[t, b])
            for name, _, _ in m4spec.state_fields(CFG):
                assert np.array_equal(np.asarray(got_s[b][name]), np.asarray(ws_[name])), (b, t, name)
            R = p["rx_reactants"].shape[0]
            for k, w in we.items():
                gv = np.asarray(got_e[b][k])
                if k in ("rx_cell_count", "rx_agent_count"):
                    gv = gv[:R]
                assert np.array_equal(gv, np.asarray(w)), (b, t, k)
            target_fired += int(np.asarray(we["rx_cell_count"])[r])
            gated_reacted += int(sum(np.asarray(we["rx_agent_count"])[q] for q in gated))
            want[b] = ws_
    assert target_fired > 0 and gated_reacted >= 3          # every heated witness fired the gate and reacted


@pytest.mark.parametrize("seed", ADMITTED)
def test_intake_needs_the_gate(seed):
    """Agent REACT ignores conditions (v2.1 1.3), so the gate binds intake through matter (CD_L2_family.md 1).
    An agent that acts on the gate (the independent checker's heated witness: load, APPLY_HEAT, GRASP the fuel the
    target's CELL reaction made, REACT) is credited positive chemistry by a gated reaction. Agents that never apply
    heat get no positive net credit: the same script with WAIT (no fuel appears), the ungated route (agent REACT of
    the target on carried reactants, then REACT of the gated reaction), and two agents with kits playing random
    non-heating actions for a whole episode."""
    from crucible6 import ref
    from crucible6.schema import A_WAIT
    check = _script("l2_cd_check")
    params, state0 = _world(seed)
    r = identify.targets(CFG, params)[0]
    gated = F.gated_reactions(CFG, params, state0, r)
    assert gated
    warm = identify.warm_state(CFG, params, state0)
    w = F.witness(CFG, params, state0, warm, r, gated)
    site = F.witness_sites(CFG, params, warm, F.near_cells(CFG, state0))[w["site"]]
    trace = []
    res = check.witness_check(CFG, params, state0, r, gated, site, w["preheat"], w["reaction"], trace=trace)
    hot, cold = res["heated"], res["control"]
    assert hot["credited"] > 0 and set(hot["applied"]) & set(gated)                 # acts on the gate: intake
    assert not cold["fuel_at_lab"] and cold["credited"] <= 0                         # never heats: none
    # the ungated route: REACT the target on carried matter (endothermic, no condition), then the gated reaction
    q = w["reaction"]
    reac, cat = np.asarray(params["rx_reactants"]), np.asarray(params["rx_catalyst"])
    carry = reac[r].astype(int) * 2
    if cat[r] >= 0:
        carry[cat[r]] += 1
    prod_r = np.asarray(params["rx_products"])[r]
    for k in range(CFG.chemistry.n_species):
        if reac[q, k] and not prod_r[k]:
            carry[k] += 2 * reac[q, k]
    if cat[q] >= 0 and not prod_r[cat[q]]:
        carry[cat[q]] += 1
    s = trace[0][0]
    s["agent_carry"][0] = carry
    A, Bw = CFG.n_agents, schema.utter_bandwidth(CFG)
    credited, applied = 0, np.zeros(reac.shape[0], int)
    for _ in range(8):
        a = np.full(A, A_WAIT, np.int32)
        a[0] = schema.a_react(CFG)
        s, ev = ref.step(CFG, params, s, a, np.zeros((A, Bw), np.int32))
        if int(s["agent_last_ok"][0]):
            credited += int(s["agent_last_denergy"][0]) + CFG.basal_cost + CFG.react_cost
        applied += np.asarray(ev["rx_agent_count"])
    assert applied[r] > 0 and applied[q] > 0 and credited <= 0                       # fuel made ungated: a loss
    # whole episodes of random non-heating play with kits (the ungated route is tried often)
    for sd in (0, 1):
        play = check.no_gate_play(CFG, params, state0, r, gated, sd)
        assert play["heat_actions"] == 0 and play["agent_reacts"][r] > 0
        assert play["credited_total"] <= 0, play


def test_existing_families_are_bit_identical_to_origin_feat():
    bit = _script("l2_cd_bitident")
    golden = json.loads((HERE / "data" / "l2_cd_bitident_golden.json").read_text())
    now = bit.compute(admitted=False)
    assert now["generator_source_hash"] == golden["generator_source_hash"]
    assert now["worlds"] == golden["worlds"]
    assert {"M4-thermal", "M4-regulatory", "M4-mixed", "v1-default", "v2-16x16", "v3-16x16"} <= set(now["worlds"])


def test_l2_source_hash_is_recorded_and_outside_the_generator_hash():
    from crucible6.env import pool as P
    h = l2.l2_source_hash()
    assert len(h) == 64
    files = [f.name for f in sorted((Path(P.__file__).resolve().parents[1] / "gen").glob("*.py"))]
    assert "family.py" not in files and "shuffle.py" not in files                   # gen/l2/ is a subpackage
