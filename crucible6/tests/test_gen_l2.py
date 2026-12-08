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
* D6-78 (design novel-param): shuffle candidates avoid only the held-out NOVEL-PARAM test region (parts recorded and
  recomputed); sealed NOVEL-PARAM worlds need no shuffle readiness;
* unvalidated L2 families (conditions reading more than heat) refuse to build without the development flag; the
  registration-time builder (scripts/l2_pools.py) builds, resumes, refuses changed requests, seals with 0700 / 0600
  and writes SHA256SUMS last;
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


def test_unvalidated_l2_families_refuse_without_the_development_flag():
    """D6-76: the witness and the checker only heat, so an L2 configuration whose conditions read more than heat
    (M4-regulatory-L2: regulator species) refuses to build unless development=True is passed explicitly."""
    from crucible6.gen.l2.pools import build_pool
    with pytest.raises(F.UnvalidatedFamily):
        l2.family_config_l2("M4-regulatory-L2")
    reg = l2.family_config_l2("M4-regulatory-L2", development=True)
    assert F.heat_only(CFG) and not F.heat_only(reg)
    p = gen.generate(reg, 7)
    s0 = gen.initial_state(reg, p, 7)
    with pytest.raises(F.UnvalidatedFamily):
        F.admit_l2(reg, p, s0)
    with pytest.raises(F.UnvalidatedFamily):
        l2.generate_admitted_l2(reg, 7, max_tries=1)
    with pytest.raises(F.UnvalidatedFamily):
        build_pool(reg, [7], workers=1)
    rep = F.admit_l2(reg, p, s0, development=True)                  # runs with the flag (development only)
    assert set(rep) >= {"admitted", "reasons"}
    with pytest.raises(F.UnvalidatedFamily):                        # a base-family config is guarded too
        F.admit_l2(family_config("M4-regulatory"), p, s0)


def test_registration_split_configurations_and_salts(tmp_path):
    """The builder uses the sealing authority's layout and split salts (evalx.l2.sealed, D6-79): train = SAME =
    shape A + exact A, NOVEL-PARAM = shape A + exact B; development runs may use the same layout under public salt
    ids. The builder mints no salt itself."""
    from crucible6.evalx.l2 import sealed
    from crucible6.gen import mechsplit as MS
    LP = _script("l2_pools")
    assert not hasattr(LP, "seal") and not hasattr(LP, "make_salts")

    def ms(cfg):
        return [(m.salt_id, m.part, m.level) for m in cfg.m4.mech_split]
    c = LP.split_configs("novel-param", public=True)
    assert ms(c["train"]) == [("public:l2:s1", "A", "shape"), ("public:l2:s2", "A", "exact")]
    assert c["SAME"] == c["train"]
    assert ms(c["NOVEL-PARAM"]) == [("public:l2:s1", "A", "shape"), ("public:l2:s2", "B", "exact")]
    assert ms(LP.split_configs("none")["train"]) == [] and LP.split_configs("none")["NOVEL-PARAM"] is None
    root = tmp_path / "sealed"
    with pytest.raises(LP.BuildError):
        LP.salt_files("novel-param", False, "exp1", root)                          # init_splits must come first
    sealed.init_splits("exp1", root)
    sh, ex = sealed.split_salt_ids("exp1")
    c = LP.split_configs("novel-param", experiment="exp1")
    assert c == sealed.split_configs(l2.family_config_l2("M4-thermal-L2"), "exp1")
    assert ms(c["train"]) == [(sh, "A", "shape"), (ex, "A", "exact")] and ms(c["NOVEL-PARAM"]) == [
        (sh, "A", "shape"), (ex, "B", "exact")]
    files = LP.salt_files("novel-param", False, "exp1", root)
    assert files == [str(sealed.experiment_dir("exp1", root) / sealed.SPLIT_SALTS_FILE)]
    assert len(MS.salt_of(sh)) == 32                                                 # registered (never printed)
    # the sealing authority's generator hook resolves to gen.l2 and records this package's source hash
    spec = "crucible6.gen.l2:generate_admitted_l2"
    assert sealed._generator(spec) is l2.generate_admitted_l2
    assert sealed.generator_hash(spec) == l2.l2_source_hash()


def test_registration_pool_builder_end_to_end_and_resumable(tmp_path):
    """scripts/l2_pools.py at tiny size (design "none", seeds overridden so that each world is admitted at the first
    try): training pool + shuffled pool, a resumed build, a refused changed request, SHA256SUMS written last and
    matching. (Sealed sets are minted by evalx.l2.sealed, D6-79.)"""
    import hashlib
    LP = _script("l2_pools")
    out = tmp_path / "out"
    seeds = list(ADMITTED[:2])
    quiet = lambda m: None                                            # noqa: E731
    r = LP.train(out, design="none", workers=1, seeds=seeds, log=quiet)
    assert r["built"] == 2 and r["resumed"] == 0 and r["shuffled_entries"] == 2 * (1 + F.SHUFFLE_K)

    def check_sums(d):
        files = {ln.split("  ")[1]: ln.split("  ")[0] for ln in (d / "SHA256SUMS").read_text().splitlines()}
        regular = {f.name for f in d.iterdir() if f.is_file() and f.name != "SHA256SUMS"}
        assert set(files) == regular
        for name, h in files.items():
            assert hashlib.sha256((d / name).read_bytes()).hexdigest() == h
            assert (d / name).stat().st_mtime_ns <= (d / "SHA256SUMS").stat().st_mtime_ns
    check_sums(out)
    man = json.loads((out / "train.json").read_text())
    assert man["l2_source_hash"] == l2.l2_source_hash() and man["seeds_requested"] == seeds
    for sm in man["summaries"]:
        assert {"rejection_counts", "gen_admit_reasons", "nondegenerate_l2_reading", "identifiability", "l2",
                "shuffle", "tries"} <= set(sm)
    shuf = json.loads((out / "shuffled.json").read_text())
    assert shuf["entries"] == 10 and sorted(map(tuple, shuf["entries_index"])) == [(i, j) for i in range(2)
                                                                                       for j in range(5)]
    before = np.load(out / "train.npz")
    before = {k: before[k] for k in before.files}
    w0 = (out / "train" / "worlds" / "00000.npz").stat().st_mtime_ns
    (out / "train" / "worlds" / "00001.json").unlink()                # an interrupted build
    r2 = LP.train(out, design="none", workers=1, seeds=seeds, log=quiet)
    assert r2["resumed"] == 1 and r2["built"] == 1
    assert (out / "train" / "worlds" / "00000.npz").stat().st_mtime_ns == w0
    after = np.load(out / "train.npz")
    assert set(after.files) == set(before) and all(np.array_equal(after[k], before[k]) for k in before)
    check_sums(out)
    with pytest.raises(LP.BuildError):
        LP.train(out, design="none", workers=1, seeds=seeds[::-1], log=quiet)   # another request: refused


def test_registration_builder_records_exhausted_walks(tmp_path):
    """A walk that exhausts max_tries is recorded (worlds/<i>.failed.json) while the other worlds are built; the
    pool is not assembled until every world exists."""
    LP = _script("l2_pools")
    with pytest.raises(LP.BuildError):
        LP.train(tmp_path, design="none", workers=1, seeds=[7, ADMITTED[0]], log=lambda m: None, max_tries=1)
    w = tmp_path / "train" / "worlds"
    assert (w / "00000.failed.json").is_file() and (w / "00001.json").is_file() and (w / "00001.npz").is_file()
    assert json.loads((w / "00000.failed.json").read_text())["max_tries"] == 1
    assert not (tmp_path / "train.npz").exists() and not (tmp_path / "SHA256SUMS").exists()


# D6-78: development worlds of the novel-param design (public salts) admitted at the first try
NP_TRAIN_SEED = 465885706
NP_TEST_SEED = 1883309605


def test_shuffle_rule_per_split():
    """D6-78 via gen.l2.shuffle_rule (what the builder and evalx.l2.sealed.mint pass per split): train and SAME
    require readiness with the held-out NOVEL-PARAM region; NOVEL-PARAM does not; unsplit keeps the D6-72 rule."""
    LP = _script("l2_pools")
    c = LP.split_configs("novel-param", public=True)
    held = tuple(c["NOVEL-PARAM"].m4.mech_split)
    assert l2.held_out_region(c["train"]) == held
    for sp in ("train", "SAME"):
        assert l2.shuffle_rule(c[sp], sp) == {"held_out": held, "require_shuffle": True}
    assert l2.shuffle_rule(c["NOVEL-PARAM"], "NOVEL-PARAM") == {"held_out": None, "require_shuffle": False}
    assert l2.shuffle_rule(CFG, "train") == {"held_out": None, "require_shuffle": True}
    pol = LP.shuffle_policy(c, "train")
    assert pol["require_shuffle"] and [tuple(sorted(d.items())) for d in pol["held_out"]] == [
        tuple(sorted({"salt_id": m.salt_id, "part": m.part, "level": m.level}.items())) for m in held]
    with pytest.raises(ValueError):
        l2.shuffle_rule(CFG, "OOD")


@pytest.mark.skipif(NP_TRAIN_SEED is None, reason="set from the development measurement")
def test_novel_param_training_world_candidates_avoid_only_the_held_out_region():
    """D6-78 rule 1: on the novel-param design a shuffle candidate is rejected only if it lies in the held-out
    NOVEL-PARAM test region; the parts each kept candidate met are recorded and match a recomputation from the
    split definition (contract 4.2: part of sha256(salt || canonical form))."""
    from crucible6.gen import mechsplit as MS
    LP = _script("l2_pools")
    cfgs = LP.split_configs("novel-param", public=True)
    p, s0, rep, used = l2.generate_admitted_l2(cfgs["train"], NP_TRAIN_SEED, max_tries=1, split="train")
    progs = rep.pop("shuffle_programs")
    assert used == NP_TRAIN_SEED and rep["admitted"] and len(progs) == F.SHUFFLE_K
    r = rep["l2"]["target"]
    K = cfgs["train"].chemistry.n_species
    roles = law.roles_of(p, r, K)
    cands = rep["shuffle"]["candidates"]
    assert rep["shuffle"]["rule"] == "held_out_only" and len(cands) == len(progs)
    held = cfgs["NOVEL-PARAM"].m4.mech_split
    every = {(m.salt_id, m.level) for m in tuple(cfgs["train"].m4.mech_split) + tuple(held)}
    for prog, c in zip(progs, cands):
        parts = {f"{sid}/{lv}": MS.part_of(MS.salt_of(sid), law.canonical(np.asarray(prog), K, lv, roles))
                 for sid, lv in every}
        assert parts == c["parts"]
        assert not all(parts[f"{m.salt_id}/{m.level}"] == m.part for m in held)          # never held out
        assert c["in_training_parts"] == all(parts[f"{m.salt_id}/{m.level}"] == m.part
                                             for m in cfgs["train"].m4.mech_split)


@pytest.mark.skipif(NP_TEST_SEED is None, reason="set from the development measurement")
def test_novel_param_test_world_needs_no_shuffle_readiness():
    """D6-78 rule 2: sealed NOVEL-PARAM worlds are admitted without shuffle readiness (never served shuffled)."""
    LP = _script("l2_pools")
    cfg = LP.split_configs("novel-param", public=True)["NOVEL-PARAM"]
    p, s0, rep, used = l2.generate_admitted_l2(cfg, NP_TEST_SEED, max_tries=1, split="NOVEL-PARAM")
    assert used == NP_TEST_SEED and rep["admitted"] and rep["shuffle"] == {"required": False}
    assert rep.pop("shuffle_programs") == []
    from crucible6.gen import mechsplit as MS
    assert not MS.violations(cfg, p)                                                    # the world is in its parts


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
