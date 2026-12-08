"""Independent check of the L2 property (WS-CD; docs/status/CD_L2_family.md) on admitted L2 worlds.

Nothing here calls the selection code's predicates (gen.l2.family.chemistry / ambient / witness / admit_l2). The
property is recomputed from params and state with other methods:

* S1 / chain: bounded INTEGER enumeration of process counts (agent REACT of every reaction, credited delta_e; cell
  firing of every reaction but the target, credited 0), counts 0..COUNT_MAX, with the non-free balance (free species
  recomputed from state0 and the sources): no positive total credited chemistry; and with the target's cell firing allowed, some positive
  combination exists. (The selection code uses an exact extreme-ray argument instead.)
* D1: the no-agent world stepped with crucible6.ref.step; the simulator's own condition snapshot
  (ref.conditions.snapshot) with the 5.4 activation and heat tests on every tick's state: the target never fires
  (events) and the open fraction over (non-ROCK cell, tick) is <= 0.10. Thermal programs only (they read heat, so
  the loaded kit does not change the condition), asserted.
* D2: a test-own policy (privileged peeks at the lab cell instead of MEASURE readings): from the recorded witness
  site, preheat, RELEASE the kit, then APPLY_HEAT until fuel is in the lab cell, GRASP it, REACT; the credit is
  computed from agent_last_denergy + basal_cost + react_cost and the applied reaction from the events. The same
  policy with WAIT instead of APPLY_HEAT makes no fuel at the lab cell.
* Identifiability (optional): crucible6.gen.identify.identifiable on the world, as gen.admit runs it.
* --no-gate-play: two agents with kits play random actions without APPLY_HEAT for a whole episode (2 seeds per
  world): the world's total net credited chemistry must not be positive (agent REACT ignores conditions, so the
  ungated route is agent REACT of the target on carried matter; S1 says it never pays).

    PYTHONPATH=src python scripts/l2_cd_check.py --run-dir DIR [--family M4-thermal-L2] [--identify]
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

COUNT_MAX = 3
OPEN_FRAC_MAX = 0.10


def _free(params, state0, cells=None):
    from crucible6.schema import TERRAIN_ROCK
    terrain = np.asarray(state0["cell_terrain"])
    K = np.asarray(state0["cell_matter"]).shape[-1]
    ok = terrain != TERRAIN_ROCK if cells is None else (cells & (terrain != TERRAIN_ROCK))
    have = np.zeros(K, bool)
    for y, x in zip(*np.nonzero(ok)):
        have |= np.asarray(state0["cell_matter"])[y, x] > 0
    for k, y, x in zip(params["src_species"], params["src_y"], params["src_x"]):
        if ok[int(y), int(x)]:
            have[int(k)] = True
    return have


def _region(state0):
    from crucible6.schema import TERRAIN_ROCK
    terrain = np.asarray(state0["cell_terrain"])
    H, W = terrain.shape
    reach = np.zeros((H, W), bool)
    frontier = [tuple(int(v) for v in p) for p in np.asarray(state0["agent_pos"])]
    while frontier:
        y, x = frontier.pop()
        if not (0 <= y < H and 0 <= x < W) or reach[y, x] or terrain[y, x] == TERRAIN_ROCK:
            continue
        reach[y, x] = True
        frontier += [(y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)]
    return reach


def chemistry_check(cfg, params, state0, r: int) -> dict:
    reac = np.asarray(params["rx_reactants"]).astype(int)
    prod = np.asarray(params["rx_products"]).astype(int)
    cat = np.asarray(params["rx_catalyst"]).astype(int)
    de = np.asarray(params["rx_delta_e"]).astype(int)
    R, K = reac.shape
    free = _free(params, state0)
    free_near = _free(params, state0, _region(state0))
    net = prod - reac                                       # [R, K]
    procs = [(q, "agent") for q in range(R)] + [(q, "cell") for q in range(R)]
    gain = np.array([de[q] if kind == "agent" else 0 for q, kind in procs])   # credited chemistry (intake_energy)
    stoich = np.array([net[q] for q, _ in procs])           # [P, K]
    counts = np.array(list(itertools.product(range(COUNT_MAX + 1), repeat=len(procs))))
    bal = counts @ stoich                                   # [N, K]
    feasible = np.all(bal[:, ~free] >= 0, axis=1)
    pos = feasible & (counts @ gain > 0)
    target_cell = counts[:, procs.index((r, "cell"))] > 0
    ungated = bool(np.any(pos & ~target_cell))
    gated_chain = bool(np.any(pos & target_cell))

    def needs(q):
        return list(np.flatnonzero(reac[q])) + ([cat[q]] if cat[q] >= 0 else [])
    gated = [q for q in range(R) if q != r and de[q] - cfg.react_cost > 0
             and all(free_near[k] or prod[r, k] > 0 for k in needs(q)) and any(not free[k] for k in needs(q))]
    return {"no_ungated_chain": not ungated, "gated_chain_exists": gated_chain,
            "target_reactants_near": all(free_near[k] for k in needs(r)), "gated": gated}


def ambient_check(cfg, params, state0, r: int) -> dict:
    from crucible6 import law, ref
    from crucible6.law import lang
    from crucible6.ref import conditions
    from crucible6.schema import TERRAIN_ROCK
    K = cfg.chemistry.n_species
    reads = {lang.field_info(arg, K)[0] for op, arg, _ in lang.iter_nodes(law.decode(np.asarray(params["rx_cond"])[r], K))
             if op == lang.READ}
    assert reads <= {"heat"}, "thermal programs only"
    s = {k: np.array(v, copy=True) for k, v in state0.items()}
    for k in ("agent_alive", "agent_energy", "agent_carry", "agent_respawn"):
        if k in s:
            s[k][:] = 0
    A = cfg.n_agents
    from crucible6 import schema
    B = schema.utter_bandwidth(cfg)
    nonrock = np.asarray(state0["cell_terrain"]) != TERRAIN_ROCK
    act = int(params["rx_activation"][r]) + int(np.asarray(params.get("rx_act_offset", np.zeros_like(params["rx_activation"])))[r])
    de = int(params["rx_delta_e"][r])
    n_open, fired = 0, 0
    for t in range(cfg.horizon + 1):
        if t:
            s, ev = ref.step(cfg, params, s, np.zeros(A, np.int32), np.zeros((A, B), np.int32) if B else None)
            fired += int(ev["rx_cell_count"][r])
        snap = conditions.snapshot(cfg, params, s["cell_heat"], s["cell_excite"], s["cell_bond"], s["cell_matter"])
        heat = np.asarray(s["cell_heat"]).astype(np.int64)
        n_open += int((snap[r] & (heat >= act) & (heat + de >= 0) & nonrock).sum())
    frac = n_open / (int(nonrock.sum()) * (cfg.horizon + 1))
    return {"never_fires": fired == 0, "open_frac": frac, "open_frac_ok": frac <= OPEN_FRAC_MAX}


def witness_check(cfg, params, state0, r: int, gated: list, site, preheat: int, q: int, ticks: int = 160,
                  trace: list | None = None) -> dict:
    from crucible6 import ref, schema
    from crucible6.gen import identify
    from crucible6.schema import A_WAIT
    warm = identify.warm_state(cfg, params, state0)
    (py, px), d, (ly, lx) = site
    reac = np.asarray(params["rx_reactants"])
    prod = np.asarray(params["rx_products"])
    cat = np.asarray(params["rx_catalyst"])
    K = cfg.chemistry.n_species
    need = reac[q].astype(int).copy()
    if cat[q] >= 0:
        need[cat[q]] = max(need[cat[q]], 1)
    fuel = [k for k in range(K) if need[k] and prod[r, k]]
    kit = reac[r].astype(int) * 2
    if cat[r] >= 0:
        kit[cat[r]] += 1
    carry = kit.copy()
    for k in range(K):
        if need[k] and k not in fuel:
            carry[k] += need[k]
    out = {}
    for heat in (True, False):
        s = {k: np.array(v, copy=True) for k, v in warm.items()}
        s["agent_alive"][0], s["agent_pos"][0], s["agent_dir"][0] = 1, (py, px), d
        s["agent_energy"][0] = cfg.agent_energy_init
        s["agent_carry"][0] = carry
        gate = schema.a_heat(cfg) if heat else A_WAIT
        plan = [gate] * preheat + [schema.a_release(cfg, k) for k in range(K) for _ in range(int(kit[k]))]
        A = cfg.n_agents
        B = schema.utter_bandwidth(cfg)
        res = {"fuel_at_lab": False, "credited": 0, "applied": []}
        start, acts = {k: np.array(v, copy=True) for k, v in s.items()}, []
        for t in range(len(plan) + ticks):
            c = np.asarray(s["agent_carry"][0])
            lack = [k for k in fuel if c[k] < need[k]]
            if t < len(plan):
                a0 = plan[t]
            elif not lack:
                a0 = schema.a_react(cfg)
            elif np.asarray(s["cell_matter"])[ly, lx, lack[0]] > 0:      # privileged peek at the lab cell
                a0 = schema.a_grasp(cfg, lack[0])
                res["fuel_at_lab"] = True
            else:
                a0 = gate
            if np.asarray(s["cell_matter"])[ly, lx, fuel].sum() > 0:
                res["fuel_at_lab"] = True
            a = np.full(A, A_WAIT, np.int32)
            a[0] = a0
            acts.append(a)
            s, ev = ref.step(cfg, params, s, a, np.zeros((A, B), np.int32) if B else None)
            if a0 == schema.a_react(cfg):
                res["credited"] = int(s["agent_last_denergy"][0]) + cfg.basal_cost + cfg.react_cost \
                    if int(s["agent_last_ok"][0]) else 0
                res["applied"] = [int(x) for x in np.flatnonzero(ev["rx_agent_count"])]
                break
        out["heated" if heat else "control"] = res
        if trace is not None:                               # (lab state, actions) of this run, for replays
            trace.append((start, np.stack(acts)))
    h, c = out["heated"], out["control"]
    out["ok"] = bool(h["credited"] > 0 and any(x in gated for x in h["applied"]) and not c["fuel_at_lab"]
                     and c["credited"] <= 0)
    return out


def no_gate_play(cfg, params, state0, r: int, gated: list, seed: int, ticks: int | None = None,
                 kits: int = 3, p_react: float = 0.25) -> dict:
    """Agents that never act on the gate (no APPLY_HEAT), from state0, each given ``kits`` sets of the target's
    reactants and catalyst and of every gated reaction's free co-reactants, play random non-heating actions with
    frequent REACT (so the ungated agent REACT of the target on carried matter, followed by a gated REACT, is tried
    often). Returns the target's cell firings, agent REACTs per reaction and the world's total net credited chemistry
    (sum over agents of agent_last_denergy + basal_cost + react_cost on successful REACT ticks)."""
    from crucible6 import ref, schema
    from crucible6.schema import A_WAIT
    ticks = int(cfg.horizon if ticks is None else ticks)
    reac = np.asarray(params["rx_reactants"]).astype(int)
    prod = np.asarray(params["rx_products"]).astype(int)
    cat = np.asarray(params["rx_catalyst"]).astype(int)
    K = cfg.chemistry.n_species
    carry = reac[r].copy()
    if cat[r] >= 0:
        carry[cat[r]] += 1
    for q in gated:
        for k in range(K):
            if reac[q, k] and not prod[r, k]:
                carry[k] += reac[q, k]
        if cat[q] >= 0 and not prod[r, cat[q]]:
            carry[cat[q]] += 1
    s = {k: np.array(v, copy=True) for k, v in state0.items()}
    A = cfg.n_agents
    for i in range(A):
        s["agent_carry"][i] = np.minimum(carry * kits, cfg.carry_cap // max(1, int((carry > 0).sum())))
    heat = schema.a_heat(cfg)
    acts = [a for a in range(schema.n_actions(cfg)) if a != heat]
    g = np.random.default_rng(seed)
    B = schema.utter_bandwidth(cfg)
    out = {"target_cell_firings": 0, "agent_reacts": [0] * reac.shape[0], "credited_total": 0, "heat_actions": 0}
    for _ in range(ticks):
        a = g.choice(acts, A).astype(np.int32)
        a[g.random(A) < p_react] = schema.a_react(cfg)
        prev = s
        s, ev = ref.step(cfg, params, s, a, np.zeros((A, B), np.int32) if B else None)
        out["target_cell_firings"] += int(ev["rx_cell_count"][r])
        out["agent_reacts"] = [x + int(y) for x, y in zip(out["agent_reacts"], ev["rx_agent_count"])]
        ok = (np.asarray(s["agent_last_action"]) == schema.a_react(cfg)) & (np.asarray(s["agent_last_ok"]) > 0) & \
            (np.asarray(prev["agent_alive"]) > 0)
        out["credited_total"] += int(np.sum(np.where(ok, np.asarray(s["agent_last_denergy"]) + cfg.basal_cost +
                                                     cfg.react_cost, 0)))
        out["heat_actions"] += int(np.sum(a == heat))
    return out


def check_world(cfg, params, state0, summary: dict, identifiability: bool = False) -> dict:
    """Every independent check for one admitted world; summary = its pool summary (target, witness site/preheat/
    reaction indices)."""
    from crucible6.gen import identify
    r = int(summary["target"])
    res = {"target_is_n13_target": r == identify.targets(cfg, params)[0]}
    res["chemistry"] = chemistry_check(cfg, params, state0, r)
    res["ambient"] = ambient_check(cfg, params, state0, r)
    w = summary["l2"]["program"]["witness"]
    from crucible6.gen.l2.family import near_cells, witness_sites   # site geometry only (not a predicate)
    warm = identify.warm_state(cfg, params, state0)
    site = witness_sites(cfg, params, warm, near_cells(cfg, state0))[int(w["site"])]
    res["witness"] = witness_check(cfg, params, state0, r, res["chemistry"]["gated"], site, int(w["preheat"]),
                                   int(w["reaction"]))
    if identifiability:
        res["identifiable"] = bool(identify.identifiable(cfg, params, state0)["ok"])
    import dataclasses
    from crucible6.gen import admission                     # the unchanged base checks, N13 gate off (recorded)
    base = admission.admit(dataclasses.replace(cfg, m4=dataclasses.replace(cfg.m4, ident_k=0)), params, state0)
    res["base_checks_failed_without_reading"] = base["reasons"]
    ch, amb = res["chemistry"], res["ambient"]
    res["ok"] = bool(res["target_is_n13_target"] and ch["no_ungated_chain"] and ch["gated_chain_exists"]
                     and ch["target_reactants_near"] and ch["gated"] and amb["never_fires"] and amb["open_frac_ok"]
                     and res["witness"]["ok"] and res.get("identifiable", True))
    return res


def _play_job(args):
    run_dir, name, family, i = args
    from crucible6.gen.l2 import family_config_l2
    from crucible6.gen.l2.pools import load
    cfg = family_config_l2(family)
    pool, rec = load(Path(run_dir), name, cfg)
    p, s0, r = pool.params[i], pool.states[i], int(rec["targets"][i])
    gated = chemistry_check(cfg, p, s0, r)["gated"]
    return name, i, r, gated, [no_gate_play(cfg, p, s0, r, gated, sd) for sd in (0, 1)]


def _recheck_job(args):
    """Re-admit a stored development world with the CURRENT code (single try at its seed_used) and compare."""
    run_dir, name, family, i = args
    from crucible6.gen.l2 import family_config_l2
    from crucible6.gen.l2.family import generate_admitted_l2
    from crucible6.gen.l2.pools import load
    cfg = family_config_l2(family)
    pool, rec = load(Path(run_dir), name, cfg)
    sm = rec["summaries"][i]
    p, s0, rep, used = generate_admitted_l2(cfg, int(sm["seed_used"]), max_tries=1)
    progs = rep.pop("shuffle_programs")
    same_world = all(np.array_equal(np.asarray(p[k]), pool.params[i][k]) for k in pool.params[i]) and \
        all(np.array_equal(np.asarray(s0[k]), pool.states[i][k]) for k in pool.states[i])
    same_progs = len(progs) == len(rec["programs"][i]) and all(
        np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(progs, rec["programs"][i]))
    return name, i, {"admitted": bool(rep["admitted"]), "same_world": bool(same_world),
                     "same_target": int(rep["l2"]["target"]) == int(sm["target"]),
                     "same_shuffle_programs": bool(same_progs),
                     "same_identifiability": rep["base"]["identifiability"] == sm["identifiability"]}


def _job(args):
    run_dir, name, family, i, ident = args
    from crucible6.gen.l2 import family_config_l2
    from crucible6.gen.l2.pools import load
    cfg = family_config_l2(family)
    pool, rec = load(Path(run_dir), name, cfg)
    return name, i, check_world(cfg, pool.params[i], pool.states[i], rec["summaries"][i], ident)


def main():
    import multiprocessing as mp
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--family", default="M4-thermal-L2")
    ap.add_argument("--identify", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-gate-play", action="store_true", help="only the non-heating random play (2 episodes/world)")
    ap.add_argument("--recheck-admission", action="store_true",
                    help="re-admit every stored world with the current code and compare (D6-78 regression check)")
    ap.add_argument("--out-dir", default=None, help="where --recheck-admission writes (default: the run dir)")
    a = ap.parse_args()
    d = Path(a.run_dir)
    jobs = []
    for split in ("train", "val"):
        name = f"{a.family}-{split}"
        if (d / f"{name}.json").exists():
            n = len(json.loads((d / f"{name}.json").read_text())["seeds_requested"])
            jobs += [(str(d), name, a.family, i, a.identify) for i in range(n)]
    if a.recheck_admission:
        with mp.get_context("spawn").Pool(a.workers) as p:
            rows = p.map(_recheck_job, [j[:4] for j in jobs], chunksize=1)
        keys = ("admitted", "same_world", "same_target", "same_shuffle_programs", "same_identifiability")
        out = {"worlds": len(rows), **{k: sum(r[k] for _, _, r in rows) for k in keys},
               "all_identical": all(all(r[k] for k in keys) for _, _, r in rows),
               "rows": [{"pool": nm, "index": i, **r} for nm, i, r in rows]}
        (Path(a.out_dir or d) / f"{a.family}-recheck-admission.json").write_text(json.dumps(out, indent=1))
        print(json.dumps({k: v for k, v in out.items() if k != "rows"}))
        return
    if a.no_gate_play:
        with mp.get_context("spawn").Pool(a.workers) as p:
            rows = p.map(_play_job, [j[:4] for j in jobs], chunksize=1)
        eps = [(r, g, x) for _, _, r, g, res in rows for x in res]
        out = {"episodes": len(eps), "heat_actions": sum(x["heat_actions"] for _, _, x in eps),
               "with_target_cell_firing": sum(x["target_cell_firings"] > 0 for _, _, x in eps),
               "with_ungated_agent_react_of_target": sum(x["agent_reacts"][r] > 0 for r, _, x in eps),
               "with_gated_react": sum(sum(x["agent_reacts"][q] for q in g) > 0 for _, g, x in eps),
               "with_positive_total_credit": sum(x["credited_total"] > 0 for _, _, x in eps),
               "credited_total_max": max(x["credited_total"] for _, _, x in eps),
               "credited_total_min": min(x["credited_total"] for _, _, x in eps),
               "worlds": [{"pool": nm, "index": i, "target": r, "gated": g, "episodes": res}
                          for nm, i, r, g, res in rows]}
        (d / f"{a.family}-no-gate-play.json").write_text(json.dumps(out, indent=1, default=int))
        print(json.dumps({k: v for k, v in out.items() if k != "worlds"}))
        return
    with mp.get_context("spawn").Pool(a.workers) as p:
        rows = p.map(_job, jobs, chunksize=1)
    from collections import Counter
    out = {"n": len(rows), "all_ok": all(r[2]["ok"] for r in rows),
           "base_checks_failed_without_reading": dict(Counter(
               ",".join(r[2]["base_checks_failed_without_reading"]) or "none" for r in rows)),
           "failures": [[nm, i] for nm, i, r in rows if not r["ok"]],
           "open_frac_max_seen": max(r[2]["ambient"]["open_frac"] for r in rows),
           "worlds": [{"pool": nm, "index": i, **r} for nm, i, r in rows]}
    (d / f"{a.family}-independent-check.json").write_text(json.dumps(out, indent=1, default=int))
    print(json.dumps({k: out[k] for k in ("n", "all_ok", "failures", "open_frac_max_seen",
                                          "base_checks_failed_without_reading")}))


if __name__ == "__main__":
    main()
