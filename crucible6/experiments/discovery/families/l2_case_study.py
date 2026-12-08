"""L2 case study (DISCOVERY_DIRECTIVE Part I 12; WS-FAM). DEVELOPMENT DATA ONLY: why was the ~37-action L2 chain
never discovered by the Track A PPO learner (EL L2 v1 pilots, D6-83; v2 stage 0, D6-87)?

    PYTHONPATH=src:scripts taskset -c 40-47 python experiments/discovery/families/l2_case_study.py actions --out DIR
    ... stages  --out DIR [--transitions 2e7]     # per-stage events from state0 under random / PPO-marginal policies
    ... staged  --out DIR                         # witness staged starts -> conditional per-stage probabilities
    ... report  --out DIR                         # combine -> experiments/discovery/families/results/L2_case_study.json

Worlds: WS-CD's development training pool (M4-thermal-L2, 64 worlds) filtered by the v2-feasibility/1 record (59
kept; EL_L2v2_proposal section 2), read-only. Learner records: /workspace/crucible6-runs/l2v2-stage0 (C1 / C2,
read-only). Stage events (evaluator-side, per world-episode; r* = the world's target, q = the witness's gated
reaction, G = gen.l2.gated_reactions):
  grasp_reactant  an agent carries >= 1 unit of a species of r*'s reactant set or catalyst
  kit             an agent carries one full reactant set of r* plus its catalyst
  loaded          a cell that was not loaded at the episode start holds one reactant set of r* (+ catalyst)
  fire            r* fires in a cell (fuel made)
  fuel            an agent carries the fuel units q needs, with no credit debt (fuel it did not make by REACT)
  credit          an agent's cumulative credited chemistry over REACTs of G + {r*} turns positive (the L2 I event)
  measure         an agent takes any MEASURE action
The privileged witness (scripts/l2_diag.py's from-state0 gather-and-heat agent, reused read-only) supplies the
staged starts. Scripted controllers are feasibility references only, never evidence of discovery.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
POOL_DIR = Path("/workspace/crucible6-runs/l2-cd-dev/20261208T000428Z-2e0545777")
FILTER = REPO / "evidence/raw/L2-CD-filter-20261208/filter_record.json"
STAGE0 = Path("/workspace/crucible6-runs/l2v2-stage0")
EVENTS = ("grasp_reactant", "kit", "loaded", "fire", "fuel", "credit", "measure")
STAGE_ORDER = ("start", "kit", "lab", "loaded", "fire", "fuel")


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def load_kept():
    from crucible6.gen.l2 import family_config_l2
    from crucible6.gen.l2.pools import load
    from crucible6.env.pool import WorldPool
    cfg = family_config_l2("M4-thermal-L2")
    pool, rec = load(POOL_DIR, "M4-thermal-L2-train", cfg)
    filt = json.loads(FILTER.read_text())
    kept = sorted(w["index"] for w in filt["worlds"] if w["split"] == "train" and w["kept"])
    sub = WorldPool(cfg, [pool.seeds[i] for i in kept], [pool.params[i] for i in kept],
                    [pool.states[i] for i in kept], [pool.summaries[i] for i in kept])
    return cfg, sub, [rec["summaries"][i] for i in kept], kept


def world_aux(cfg, params, state, summary) -> dict:
    """Per-world evaluator-side arrays for the stage events (reads hidden params): r* = the world's target, its
    catalyst, the fuel units the witness's gated reaction q needs, credit set G + {r*}."""
    import l2_diag as D
    from crucible6.discovery.calibration import chain_aux
    from crucible6.gen.l2 import gated_reactions
    r = int(summary["target"])
    q = int(summary["l2"]["program"]["witness"]["reaction"])
    gated = gated_reactions(cfg, params, state, r)
    _, _, fuel = D.needs(cfg, params, r, q)
    return chain_aux(cfg, params, state, r, int(params["rx_catalyst"][r]), fuel, list(gated) + [r])


def stack_aux(rows):
    from crucible6.discovery.calibration import stack_aux as sa
    return sa(rows)


def l2_events(cfg):
    from crucible6.discovery.calibration import chain_events
    return chain_events(cfg)


# ------------------------------------------------------------------------------------------------ actions
def cmd_actions(a):
    """Action-id histograms of the stage-0 learners (C1 init / final, C2 final) and of random on the 59 worlds:
    one 512-tick episode per world on the reference backend (as energy_diag.py)."""
    import multiprocessing as mp
    cfg, pool, summaries, kept = load_kept()
    jobs = [(w, i) for w in ("C1_init", "C1_final", "C2_final", "random") for i in range(len(pool))]
    with mp.get_context("spawn").Pool(a.workers) as px:
        res = px.map(_actions_job, jobs, chunksize=1)
    from crucible6 import schema
    nA = schema.n_actions(cfg)
    out = {}
    for w in ("C1_init", "C1_final", "C2_final", "random"):
        h = np.zeros(nA, np.int64)
        ticks = 0
        for (ww, i, hist, t) in res:
            if ww == w:
                h += np.asarray(hist)
                ticks += t
        probs = (h / h.sum()).tolist()
        types = {}
        for aid in range(nA):
            types.setdefault(schema.decode_action(cfg, aid)[0], 0)
            types[schema.decode_action(cfg, aid)[0]] += int(h[aid])
        H = -sum(p * math.log(p) for p in probs if p > 0)
        out[w] = {"agent_ticks": int(h.sum()), "probs": probs, "type_counts": types,
                  "type_freq": {k: v / h.sum() for k, v in types.items()}, "entropy_nats": H,
                  "entropy_uniform_nats": math.log(nA),
                  "p_react": probs[schema.a_react(cfg)], "p_heat": probs[schema.a_heat(cfg)]}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "actions.json").write_text(json.dumps(out, indent=1))
    for w, v in out.items():
        log(f"{w}: H {v['entropy_nats']:.3f} / {v['entropy_uniform_nats']:.3f}; REACT {v['p_react']:.3f} "
            f"HEAT {v['p_heat']:.3f}")


def _actions_job(args):
    which, i = args
    sys.path.insert(0, str(REPO / "scripts"))
    from crucible6 import schema
    from crucible6.evalx.l2 import rollout as RO
    cfg, pool, _, _ = load_kept()
    params, state0 = pool.params[i], pool.states[i]
    if which == "random":
        actor = RO.RandomActor(cfg, 1000 + i)
    else:
        import l2_train as T
        run, f = {"C1_final": ("C1", "final.msgpack"), "C2_final": ("C2", "final.msgpack"),
                  "C1_init": ("C1", "init.msgpack")}[which]
        m = json.loads((STAGE0 / run / "meta.json").read_text())
        PL = T.make_learner(cfg, m["arm"], m["seed"], m["planned_updates"], m["population"],
                            m.get("hp_overrides", {}), (m.get("prediction") or {}).get("window_stride", 1),
                            m.get("sym_silence_bias", 0.0), bool(m.get("count_bonus")))
        actor = RO.LearnerActor(PL, PL.load((STAGE0 / run / f).read_bytes()), 2000 + i)
    nA = schema.n_actions(cfg)
    h = np.zeros(nA, np.int64)
    s = {k: np.array(v, copy=True) for k, v in state0.items()}
    o = RO.learner_obs(cfg, params, s)
    for t in range(512):
        alive = np.asarray(s["agent_alive"]) > 0
        if not alive.any():
            break
        act, u = actor.act(t, o, t == 0)
        for j in range(cfg.n_agents):
            if alive[j]:
                h[int(act[j])] += 1
        s, _ = RO.step(cfg, params, s, act, u)
        o = RO.learner_obs(cfg, params, s)
    return which, i, h.tolist(), int(h.sum())


# ------------------------------------------------------------------------------------------------ stages from state0
def summarise(ro, names=EVENTS):
    from crucible6.discovery.calibration import clopper_pearson
    L = ro["L"]
    n = len(L)
    out = {"world_episodes": n, "transitions": int(L.sum()), "mean_transitions_per_episode": float(L.mean())}
    for k in names:
        c = int((ro["first"][k] >= 0).sum())
        out[k] = {"episodes": c, "q": c / n, "ci95": list(clopper_pearson(c, n))}
    return out


def cmd_stages(a):
    from crucible6.discovery import calibration as CAL
    cfg, pool, summaries, kept = load_kept()
    aux = stack_aux([world_aux(cfg, pool.params[i], pool.states[i], summaries[i]) for i in range(len(pool))])
    acts = json.loads((Path(a.out) / "actions.json").read_text())
    pols = [("uniform", None), ("random_survival", None), ("ppo_C1_final", acts["C1_final"]["probs"]),
            ("ppo_C2_final", acts["C2_final"]["probs"])]
    out = {}
    for name, probs in pols:
        kind = "categorical" if probs is not None else name
        ro = CAL.event_rollouts(cfg, pool, l2_events(cfg), kind, a.transitions, n_slots=a.n_slots, seed=11,
                                horizon=512, probs=probs, aux=aux, log=None)
        out[name] = summarise(ro)
        out[name]["wall_seconds"] = ro["wall_seconds"]
        log(f"{name}: " + ", ".join(f"{k} {out[name][k]['q']:.2e}" for k in EVENTS) +
            f"; Lbar {out[name]['mean_transitions_per_episode']:.0f}")
    (Path(a.out) / "stages.json").write_text(json.dumps(out, indent=1))


# ------------------------------------------------------------------------------------------------ staged starts
def witness_stages(cfg, params, state0, summary):
    """Run scripts/l2_diag.py's witness (best variant: lab cells x slots, no wait, real energy) and snapshot the
    state at each stage boundary. Returns {stage: (state, slot)} for the first variant that succeeds."""
    import l2_diag as D
    from crucible6 import schema
    from crucible6.gen.l2 import gated_reactions
    r = int(summary["target"])
    q = int(summary["l2"]["program"]["witness"]["reaction"])
    gated = gated_reactions(cfg, params, state0, r)
    kit, other, fuel = D.needs(cfg, params, r, q)
    want = dict(kit)
    for k, n in other.items():
        want[k] = want.get(k, 0) + n
    for lab in D.lab_cells(cfg, params, state0, summary):
        for slot in range(cfg.n_agents):
            run = D.Run(cfg, params, state0, slot, r, q, gated, cfg.agent_energy_init)
            snaps = {"start": {k: np.array(v, copy=True) for k, v in run.s.items()}}
            ok, _ = D.gather(run, want, params)
            if not ok:
                continue
            snaps["kit"] = {k: np.array(v, copy=True) for k, v in run.s.items()}
            if not run.go(tuple(lab), 512):
                continue
            snaps["lab"] = {k: np.array(v, copy=True) for k, v in run.s.items()}
            for k, n in kit.items():
                for _ in range(n):
                    run.step(schema.a_release(cfg, k))
            snaps["loaded"] = {k: np.array(v, copy=True) for k, v in run.s.items()}
            fk = list(fuel)
            while run.alive() and run.t < 512 and run.credit is None:
                carry = np.asarray(run.s["agent_carry"][slot])
                lack = [k for k in fk if carry[k] < fuel[k]]
                lab_m = np.asarray(run.s["cell_matter"])[tuple(lab)]
                if not lack:
                    snaps.setdefault("fuel", {k: np.array(v, copy=True) for k, v in run.s.items()})
                    run.step(schema.a_react(cfg))
                    if run.credit is None:
                        break
                elif lab_m[lack[0]] > 0:
                    snaps.setdefault("fire", {k: np.array(v, copy=True) for k, v in run.s.items()})
                    run.step(schema.a_grasp(cfg, lack[0]))
                else:
                    run.step(schema.a_heat(cfg))
            if run.credit is not None and all(k in snaps for k in STAGE_ORDER):
                return snaps, slot, run.credit
    return None, None, None


def _staged_job(i):
    sys.path.insert(0, str(REPO / "scripts"))
    cfg, pool, summaries, _ = load_kept()
    snaps, slot, credit = witness_stages(cfg, pool.params[i], pool.states[i], summaries[i])
    return i, snaps, slot, credit


def cmd_staged(a):
    import multiprocessing as mp
    from crucible6.discovery import calibration as CAL
    from crucible6.env.pool import WorldPool
    cfg, pool, summaries, kept = load_kept()
    with mp.get_context("spawn").Pool(a.workers) as px:
        res = px.map(_staged_job, range(len(pool)), chunksize=1)
    ok = [(i, sn, sl, cr) for (i, sn, sl, cr) in res if sn is not None]
    log(f"witness staged starts: {len(ok)} / {len(pool)} worlds")
    acts = json.loads((Path(a.out) / "actions.json").read_text())
    pols = [("uniform", None), ("random_survival", None), ("ppo_C1_final", acts["C1_final"]["probs"])]
    out = {"worlds_with_staged_starts": len(ok), "worlds": len(pool),
           "witness": {"credit_tick_median": float(np.median([cr["tick"] for (_, _, _, cr) in ok])),
                       "stage_tick_median": {st: float(np.median([int(sn[st]["tick"]) for (_, sn, _, _) in ok]))
                                             for st in STAGE_ORDER}},
           "conditional": {}}
    for st in STAGE_ORDER:
        sub = WorldPool(cfg, [pool.seeds[i] for (i, _, _, _) in ok], [pool.params[i] for (i, _, _, _) in ok],
                        [sn[st] for (_, sn, _, _) in ok], [{} for _ in ok])
        aux = stack_aux([world_aux(cfg, pool.params[i], sn[st], summaries[i]) for (i, sn, _, _) in ok])
        out["conditional"][st] = {}
        for name, probs in pols:
            kind = "categorical" if probs is not None else name
            ro = CAL.event_rollouts(cfg, sub, l2_events(cfg), kind, a.transitions, n_slots=a.n_slots,
                                    seed=21, horizon=512, probs=probs, aux=aux)
            out["conditional"][st][name] = summarise(ro)
            log(f"from {st} / {name}: " + ", ".join(f"{k} {out['conditional'][st][name][k]['q']:.3f}"
                                                     for k in EVENTS))
    (Path(a.out) / "staged.json").write_text(json.dumps(out, indent=1))


# ------------------------------------------------------------------------------------------------ observability
def cmd_observe(a):
    """Which learner-observation fields change at each stage of the witness chain (first n worlds): replay the
    witness with a recorder, and diff the witness slot's observation (env.observe v4 layout, named channels)
    across each stage's actions."""
    import l2_diag as D
    from crucible6 import schema
    from crucible6.evalx.l2 import rollout as RO
    from crucible6.gen.l2 import gated_reactions
    cfg, pool, summaries, kept = load_kept()
    gch = schema.obs_grid_channels(cfg)
    vf = schema.obs_vec_fields(cfg)
    rows = []
    for i in range(a.n_worlds):
        params, state0, summ = pool.params[i], pool.states[i], summaries[i]
        snaps, slot, credit = witness_stages(cfg, params, state0, summ)
        if snaps is None:
            continue
        stage_rows = {}
        order = list(STAGE_ORDER) + ["credit"]
        for k in range(len(STAGE_ORDER)):
            s0 = snaps[STAGE_ORDER[k]]
            s1 = snaps[STAGE_ORDER[k + 1]] if k + 1 < len(STAGE_ORDER) else None
            if s1 is None:
                # fuel -> credit: one REACT
                s1, _ = RO.step(cfg, params, s0, np.where(np.arange(cfg.n_agents) == slot,
                                                          schema.a_react(cfg), schema.A_WAIT).astype(np.int32),
                                RO.silence(cfg))
            o0, o1 = RO.learner_obs(cfg, params, s0), RO.learner_obs(cfg, params, s1)
            g0, g1 = np.asarray(o0["grid"][slot]), np.asarray(o1["grid"][slot])
            v0, v1 = np.asarray(o0["vec"][slot]), np.asarray(o1["vec"][slot])
            gchg = sorted({gch[c] for c in range(len(gch)) if not np.array_equal(g0[..., c], g1[..., c])})
            vchg = sorted({vf[c] for c in range(len(vf)) if v0[c] != v1[c] and not vf[c].startswith("last_action")})
            c = cfg.view // 2
            front0, front1 = g0[c - 1, c], g1[c - 1, c]
            fchg = sorted({gch[ch] for ch in range(len(gch)) if front0[ch] != front1[ch]})
            stage_rows[f"{STAGE_ORDER[k]}->{order[k + 1]}"] = {"grid_channels_changed": gchg,
                                                               "front_cell_channels_changed": fchg,
                                                               "vec_fields_changed": vchg,
                                                               "ticks": int(s1["tick"]) - int(s0["tick"])}
        rows.append({"world": int(kept[i]), "slot": int(slot), "credit": credit, "stages": stage_rows})
        log(f"world {kept[i]}: " + "; ".join(f"{k}: front {v['front_cell_channels_changed']}"
                                             for k, v in stage_rows.items()))
    (Path(a.out) / "observe.json").write_text(json.dumps(rows, indent=1, default=str))


# ------------------------------------------------------------------------------------------------ report
def chain_estimate(stages, staged, pol):
    """P(credit per world-episode) ~= P(kit | start) * P(loaded | kit) * P(fire | loaded) * P(fuel | fire) *
    P(credit | fuel): the first factor from state0 rollouts, the others from the witness's staged starts
    (calibration.chain_estimate). Note: the start factor is also measured from the witness pool's state0 (same
    worlds)."""
    from crucible6.discovery.calibration import chain_estimate as ce
    return ce({pol: staged["conditional"]["start"][pol]}, staged["conditional"], pol,
              [("kit", "start"), ("loaded", "kit"), ("fire", "loaded"), ("fuel", "fire"), ("credit", "fuel")])


def cmd_report(a):
    d = Path(a.out)
    acts = json.loads((d / "actions.json").read_text())
    stages = json.loads((d / "stages.json").read_text())
    staged = json.loads((d / "staged.json").read_text())
    rep = {"schema": "crucible6/disc-l2-case-study/v1", "data": "DEVELOPMENT DATA ONLY",
           "note": "scripted / privileged controllers are feasibility references only; random rates are null "
                   "references", "actions": {k: {kk: v[kk] for kk in ("agent_ticks", "type_freq", "entropy_nats",
                                                                    "entropy_uniform_nats", "p_react", "p_heat")}
                                            for k, v in acts.items()},
           "stages_from_state0": stages, "staged": staged, "chain": {},
           "observability": (json.loads((d / "observe.json").read_text()) if (d / "observe.json").exists() else None)}
    for pol in ("uniform", "random_survival", "ppo_C1_final"):
        ce = chain_estimate(stages, staged, pol)
        Lbar = stages[pol if pol in stages else "uniform"]["mean_transitions_per_episode"]
        p = ce["p_success_per_episode"]
        ce["mean_transitions_per_world_episode"] = Lbar
        ce["expected_transitions_to_first_success"] = (Lbar / p) if p > 0 else None
        ce["expected_transitions_ci95"] = [(Lbar / ce["ci95_conservative"][1]) if ce["ci95_conservative"][1] > 0
                                           else None,
                                           (Lbar / ce["ci95_conservative"][0]) if ce["ci95_conservative"][0] > 0
                                           else None]
        rep["chain"][pol] = ce
    out = HERE / "results" / "L2_case_study.json"
    out.write_text(json.dumps(rep, indent=1, sort_keys=True))
    for pol, ce in rep["chain"].items():
        log(f"{pol}: P(success/episode) {ce['p_success_per_episode']:.3e}  E[T] "
            f"{ce['expected_transitions_to_first_success']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("actions", "stages", "staged", "observe", "report"))
    ap.add_argument("--n-worlds", type=int, default=6)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--transitions", type=float, default=2e7)
    ap.add_argument("--n-slots", type=int, default=512)
    a = ap.parse_args()
    sys.path.insert(0, str(REPO / "scripts"))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    {"actions": cmd_actions, "stages": cmd_stages, "staged": cmd_staged, "observe": cmd_observe,
     "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
