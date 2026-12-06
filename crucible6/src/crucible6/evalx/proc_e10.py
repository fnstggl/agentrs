"""E10 procedure (M1 scope): the reference backend and the batched JAX backend share validated semantics.

Phase A (worker processes, numpy only): generated admitted worlds of four config variants (32x32/4 agents,
12x12/8 agents dense, OOD chemistry, 64x64/16 agents) are run closed loop on ``ref.step`` under two policies; the
action sequence, the canonical state digest after every tick and a canonical digest of every tick's events are
recorded. Phase B (one process, JAX on CPU): the recorded actions are replayed through every public jaxb entry point
and compared tick by tick: ``jaxb.step`` (one world), ``jaxb.batch_step`` (all trajectories of a config in one
batch: different reaction/source counts, so padding is exercised), and the final states of ``jaxb.rollout`` (scan)
and ``jaxb.batch_rollout`` (vmap + scan, chunk="auto"). Power control: one trajectory per config is replayed with a
single action changed at a preregistered tick; the comparison must flag exactly that tick.
Criteria: crucible6/evidence/PROCEDURES.md (E10).
"""
from __future__ import annotations

import os
import time
from collections import Counter

import numpy as np

from .. import ref, rng, schema
from ..kernel import canon
from . import worlds as W
from .common import Context, _safe_call, criterion, events_digest, first_mismatch, jsonl_write, load_world, save_world
from .policies import POLICIES, make_policy

VERSION = "E10/v1"
FULL = {"counts": {"default": 30, "dense": 10, "ood_chem": 10, "large": 5}, "ticks": 1000}
PILOT = {"counts": {"default": 3, "dense": 1, "ood_chem": 1, "large": 1}, "ticks": 300}
QUICK = {"counts": {"default": 2, "dense": 1}, "ticks": 40}
PLANS = {"full": FULL, "pilot": PILOT, "quick": QUICK}
POLICY_SEED_OFFSET = {"random": 101, "chemist": 103}


def traj_task(task: dict) -> dict:
    cfg = W.CONFIGS[task["config"]]
    w = W.generate(task["config"], task["seed"])
    params, state0, info = w["params"], w["state0"], w["info"]
    raw = task["raw_dir"]
    stem = f"{task['config']}-{info['seed_used']}"
    wpath = os.path.join(raw, "worlds", stem + ".npz")
    save_world(wpath, params, state0)
    R = info["n_reactions"]
    out = {"world": dict(info, world_file=os.path.relpath(wpath, raw)), "trajectories": []}
    for pol in POLICIES:
        pseed = (info["seed_used"] + POLICY_SEED_OFFSET[pol]) & 0xFFFFFFFF
        policy = make_policy(pol, cfg, params, pseed)
        T = task["ticks"]
        acts = np.zeros((T, cfg.n_agents), np.int32)
        sd = np.zeros((T, 32), np.uint8)
        ed = np.zeros((T, 32), np.uint8)
        cov = Counter()
        s = state0
        t0 = time.perf_counter()
        for t in range(T):
            a = np.asarray(policy(s), dtype=np.int32)
            acts[t] = a
            cov["alive_agent_ticks"] += int(s["agent_alive"].sum())
            s, ev = ref.step(cfg, params, s, a)
            sd[t] = np.frombuffer(canon.state_digest(s, cfg), np.uint8)
            ed[t] = np.frombuffer(events_digest(ev, R), np.uint8)
            cov["deaths"] += int(ev["died"].sum())
            cov["agent_reactions"] += int(ev["rx_agent_count"].sum())
            cov["cell_reactions"] += int(ev["rx_cell_count"].sum())
        tpath = os.path.join(raw, "trajectories", f"{stem}-{pol}.npz")
        os.makedirs(os.path.dirname(tpath), exist_ok=True)
        np.savez(tpath, actions=acts, state_digest=sd, events_digest=ed)
        out["trajectories"].append({"config": task["config"], "seed_used": info["seed_used"], "policy": pol,
                                    "policy_seed": pseed, "ticks": T, "n_reactions": R,
                                    "n_sources": info["n_sources"], "file": os.path.relpath(tpath, raw),
                                    "world_file": os.path.relpath(wpath, raw),
                                    "final_state_hash": bytes(sd[-1]).hex(), "coverage": dict(cov),
                                    "ref_wall_s": round(time.perf_counter() - t0, 3)})
    return out


def power_tick(seed: int, ticks: int) -> int:
    """Preregistered perturbation tick: ticks // 10 + hash4(seed, 0, STREAM_LEARNER, 8_000_000) % (ticks // 2)."""
    h = int(rng.hash4(np, np.uint32(seed & 0xFFFFFFFF), np.int64(0), rng.STREAM_LEARNER, np.uint32(8_000_000)))
    return ticks // 10 + h % max(1, ticks // 2)


def _np_state(s) -> dict:
    return {k: np.asarray(v) for k, v in s.items()}


def phase_b(ctx: Context, plan: dict, trajs: list) -> dict:
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax.numpy as jnp

    from .. import jaxb
    raw = ctx.raw_dir
    results = {}
    power = []
    for name in plan["counts"]:
        cfg = W.CONFIGS[name]
        tr = [t for t in trajs if t["config"] == name]
        if not tr:
            continue
        worlds = {}
        for t in tr:
            if t["world_file"] not in worlds:
                worlds[t["world_file"]] = load_world(os.path.join(raw, t["world_file"]), cfg)
        data = [dict(np.load(os.path.join(raw, t["file"]))) for t in tr]
        T = plan["ticks"]
        # B1: single-world jaxb.step, every tick
        t0 = time.time()
        for t, d in zip(tr, data):
            params, state0 = worlds[t["world_file"]]
            jp = jaxb.params_to_jax(cfg, params)
            s = jaxb.state_to_jax(cfg, state0)
            sd = np.zeros((T, 32), np.uint8)
            ed = np.zeros((T, 32), np.uint8)
            for k in range(T):
                s, e = jaxb.step(cfg, jp, s, jnp.asarray(d["actions"][k]))
                sd[k] = np.frombuffer(canon.state_digest(_np_state(s), cfg), np.uint8)
                ed[k] = np.frombuffer(events_digest(_np_state(e), t["n_reactions"]), np.uint8)
            r = results.setdefault(t["file"], {"file": t["file"], "config": name, "policy": t["policy"],
                                               "seed_used": t["seed_used"]})
            r["step_state_first_mismatch"] = first_mismatch(sd, d["state_digest"])
            r["step_events_first_mismatch"] = first_mismatch(ed, d["events_digest"])
        ctx.log(f"E10 [{name}] jaxb.step x {len(tr)} trajectories: {time.time() - t0:.0f} s")
        # B2: all trajectories of the config in one batch, jaxb.batch_step every tick
        t0 = time.time()
        P = jaxb.stack([jaxb.params_to_jax(cfg, worlds[t["world_file"]][0]) for t in tr])
        S = jaxb.stack([jaxb.state_to_jax(cfg, worlds[t["world_file"]][1]) for t in tr])
        A = np.stack([d["actions"] for d in data])                       # [B, T, A]
        B = len(tr)
        sd = np.zeros((B, T, 32), np.uint8)
        ed = np.zeros((B, T, 32), np.uint8)
        for k in range(T):
            S, E = jaxb.batch_step(cfg, P, S, jnp.asarray(A[:, k]))
            Sn, En = _np_state(S), _np_state(E)
            for b in range(B):
                sd[b, k] = np.frombuffer(canon.state_digest({f: v[b] for f, v in Sn.items()}, cfg), np.uint8)
                ed[b, k] = np.frombuffer(events_digest({f: v[b] for f, v in En.items()}, tr[b]["n_reactions"]),
                                         np.uint8)
        for b, (t, d) in enumerate(zip(tr, data)):
            results[t["file"]]["batch_state_first_mismatch"] = first_mismatch(sd[b], d["state_digest"])
            results[t["file"]]["batch_events_first_mismatch"] = first_mismatch(ed[b], d["events_digest"])
            results[t["file"]]["batch_size"] = B
        ctx.log(f"E10 [{name}] jaxb.batch_step B={B}: {time.time() - t0:.0f} s")
        # B3/B4: scans (final states)
        t0 = time.time()
        S0 = jaxb.stack([jaxb.state_to_jax(cfg, worlds[t["world_file"]][1]) for t in tr])
        Sf, _ = jaxb.batch_rollout(cfg, P, S0, jnp.asarray(np.transpose(A, (1, 0, 2))), keep_events=False)
        Sfn = _np_state(Sf)
        for b, (t, d) in enumerate(zip(tr, data)):
            dig = canon.state_digest({f: v[b] for f, v in Sfn.items()}, cfg)
            results[t["file"]]["batch_rollout_final_equal"] = dig == bytes(d["state_digest"][-1])
            params, state0 = worlds[t["world_file"]]
            sf, _ = jaxb.rollout(cfg, jaxb.params_to_jax(cfg, params), jaxb.state_to_jax(cfg, state0),
                                 jnp.asarray(d["actions"]), keep_events=False)
            results[t["file"]]["rollout_final_equal"] = canon.state_digest(_np_state(sf), cfg) == bytes(
                d["state_digest"][-1])
        ctx.log(f"E10 [{name}] rollout/batch_rollout: {time.time() - t0:.0f} s")
        # B5: power control on the first trajectory of the config with an agent that can still TURN
        for t, d in zip(tr, data):
            params, state0 = worlds[t["world_file"]]
            jp = jaxb.params_to_jax(cfg, params)
            s = jaxb.state_to_jax(cfg, state0)
            tstar = power_tick(t["seed_used"], T)
            acts = d["actions"].copy()
            sd = np.zeros((T, 32), np.uint8)
            changed = None
            for k in range(T):
                if changed is None and k >= tstar:
                    sn = _np_state(s)
                    ok = np.flatnonzero((sn["agent_alive"] == 1) &
                                        (sn["agent_energy"] >= cfg.basal_cost + cfg.turn_cost + 1))
                    if ok.size:
                        i = int(ok[0])
                        acts[k, i] = schema.A_TURN_R if acts[k, i] == schema.A_TURN_L else schema.A_TURN_L
                        changed = (k, i)
                s, _ = jaxb.step(cfg, jp, s, jnp.asarray(acts[k]))
                sd[k] = np.frombuffer(canon.state_digest(_np_state(s), cfg), np.uint8)
            if changed is None:
                continue
            fm = first_mismatch(sd, d["state_digest"])
            power.append({"config": name, "file": t["file"], "perturbed_tick": changed[0], "agent": changed[1],
                          "scheduled_tick": tstar, "first_mismatch": fm, "detected_exactly": fm == changed[0]})
            break
    return {"results": [results[t["file"]] for t in trajs if t["file"] in results], "power": power}


def run(ctx: Context) -> dict:
    plan = PLANS[ctx.scale]
    seeds = W.world_seeds("E10", plan["counts"], pilot=ctx.pilot)
    tasks = [{"config": n, "seed": s, "ticks": plan["ticks"], "raw_dir": str(ctx.raw_dir)} for n, s in seeds]
    for sub in ("worlds", "trajectories"):
        os.makedirs(os.path.join(ctx.raw_dir, sub), exist_ok=True)
    ctx.log(f"E10: phase A, {len(tasks)} worlds x {len(POLICIES)} policies x {plan['ticks']} ticks (ref)")
    t0 = time.time()
    res = W.pool_map(_safe_call, [(traj_task, t) for t in tasks], ctx.procs)
    ctx.log(f"E10: phase A done in {time.time() - t0:.0f} s")
    failures = [r for r in res if "error" in r]
    ok = [r for r in res if "error" not in r]
    trajs = [t for r in ok for t in r["trajectories"]]
    jsonl_write(ctx.path("worlds.jsonl"), [r["world"] for r in ok])
    t0 = time.time()
    try:
        b = phase_b(ctx, plan, trajs)
    except Exception:                                      # noqa: BLE001 - reported
        import traceback
        b = {"results": [], "power": []}
        failures.append({"error": traceback.format_exc(), "arg": "phase_b"})
    ctx.log(f"E10: phase B done in {time.time() - t0:.0f} s")
    rows = b["results"]
    by_file = {t["file"]: t for t in trajs}
    for r in rows:
        r["coverage"] = by_file[r["file"]]["coverage"]
    jsonl_write(ctx.path("trajectories.jsonl"), trajs)
    jsonl_write(ctx.path("equivalence.jsonl"), rows)
    jsonl_write(ctx.path("power.jsonl"), b["power"])
    jsonl_write(ctx.path("failures.jsonl"), failures)
    n_traj = len(trajs)
    expect = len(tasks) * len(POLICIES)
    min_worlds = 50 if ctx.scale == "full" else len(tasks)

    def count_bad(key):
        return sum(1 for r in rows if r.get(key) is not None)
    step_bad = {"state": count_bad("step_state_first_mismatch"), "events": count_bad("step_events_first_mismatch")}
    batch_bad = {"state": count_bad("batch_state_first_mismatch"), "events": count_bad("batch_events_first_mismatch")}
    scan_bad = {"rollout": sum(1 for r in rows if not r.get("rollout_final_equal")),
                "batch_rollout": sum(1 for r in rows if not r.get("batch_rollout_final_equal"))}
    n_cfg = len([c for c in plan["counts"] if plan["counts"][c]])
    cov = Counter()
    for t in trajs:
        cov.update(t["coverage"])
    ticks_compared = n_traj * plan["ticks"]
    criteria = [
        criterion("E10.C1", f">= {min_worlds} admitted worlds x {len(POLICIES)} policies x {plan['ticks']} ticks "
                            "recorded on the reference backend, and every trajectory compared",
                  {"worlds": min_worlds, "trajectories": expect},
                  {"worlds": len(ok), "trajectories": n_traj, "compared": len(rows), "failed_units": len(failures)},
                  len(ok) >= min_worlds and n_traj == expect and len(rows) == expect and not failures),
        criterion("E10.C2", "jaxb.step equals ref.step: canonical state hash AND events equal after every tick of "
                            "every trajectory", {"mismatching_trajectories": 0}, step_bad,
                  len(rows) == expect and step_bad == {"state": 0, "events": 0}),
        criterion("E10.C3", "jaxb.batch_step (all trajectories of a config in one batch, mixed reaction/source "
                            "counts) equals ref.step after every tick", {"mismatching_trajectories": 0}, batch_bad,
                  len(rows) == expect and batch_bad == {"state": 0, "events": 0}),
        criterion("E10.C4", "jaxb.rollout and jaxb.batch_rollout final states equal the reference final state",
                  {"mismatching_trajectories": 0}, scan_bad,
                  len(rows) == expect and scan_bad == {"rollout": 0, "batch_rollout": 0}),
        criterion("E10.C5", "comparison power: a single changed action is flagged at exactly its tick (one "
                            "trajectory per config)", {"detected_exactly": f"{n_cfg}/{n_cfg}"},
                  {"detected_exactly": sum(p["detected_exactly"] for p in b["power"]), "controls": len(b["power"])},
                  len(b["power"]) == n_cfg and all(p["detected_exactly"] for p in b["power"])),
    ]
    metrics = {"worlds": len(ok), "trajectories": n_traj, "ticks_compared_per_path": ticks_compared,
               "state_comparisons_total": 2 * ticks_compared + 2 * n_traj,
               "step_mismatch": step_bad, "batch_mismatch": batch_bad, "scan_mismatch": scan_bad,
               "coverage_total": dict(cov), "power": b["power"],
               "per_config": {n: {"trajectories": sum(1 for t in trajs if t["config"] == n),
                                  "reaction_counts": sorted({t["n_reactions"] for t in trajs if t["config"] == n}),
                                  "source_counts": sorted({t["n_sources"] for t in trajs if t["config"] == n})}
                              for n in plan["counts"]}}
    return {"version": VERSION, "plan": plan, "config": {n: W.CONFIGS[n].to_json() for n in plan["counts"]},
            "seeds": {"rule": "worlds.seed_base('E10', config) + i; gen.generate_admitted seed walk",
                      "generator_seeds": [s for _, s in seeds],
                      "seeds_used": [r["world"]["seed_used"] for r in ok],
                      "policy_seed_rule": "seed_used + {random: 101, chemist: 103}"},
            "metrics": metrics, "criteria": criteria,
            "failures": [{"unit": f.get("arg"), "error": f["error"][-2000:]} for f in failures]}
