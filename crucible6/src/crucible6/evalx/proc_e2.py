"""E2 procedure: physical and material interactions obey declared invariants and resource accounting.

Generated admitted worlds of four config variants are run on the reference backend under two action policies
(uniform random; privileged interaction-heavy ChemistPolicy). Every transition is checked by
``evalx.invariants.TransitionChecker`` (contract 3.4 invariants, per-tick resource accounting against events,
lifecycle/kinematic rules). Checker power: on designated worlds, nine kinds of faults are injected into copies of
real transitions and must each be detected at the injected tick. Criteria: crucible6/evidence/PROCEDURES.md (E2).
"""
from __future__ import annotations

import copy
import time
from collections import Counter

import numpy as np

from .. import ref, rng
from ..kernel import canon
from . import worlds as W
from .common import Context, _safe_call, criterion, jsonl_write
from .invariants import ACCOUNTING_CHECKS, CONTRACT_CHECKS, FAULTS, LIFECYCLE_CHECKS, TransitionChecker, inject
from .policies import POLICIES, make_policy

VERSION = "E2/v1"
FULL = {"counts": {"default": 30, "dense": 10, "ood_chem": 10, "large": 5}, "ticks": 2000,
        "power_worlds_per_config": 2}
PILOT = {"counts": {"default": 6, "dense": 2, "ood_chem": 2, "large": 1}, "ticks": 2000,
         "power_worlds_per_config": 2}
QUICK = {"counts": {"default": 2, "dense": 1}, "ticks": 80, "power_worlds_per_config": 1}
PLANS = {"full": FULL, "pilot": PILOT, "quick": QUICK}
POLICY_SEED_OFFSET = {"random": 17, "chemist": 29}
COVERAGE_MIN = {            # E2.C5, preregistered in PROCEDURES.md (from the documented pilot, with margin)
    "deaths": 300,
    "react_ok": 20_000,
    "agent_reactions_catalysed": 2_000,
    "agent_reactions_endothermic": 5_000,
    "cell_reactions": 1_500_000,
    "cell_reactions_catalysed": 50_000,
    "cell_reactions_endothermic": 500_000,
    "source_atom_units_in": 100_000,
    "heavy_cell_ticks": 500_000,
    "move_blocked_by_heavy_cell": 300,
    "move_conflicts_same_front_cell": 3,
    "energy_cap_agent_ticks": 1,
    "release_ok": 800,
    "apply_heat_ok": 2_000,
    "emit_ok": 5_000,
    "grasp_ok": 2_000,
    "move_ok": 5_000,
}


def fault_tick(seed: int, fault_index: int, ticks: int) -> int:
    """Preregistered earliest injection tick: 5 + hash4(seed, 0, STREAM_LEARNER, 7_000_000 + index) % min(100,
    ticks // 2) (early, while agents are alive); the fault is injected at the first tick >= this one at which it
    is applicable (e.g. a dead agent exists for "resurrection")."""
    h = int(rng.hash4(np, np.uint32(seed & 0xFFFFFFFF), np.int64(0), rng.STREAM_LEARNER,
                      np.uint32(7_000_000 + fault_index)))
    return 5 + h % max(1, min(100, ticks // 2))


def world_task(task: dict) -> dict:
    cfg = W.CONFIGS[task["config"]]
    w = W.generate(task["config"], task["seed"])
    params, state0, info = w["params"], w["state0"], w["info"]
    out = {"world": info, "runs": [], "power": []}
    for pol in POLICIES:
        pseed = (info["seed_used"] + POLICY_SEED_OFFSET[pol]) & 0xFFFFFFFF
        policy = make_policy(pol, cfg, params, pseed)
        chk = TransitionChecker(cfg, params, state0)
        faults = {}
        if task["power"] and pol == "chemist":
            faults = {f: fault_tick(info["seed_used"], j, task["ticks"]) for j, f in enumerate(FAULTS)}
        viol = Counter()
        examples = []
        s = state0
        t0 = time.perf_counter()
        act_hash = __import__("hashlib").sha256()
        for _ in range(task["ticks"]):
            a = np.asarray(policy(s), dtype=np.int32)
            act_hash.update(a.tobytes())
            sn, ev = ref.step(cfg, params, s, a)
            for f in [f for f, tf in faults.items() if int(s["tick"]) >= tf]:
                inj = inject(f, cfg, params, s, sn, ev)
                if inj is None:
                    continue
                c2 = copy.copy(chk)
                c2.coverage = Counter()
                got = c2.check(s, a, inj[0], inj[1])
                need = FAULTS[f]
                out["power"].append({"fault": f, "tick": int(s["tick"]) + 1, "scheduled_tick": faults[f] + 1,
                                     "detected_by": got, "expected": list(need),
                                     "detected": all(n in got for n in need)})
                del faults[f]
            bad = chk.check(s, a, sn, ev)
            for b in bad:
                viol[b] += 1
            if bad and len(examples) < 10:
                examples.append({"tick": int(sn["tick"]), "checks": bad})
            s = sn
        for f, tf in faults.items():
            out["power"].append({"fault": f, "tick": None, "scheduled_tick": tf + 1, "detected_by": [],
                                 "expected": list(FAULTS[f]), "detected": None, "not_applicable": True})
        out["runs"].append({"config": task["config"], "seed": task["seed"], "seed_used": info["seed_used"],
                            "policy": pol, "policy_seed": pseed, "ticks": chk.ticks,
                            "violations": dict(viol), "violation_examples": examples,
                            "coverage": dict(chk.coverage), "final_state_hash": canon.state_hash(s, cfg),
                            "actions_sha256": act_hash.hexdigest(), "alive_at_end": int(s["agent_alive"].sum()),
                            "wall_s": round(time.perf_counter() - t0, 3)})
    return out


def run(ctx: Context) -> dict:
    plan = PLANS[ctx.scale]
    seeds = W.world_seeds("E2", plan["counts"], pilot=ctx.pilot)
    first = {}
    tasks = []
    for name, seed in seeds:
        power = first.get(name, 0) < plan["power_worlds_per_config"]
        first[name] = first.get(name, 0) + 1
        tasks.append({"config": name, "seed": seed, "ticks": plan["ticks"], "power": power})
    ctx.log(f"E2: {len(tasks)} worlds x {len(POLICIES)} policies x {plan['ticks']} ticks on {ctx.procs} procs")
    t0 = time.time()
    res = W.pool_map(_safe_call, [(world_task, t) for t in tasks], ctx.procs)
    ctx.log(f"E2: workers done in {time.time() - t0:.0f} s")
    failures = [r for r in res if "error" in r]
    ok = [r for r in res if "error" not in r]
    runs = [run_ for r in ok for run_ in r["runs"]]
    power = [dict(p, world_seed=r["world"]["seed_used"], config=r["world"]["config"]) for r in ok for p in r["power"]]
    jsonl_write(ctx.path("worlds.jsonl"), [r["world"] for r in ok])
    jsonl_write(ctx.path("runs.jsonl"), runs)
    jsonl_write(ctx.path("power.jsonl"), power)
    jsonl_write(ctx.path("failures.jsonl"), failures)

    viol = Counter()
    cov = Counter()
    for r in runs:
        viol.update(r["violations"])
        for k, v in r["coverage"].items():
            cov[k] = max(cov[k], v) if k.startswith("max_") else cov[k] + v
    n_worlds = len(ok)
    runs_complete = sum(r["ticks"] == plan["ticks"] for r in runs)
    expect_runs = len(tasks) * len(POLICIES)
    injected = [p for p in power if p.get("detected") is not None]
    detected = [p for p in injected if p["detected"]]
    kinds_injected = sorted({p["fault"] for p in injected})
    contract_v = {k: viol.get(k, 0) for k in CONTRACT_CHECKS}
    acct_v = {k: viol.get(k, 0) for k in ACCOUNTING_CHECKS}
    life_v = {k: viol.get(k, 0) for k in LIFECYCLE_CHECKS}
    cov_min = COVERAGE_MIN if ctx.scale == "full" else {}
    cov_short = {k: (cov.get(k, 0), v) for k, v in cov_min.items() if cov.get(k, 0) < v}
    min_worlds = 50 if ctx.scale == "full" else len(tasks)
    criteria = [
        criterion("E2.C1", f">= {min_worlds} admitted worlds, every world run under both policies for "
                           f"{plan['ticks']} ticks without error", {"worlds": min_worlds, "runs": expect_runs},
                  {"worlds": n_worlds, "runs_complete": runs_complete, "failed_units": len(failures)},
                  n_worlds >= min_worlds and runs_complete == expect_runs and not failures),
        criterion("E2.C2", "zero violations of the contract 3.4 invariants (energy and atom balance, non-negativity, "
                           "one alive agent per cell, agents in bounds and off rock, rock holds no matter, no move "
                           "into a solid cell) over every checked transition", 0, contract_v,
                  sum(contract_v.values()) == 0),
        criterion("E2.C3", "zero resource-accounting violations (per-tick energy/atom change equals the tick's "
                           "recorded inputs minus outputs; ledgers equal the events; no matter sink)", 0, acct_v,
                  sum(acct_v.values()) == 0),
        criterion("E2.C4", "zero lifecycle/kinematic rule violations (contract 3.1 consequences)", 0, life_v,
                  sum(life_v.values()) == 0),
        criterion("E2.C5", "coverage: the runs exercised each listed interaction at least the preregistered number "
                           "of times", cov_min, {k: cov.get(k, 0) for k in cov_min}, not cov_short,
                  shortfalls=cov_short),
        criterion("E2.C6", "checker power: every injected fault is detected at its tick by all of its expected "
                           "checks, and every fault kind was injected at least once",
                  {"detected_fraction": 1.0, "kinds": sorted(FAULTS)},
                  {"injected": len(injected), "detected": len(detected), "kinds_injected": kinds_injected},
                  len(injected) > 0 and len(detected) == len(injected) and
                  (kinds_injected == sorted(FAULTS) or ctx.scale == "quick")),      # quick: too short for all kinds
    ]
    metrics = {"worlds": n_worlds, "runs": len(runs), "transitions_checked": int(sum(r["ticks"] for r in runs)),
               "violations_total": int(sum(viol.values())), "violations_by_check": dict(viol),
               "coverage_total": dict(cov), "power_injected": len(injected), "power_detected": len(detected),
               "power_by_fault": {f: [p["detected"] for p in injected if p["fault"] == f] for f in FAULTS},
               "per_config": {}}
    for name in plan["counts"]:
        rr = [r for r in runs if r["config"] == name]
        metrics["per_config"][name] = {"runs": len(rr), "transitions": int(sum(r["ticks"] for r in rr)),
                                       "violations": int(sum(sum(r["violations"].values()) for r in rr)),
                                       "alive_agent_ticks": int(sum(r["coverage"].get("alive_agent_ticks", 0)
                                                                    for r in rr)),
                                       "react_ok": int(sum(r["coverage"].get("react_ok", 0) for r in rr))}
    return {"version": VERSION, "plan": plan, "config": {n: W.CONFIGS[n].to_json() for n in plan["counts"]},
            "seeds": {"rule": "worlds.seed_base('E2', config) + i; gen.generate_admitted seed walk",
                      "generator_seeds": [s for _, s in seeds],
                      "seeds_used": [r["world"]["seed_used"] for r in ok],
                      "policy_seed_rule": "seed_used + {random: 17, chemist: 29}"},
            "metrics": metrics, "criteria": criteria,
            "failures": [{"unit": f.get("arg"), "error": f["error"][-2000:]} for f in failures]}
