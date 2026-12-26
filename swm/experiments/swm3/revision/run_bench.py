"""Main comparison: every arm on the SAME seeded streams of every condition (CPU only, multiprocessing).

    PYTHONPATH=src python3 experiments/swm3/revision/run_bench.py --streams 100 --seed0 100000 \
        --priors results/swm3/revision/meta_priors_k80.json --out results/swm3/revision/main

Writes ``<out>_records.jsonl`` (one record per arm x stream) and ``<out>_summary.json`` (per arm x condition means
with 95% bootstrap CIs, paired differences BMRE - baselines, ECE). See PREREG.md for the protocol.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRACK = HERE.parents[2]
sys.path.insert(0, str(TRACK / "src"))
sys.path.insert(0, str(HERE))

from arms import BMREArm, BOCPDArm, SWMArm, fit_initial_rule  # noqa: E402
from diagnosis_bench import CONDITIONS, SCHEMA, T_TOTAL, W, World  # noqa: E402
from metrics import (EXCEPTION_CONDS, STABLE_MECH, accuracy, action_class, arm_action, bootstrap,  # noqa: E402
                     cause_correct, component_correct, ece, h3_commits, paired_diff)
from swm2.revision.hypotheses import primary_cause  # noqa: E402
from swm2.revision.priors import Priors  # noqa: E402

ARMS = ("swm_diagnose", "bocpd_raw", "bocpd_robust", "bmre_full", "bmre_noprobe", "bmre_noprior")
ADAPT = {"exception": "exc", "exception_noise": "exc", "cat_exception": "exc", "hard_conj_exception": "exc",
         "misspecified": "full", "abrupt": "full", "gradual": "full", "recurring": "full", "cat_change": "full"}


def make_arm(name: str, world: World, rule, priors_full: Priors | None):
    init = world.initial_rows()
    probes = world.probe_set()
    if name == "swm_diagnose":
        return SWMArm(SCHEMA, init, rule)
    if name == "bocpd_raw":
        return BOCPDArm(SCHEMA, init, rule, robust=False)
    if name == "bocpd_robust":
        return BOCPDArm(SCHEMA, init, rule, robust=True)
    if name == "bmre_full":
        return BMREArm(name, SCHEMA, init, rule, priors_full or Priors(), probes, use_probes=True)
    if name == "bmre_noprobe":
        return BMREArm(name, SCHEMA, init, rule, priors_full or Priors(), probes, use_probes=False)
    if name == "bmre_noprior":
        return BMREArm(name, SCHEMA, init, rule, Priors(), probes, use_probes=True)
    raise KeyError(name)


def in_exception(cond: str):
    if cond == "hard_conj_exception":
        return lambda x: x["region"] == "w" and x["channel"] == "phone"
    return lambda x: x["flag"] == "1"


def run_arm(world: World, rule, name: str, priors_full: Priors | None, test_cache: dict) -> dict:
    cond = world.cond.name
    tr = world.truth
    arm = make_arm(name, world, rule, priors_full)
    oracle = world.probe_oracle() if world.cond.probes else None
    err = oerr = 0
    adapt_t = None
    adapt_kind = ADAPT.get(cond)
    onset = tr["onset"]
    a_onset = tr.get("adapt_onset", onset)  # gradual: the end of the drift
    t_end_adapt = tr.get("t2", T_TOTAL) if cond == "recurring" else T_TOTAL
    probes_at = None
    t0 = time.time()
    for t, x, yo, src, y in world.stream[W:]:
        p = arm.predict(x, t)
        err += int((p >= 0.5) != (y == 1))
        oerr += int((world.p_true(x, t) >= 0.5) != (y == 1))
        if oracle is not None:
            oracle.t = t
        arm.observe(t, x, yo, src, oracle)
        if adapt_kind and adapt_t is None and t >= a_onset and (t - a_onset) % 10 == 0 and t < t_end_adapt:
            key = (t, adapt_kind)
            if key not in test_cache:
                where = in_exception(cond) if adapt_kind == "exc" else None
                test_cache[key] = world.test_set(t + 1, 100, where=where, tag=adapt_kind)
            acc = accuracy(arm.predict, test_cache[key], t + 1)
            if acc is not None and acc >= (0.9 if adapt_kind == "exc" else 0.95):
                adapt_t = t
                probes_at = arm.probes_used
    secs = time.time() - t0
    diag = arm.diagnosis()
    commits = [dict(c) for c in arm.commits]
    rec: dict = {"cond": cond, "seed": world.seed, "arm": name, "truth": tr["cause"], "family": tr["family"],
                 "diag": diag["cause"], "p": diag.get("p"), "committed": bool(diag.get("committed")),
                 "t_diag": diag.get("t"), "kind": diag.get("kind"), "n_commits": len(commits),
                 "probes": arm.probes_used, "secs": round(secs, 3), "errors": err, "oracle_errors": oerr,
                 "regret": err - oerr}
    rec["correct"] = cause_correct(name, diag, tr["cause"], commits)
    rec["action"] = arm_action(diag)
    rec["action_correct"] = rec["action"] == action_class(tr["cause"])
    last = commits[-1]["cause"] if commits else diag["cause"]
    rec["final_diag"] = last
    rec["final_correct"] = cause_correct(name, {"cause": last, "committed": bool(commits),
                                                "kind": diag.get("kind")}, tr["cause"])
    rec["both"] = None
    if tr["cause"] == "H2+H4":
        causes = {p for c in commits for p in str(c.get("cause")).split("+")}
        rec["both"] = {"H2", "H4"} <= causes
    if cond in EXCEPTION_CONDS:
        rec["noise_attr"] = primary_cause(diag["cause"]) in ("H0", "H4")
    h3 = h3_commits(name, commits)
    if cond in STABLE_MECH:
        rec["false_change"] = bool(h3)
    if world.cond.change:
        hit = [c for c in h3 if (c.get("t") or 0) >= onset - 5]
        rec["false_alarm_before"] = any((c.get("t") or 0) < onset - 5 for c in h3)
        rec["detected"] = bool(hit)
        rec["delay"] = (hit[0]["t"] - onset) if hit else None
        rec["delay_censored"] = (hit[0]["t"] - onset) if hit else (T_TOTAL - onset)
    rec["component_correct"] = component_correct(cond, world, name, commits)
    # retention
    if cond in EXCEPTION_CONDS:
        pred = in_exception(cond)
        out = world.test_set(T_TOTAL - 1, 200, where=lambda x: not pred(x), tag="ret_out")
        inn = world.test_set(T_TOTAL - 1, 100, where=pred, tag="ret_in")
        f = arm.model_at(T_TOTAL - 1)
        rec["retention"] = accuracy(f, out, T_TOTAL - 1)
        rec["exception_acc"] = accuracy(f, inn, T_TOTAL - 1)
    elif cond in ("abrupt", "gradual", "cat_change", "hard_slow_drift", "recurring"):
        tq = (tr["onset"] + tr["t2"]) // 2 if cond == "recurring" else max(W, tr["onset"] - 30)
        cases = world.test_set(tq, 200, tag="ret_old")
        rec["retention"] = accuracy(arm.model_at(tq), cases, tq)
        rec["retention_t"] = tq
    if adapt_kind:
        rec["recovered"] = adapt_t is not None
        horizon = t_end_adapt - a_onset
        rec["adapt_cost"] = (adapt_t - a_onset + (probes_at or 0)) if adapt_t is not None else horizon + arm.probes_used
    rec["commits"] = [{k: v for k, v in c.items() if k in ("t", "cause", "p", "kind", "predicate", "t0", "scope",
                                                            "new_thr", "new_rule", "reactivated", "feature",
                                                            "values", "t_change")} for c in commits]
    return rec


def run_stream(task) -> list[dict]:
    cond, seed, arms, priors_state = task
    world = World(cond, seed)
    rule = fit_initial_rule(world.initial_rows(), SCHEMA)
    pf = Priors.from_state(priors_state) if priors_state else None
    cache: dict = {}
    out = []
    for a in arms:
        r = run_arm(world, rule, a, pf, cache)
        r["initial_rule"] = rule.key()
        out.append(r)
    return out


def summarize(records: list[dict], arms, conds) -> dict:
    by = {}
    for r in records:
        by.setdefault((r["arm"], r["cond"]), []).append(r)
    metrics = ["correct", "action_correct", "final_correct", "noise_attr", "false_change", "detected", "delay",
               "delay_censored", "component_correct", "retention", "exception_acc", "adapt_cost", "recovered",
               "regret", "probes", "both", "false_alarm_before", "committed"]
    out: dict = {"per_cell": {}, "pooled": {}, "paired": {}, "ece": {}}
    for a in arms:
        for c in conds:
            rs = by.get((a, c), [])
            cell = {"n": len(rs)}
            for m in metrics:
                xs = [float(r[m]) for r in rs if r.get(m) is not None]
                if xs:
                    mean, lo, hi = bootstrap(xs)
                    cell[m] = {"mean": round(mean, 4), "lo": round(lo, 4), "hi": round(hi, 4), "n": len(xs)}
            out["per_cell"][f"{a}|{c}"] = cell
        rs = [r for r in records if r["arm"] == a]
        pooled = {}
        for m in metrics:
            xs = [float(r[m]) for r in rs if r.get(m) is not None]
            if xs:
                mean, lo, hi = bootstrap(xs)
                pooled[m] = {"mean": round(mean, 4), "lo": round(lo, 4), "hi": round(hi, 4), "n": len(xs)}
        out["pooled"][a] = pooled
        e, n = ece(rs)
        out["ece"][a] = {"ece": None if e is None else round(e, 4), "n": n,
                         "mean_p": round(sum(r["p"] for r in rs if r.get("p") is not None) / max(1, n), 4),
                         "acc_with_p": round(sum(r["correct"] for r in rs if r.get("p") is not None) / max(1, n), 4)}
    # paired differences: bmre_full - each other arm, pooled over streams (keyed by cond, seed)
    for m in ("correct", "action_correct", "noise_attr", "false_change", "regret", "component_correct",
              "retention", "adapt_cost"):
        ref = {(r["cond"], r["seed"]): r.get(m) for r in records if r["arm"] == "bmre_full"}
        for a in arms:
            if a == "bmre_full":
                continue
            oth = {(r["cond"], r["seed"]): r.get(m) for r in records if r["arm"] == a}
            mean, lo, hi = paired_diff({k: (None if v is None else float(v)) for k, v in ref.items()},
                                       {k: (None if v is None else float(v)) for k, v in oth.items()})
            if mean is not None:
                out["paired"][f"bmre_full-{a}|{m}"] = {"mean": round(mean, 4), "lo": round(lo, 4),
                                                       "hi": round(hi, 4)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", type=int, default=100)
    ap.add_argument("--seed0", type=int, default=100000)
    ap.add_argument("--conds", default=",".join(CONDITIONS))
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--priors", default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(TRACK / "results" / "swm3" / "revision" / "main"))
    a = ap.parse_args()
    conds = a.conds.split(",")
    arms = a.arms.split(",")
    pstate = json.loads(Path(a.priors).read_text())["priors_state"] if a.priors else None
    tasks = [(c, a.seed0 + k, arms, pstate) for c in conds for k in range(a.streams)]
    t0 = time.time()
    records: list[dict] = []
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with Pool(a.workers) as pool, open(f"{a.out}_records.jsonl", "w") as fh:
        for k, rs in enumerate(pool.imap_unordered(run_stream, tasks, chunksize=2)):
            for r in rs:
                fh.write(json.dumps(r) + "\n")
            records += rs
            if (k + 1) % 100 == 0:
                print(f"{k + 1}/{len(tasks)} streams, {time.time() - t0:.0f}s", flush=True)
    summ = summarize(records, arms, conds)
    summ["meta"] = {"streams_per_condition": a.streams, "seed0": a.seed0, "conditions": conds, "arms": arms,
                    "priors": a.priors, "wall_seconds": round(time.time() - t0, 1), "T": T_TOTAL, "W": W,
                    "cpu_seconds_by_arm": {ar: round(sum(r["secs"] for r in records if r["arm"] == ar), 1)
                                           for ar in arms}}
    Path(f"{a.out}_summary.json").write_text(json.dumps(summ, indent=1))
    print(f"done: {len(records)} records in {time.time() - t0:.0f}s -> {a.out}_summary.json")


if __name__ == "__main__":
    main()
