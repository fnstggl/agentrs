"""experiments/swm3/arch/compare.py [--block N] [--json OUT] <base arm> <arm> [<arm> ...]

Paired comparison of cached fast-loop arms (experiments/swm3/arch/check.sh). An arm is the set of runs
results/swm3/arch/<arm>_<fixture>/ ; fixtures present in both arms are paired. Per arm: mean reward per fixture, the
learning curve (reward by blocks of N instances: mean and spread across the runs), correct answers and actions per
instance where the task has them, learner sessions, cost per instance (executor / learner), wall-clock. Per arm
against the base arm: paired difference of the per-fixture means, and per-instance paired difference with its
standard error. Aggregate numbers only; no trace content is printed.
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "results" / "swm3" / "arch"


def load_run(d: Path) -> dict | None:
    fs = glob.glob(str(d / "clbench" / "*" / "traces" / "*" / "run_0000.json"))
    if not fs:
        return None
    r = json.load(open(fs[0]))
    outs = r.get("instance_outcomes") or (r.get("result") or {}).get("instance_outcomes") or []
    if not outs:
        return None
    per = {}
    for it in r.get("interactions", []):
        per[it["query"]["instance_id"]] = per.get(it["query"]["instance_id"], 0) + 1
    u = (r.get("execution") or {}).get("usage") or {}
    arts = glob.glob(str(d / "clbench" / "*" / "traces" / "*" / "artifacts" / "run_0000" / "artifacts.json"))
    a = json.load(open(arts[0])) if arts else {}
    sessions = a.get("learn_sessions") or []
    return {"ids": [o["instance_id"] for o in outs], "reward": [float(o["reward"]) for o in outs],
            "success": [bool(o.get("success")) for o in outs], "steps": [per.get(o["instance_id"], 0) for o in outs],
            "status": r.get("status"), "wall": (r.get("execution") or {}).get("wall_duration_seconds"),
            "cost_act": (u.get("respond") or {}).get("cost_usd", 0.0), "cost_learn": (u.get("observe") or {}).get("cost_usd", 0.0),
            "sessions": len(sessions), "sessions_no_write": sum(1 for s in sessions if not s.get("ops")),
            "learn_calls": sum(x.get("calls", 0) for s in sessions for x in s.get("usage_attempts", [])),
            "entries": (a.get("stores") or {}).get("entries"), "tokens": (a.get("stores") or {}).get("tokens"),
            "why": [w for s in sessions for w in s.get("why", [])]}


def arm_runs(arm: str) -> dict[str, dict]:
    out = {}
    for d in sorted(ROOT.glob(arm + "_*")):
        fx = d.name[len(arm) + 1:]
        if "_" in fx:
            continue
        r = load_run(d)
        if r:
            out[fx] = r
    return out


def ms(xs: list[float]) -> str:
    return f"{st.mean(xs):.3f}" + (f" ±{st.stdev(xs):.3f}" if len(xs) > 1 else "") if xs else "-"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", type=int, default=0)
    ap.add_argument("--json", default="")
    ap.add_argument("arms", nargs="+")
    a = ap.parse_args()
    runs = {arm: arm_runs(arm) for arm in a.arms}
    base = a.arms[0]
    summary = {}
    for arm in a.arms:
        R = runs[arm]
        if not R:
            print(f"{arm}: no completed runs")
            continue
        n = min(len(r["reward"]) for r in R.values())
        blk = a.block or max(1, n // 6)
        means = [st.mean(r["reward"]) for r in R.values()]
        curve = []
        for i in range(0, n, blk):
            curve.append([st.mean(r["reward"][i:i + blk]) for r in R.values()])
        inst = sum(len(r["reward"]) for r in R.values())
        row = {"runs": len(R), "instances_per_run": n, "mean_reward": round(st.mean(means), 4),
               "sd_across_runs": round(st.stdev(means), 4) if len(means) > 1 else None,
               "per_run": {k: round(st.mean(r["reward"]), 4) for k, r in R.items()},
               "curve_block": blk, "curve_mean": [round(st.mean(c), 3) for c in curve],
               "curve_sd": [round(st.stdev(c), 3) if len(c) > 1 else None for c in curve],
               "correct": sum(sum(r["success"]) for r in R.values()), "instances": inst,
               "actions_per_instance": round(sum(sum(r["steps"]) for r in R.values()) / inst, 2),
               "learner_sessions_per_run": round(st.mean(r["sessions"] for r in R.values()), 1),
               "sessions_without_write": sum(r["sessions_no_write"] for r in R.values()),
               "cost_per_instance_act": round(sum(r["cost_act"] for r in R.values()) / inst, 5),
               "cost_per_instance_learn": round(sum(r["cost_learn"] for r in R.values()) / inst, 5),
               "cost_total": round(sum(r["cost_act"] + r["cost_learn"] for r in R.values()), 4),
               "wall_s_max": round(max(r["wall"] or 0 for r in R.values())),
               "store_entries": {k: r["entries"] for k, r in R.items()}}
        print(f"\n== {arm}: {len(R)} runs x {n} instances | reward {ms(means)} | per run {row['per_run']}")
        print(f"   curve (blocks of {blk}): " + "  ".join(f"{m:.2f}±{s:.2f}" if s is not None else f"{m:.2f}"
                                                         for m, s in zip(row["curve_mean"], row["curve_sd"])))
        print(f"   correct {row['correct']}/{inst} | actions/instance {row['actions_per_instance']} | learner sessions/run "
              f"{row['learner_sessions_per_run']} ({row['sessions_without_write']} wrote nothing) | cost/instance "
              f"${row['cost_per_instance_act']:.5f} + ${row['cost_per_instance_learn']:.5f} | total ${row['cost_total']} | "
              f"wall {row['wall_s_max']} s (runs concurrent)")
        if arm != base and runs[base]:
            common = [k for k in R if k in runs[base]]
            if common:
                dm = [st.mean(R[k]["reward"]) - st.mean(runs[base][k]["reward"]) for k in common]
                di = [x - y for k in common for x, y in zip(R[k]["reward"], runs[base][k]["reward"])]
                se = st.stdev(di) / len(di) ** 0.5 if len(di) > 1 else 0.0
                row["vs_base"] = {"paired_runs": len(common), "diff_mean": round(st.mean(dm), 4),
                                  "diff_per_run": [round(x, 4) for x in dm], "per_instance_se": round(se, 4)}
                print(f"   vs {base}: {st.mean(dm):+.3f} (per run {[round(x, 3) for x in dm]}; per-instance s.e. {se:.3f}, "
                      f"{sum(1 for x in dm if x > 0)}/{len(dm)} runs higher)")
        summary[arm] = row
    if a.json:
        Path(a.json).write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
