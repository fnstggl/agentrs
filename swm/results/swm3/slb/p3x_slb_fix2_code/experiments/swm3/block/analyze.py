"""experiments/swm3/block/analyze.py <results dir> [--also DIR ...] [--block 12] [--resamples 10000]

The pre-registered table of the block-learner measurement (results/swm3/slb/p3x_slb_block_PREREG.md), from the rows
written by experiments/swm3/slb/run.py: per arm Hidden / Fully Specified score (x100, frozen test tasks), own
actions, executor turns, executor prompt tokens and executor cost per test task; the serving learning curve by
block (hidden and fully specified separately); learner cost per serving task; and paired differences between arms
on the same test tasks with bootstrap CIs (resampling tasks, 10,000 resamples, fixed seed). ``--also`` joins rows
of other result directories (same test tasks; e.g. a diagnostic arm run separately). Writes block_report.json and
prints the table. Reads result rows only (category labels are evaluator-side and are used here, never by a system).
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import random
from pathlib import Path
from typing import Any

CATS = ("hidden", "fully_specified")
SEED = 20261212


def load(dirs: list[str]) -> tuple[dict[tuple[str, str], dict], dict[str, list[dict]], int]:
    rows: dict[tuple[str, str], dict] = {}
    serving: dict[str, list[dict]] = {}
    bad = 0
    for d in dirs:
        for p in sorted(glob.glob(str(Path(d) / "rows_shard*.jsonl"))):
            for line in open(p):
                r = json.loads(line)
                if r.get("status") == "ok":
                    rows[(r["arm"], r["ref"])] = r
                else:
                    bad += 1
        for p in sorted(glob.glob(str(Path(d) / "serving_*.jsonl"))):
            for line in open(p):
                r = json.loads(line)
                serving.setdefault(r["arm"], []).append(r)
    return rows, serving, bad


def mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def rnd(x: float | None, n: int = 4) -> float | None:
    return None if x is None else round(x, n)


def cost(r: dict, role: str | None = None, learner: bool = False) -> float:
    tot = 0.0
    for k, u in (r.get("usage") or {}).items():
        if k == "learner_total":
            continue
        if role is not None and k != role:
            continue
        if learner and not k.startswith("learner"):
            continue
        tot += float(u.get("cost_usd", 0.0))
    return tot


def boot(diffs: list[float], n: int, seed: int = SEED) -> list[float] | None:
    if not diffs:
        return None
    rng = random.Random(seed)
    m = len(diffs)
    bs = sorted(sum(diffs[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return [round(sum(diffs) / m, 4), round(bs[int(0.025 * n)], 4), round(bs[int(0.975 * n) - 1], 4), m]


def boot_ratio(pairs: list[tuple[float, float]], n: int, seed: int = SEED) -> list[float] | None:
    """Relative change of the mean: mean(x) / mean(y) - 1, bootstrap over tasks."""
    if not pairs or not sum(b for _, b in pairs):
        return None
    rng = random.Random(seed)
    m = len(pairs)
    bs = []
    for _ in range(n):
        smp = [pairs[rng.randrange(m)] for _ in range(m)]
        den = sum(b for _, b in smp)
        if den:
            bs.append(sum(a for a, _ in smp) / den - 1.0)
    bs.sort()
    pt = sum(a for a, _ in pairs) / sum(b for _, b in pairs) - 1.0
    return [round(pt, 4), round(bs[int(0.025 * len(bs))], 4), round(bs[int(0.975 * len(bs)) - 1], 4), m]


METRICS = {"own_actions": lambda r: float(r.get("own_actions") or 0),
           "exec_turns": lambda r: float(r.get("exec_turns") or 0),
           "exec_prompt_tokens": lambda r: float(r.get("exec_prompt_tokens") or 0),
           "exec_cost_usd": lambda r: cost(r, "executor")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--also", nargs="*", default=[])
    ap.add_argument("--block", type=int, default=12)
    ap.add_argument("--resamples", type=int, default=10000)
    a = ap.parse_args()
    rows, serving, bad = load([a.out, *a.also])
    arms = sorted({k[0] for k in rows})
    per_arm: dict[str, Any] = {}
    for arm in arms:
        rs = [r for (x, _), r in rows.items() if x == arm]
        sv = sorted(serving.get(arm, []), key=lambda r: (r["window"], r["pos"]))
        curve = []
        for b in range(0, len(sv), a.block):
            blk = sv[b:b + a.block]
            curve.append({"block": b // a.block + 1, "n": len(blk),
                          **{c: rnd(mean([r["score"] for r in blk if r["category"] == c]), 3) for c in CATS},
                          **{f"n_{c}": sum(1 for r in blk if r["category"] == c) for c in CATS},
                          "rules_tokens": rnd(mean([float(r.get("rules_tokens") or 0) for r in blk]), 1)})
        per_arm[arm] = {
            "n_test": len(rs),
            **{f"score_{c}": rnd(100 * m, 2) if (m := mean([r["score"] for r in rs if r["category"] == c])) is not None
               else None for c in CATS},
            **{f"n_{c}": sum(1 for r in rs if r["category"] == c) for c in CATS},
            "score_all": rnd(100 * (mean([r["score"] for r in rs]) or 0.0), 2),
            **{k: rnd(mean([f(r) for r in rs]), 6 if "cost" in k else 2) for k, f in METRICS.items()},
            "skill_actions": rnd(mean([float(r.get("skill_actions") or 0) for r in rs]), 2),
            "actions": rnd(mean([float(r.get("actions") or 0) for r in rs]), 2),
            "rules_tokens": rnd(mean([float(r.get("rules_tokens") or 0) for r in rs]), 1),
            "finished": rnd(mean([float(bool(r.get("finished"))) for r in rs]), 3),
            "serving": {"n": len(sv), "mean_score": rnd(mean([r["score"] for r in sv])),
                        **{f"mean_{c}": rnd(mean([r["score"] for r in sv if r["category"] == c])) for c in CATS},
                        "executor_cost_usd": rnd(sum(cost(r, "executor") for r in sv), 4),
                        "learner_cost_usd": rnd(sum(cost(r, learner=True) for r in sv), 4),
                        "learner_cost_per_task_usd": rnd(sum(cost(r, learner=True) for r in sv) / len(sv), 6)
                        if sv else None,
                        "block_learner_cost_usd": rnd(sum(cost(r, "learner_L2B") for r in sv), 4),
                        "curve": curve}}
    pairs: dict[str, Any] = {}
    for x, y in itertools.permutations(arms, 2):
        common = sorted(ref for (arm, ref) in rows if arm == x and (y, ref) in rows)
        for c in (*CATS, "all"):
            refs = [r for r in common if c == "all" or rows[(x, r)]["category"] == c]
            pairs[f"{x}-{y}:score_{c}"] = boot([100 * (rows[(x, r)]["score"] - rows[(y, r)]["score"]) for r in refs],
                                               a.resamples)
        for k, f in METRICS.items():
            pairs[f"{x}-{y}:{k}"] = boot([f(rows[(x, r)]) - f(rows[(y, r)]) for r in common], a.resamples)
        pairs[f"{x}-{y}:own_actions_rel"] = boot_ratio(
            [(METRICS["own_actions"](rows[(x, r)]), METRICS["own_actions"](rows[(y, r)])) for r in common],
            a.resamples)
    report = {"out": a.out, "also": a.also, "non_ok_rows": bad, "resamples": a.resamples, "seed": SEED,
              "per_arm": per_arm, "paired_ci95": pairs,
              "note": "scores x100 over frozen test tasks; pairs are x minus y on the same test tasks: "
                      "[mean, lo, hi, n tasks], percentile bootstrap over tasks"}
    Path(a.out, "block_report.json").write_text(json.dumps(report, indent=1))
    print(f"{'arm':8} {'n':>3} {'Hidden':>7} {'FS':>7} {'own':>6} {'turns':>6} {'prompt':>8} {'$exec/task':>11} "
          f"{'rules':>6} | serving: mean hidden FS  $learner/task")
    for arm, v in per_arm.items():
        s = v["serving"]
        print(f"{arm:8} {v['n_test']:3d} {v['score_hidden']!s:>7} {v['score_fully_specified']!s:>7} "
              f"{v['own_actions']!s:>6} {v['exec_turns']!s:>6} {v['exec_prompt_tokens']!s:>8} "
              f"{v['exec_cost_usd']!s:>11} {v['rules_tokens']!s:>6} | {s['mean_score']} {s['mean_hidden']} "
              f"{s['mean_fully_specified']} {s['learner_cost_per_task_usd']}")
        if s["curve"]:
            print("         curve hidden: " + " ".join(f"{c['hidden']}({c['n_hidden']})" for c in s["curve"]))
            print("         curve FS    : " + " ".join(f"{c['fully_specified']}({c['n_fully_specified']})"
                                                       for c in s["curve"]))
    for k, v in pairs.items():
        if v is not None and (":score_" in k or k.endswith("own_actions_rel")):
            print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
