"""Paired comparisons between ServeLearnBench conditions (G critique R11): differences are paired per test task
(every condition sees the same official test tasks), with 95% bootstrap CIs resampling test tasks and, when a condition
has several runs, runs. Only full (untruncated) runs whose status is "ok" are used.

Usage: python scripts/slb_stats.py --scenario banking_l1 --pairs swm:notes_consolidated swm:rag swm:blind \
           [--exec ds-flash] [--out results/slb_stats_banking_l1.json]
A condition is "<method>" or "<method>@<learn alias>" (e.g. swm@glm-flash); runs are grouped by (method, learner,
executor). --include-chains adds the complete first phase of each retention chain as one more run.
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


PHASE = "test"  # --phase serving pairs served episodes instead (online performance while learning)


def _per_task(text: str) -> dict[str, dict]:
    per_task: dict[str, dict] = {}
    for line in text.splitlines():
        r = json.loads(line)
        if r.get("phase") == PHASE:
            per_task[r["task_id"]] = {"reward": r["reward"], "category": r["category"], "window": r["window"]}
    return per_task


def load_chain_firsts(scenario: str, exec_alias: str, groups: dict) -> None:
    """A retention chain's first phase is a complete official stream of its first scenario (same learner settings as
    run_slb.py's defaults); it counts as one more run of its method. Only phases that finished (recorded in the
    chain's summary) are used, whatever the chain's final status."""
    for d in sorted((ROOT / "results" / "slb_chain").glob("*")):
        mf, sf = d / "manifest.json", d / "summary.json"
        if not (mf.exists() and sf.exists()):
            continue
        man, summ = json.loads(mf.read_text()), json.loads(sf.read_text())
        tag = f"p1_{scenario}"
        if man.get("chain", [None])[0] != scenario or tag not in summ.get("phases", {}):
            continue
        if man.get("exec_model") != exec_alias or not (d / f"{tag}.jsonl").exists():
            continue
        key = man["method"] + (f"@{man['learn_model']}" if man.get("learn_model") else "")
        groups[key].append(_per_task((d / f"{tag}.jsonl").read_text()))


def load_runs(scenario: str, exec_alias: str, include_chains: bool = False,
              only: str | list[str] = "") -> dict[str, list[dict[str, list[float]]]]:
    """only: if set, keep only run directories whose name starts with one of these prefixes (selection, not statistics)."""
    only = tuple([only] if isinstance(only, str) else only) if only else ()
    groups: dict[str, list] = defaultdict(list)
    if include_chains:
        load_chain_firsts(scenario, exec_alias, groups)
    for d in sorted((ROOT / "results" / "slb").iterdir()):
        if only and not d.name.startswith(only):
            continue
        mf, sf = d / "manifest.json", d / "summary.json"
        if not (mf.exists() and sf.exists()):
            continue
        man, summ = json.loads(mf.read_text()), json.loads(sf.read_text())
        if man.get("scenario") != scenario or man.get("truncated") or summ.get("status") != "ok":
            continue
        if (man.get("exec_model") or "") not in (exec_alias, {"ds-flash": "deepseek-flash"}.get(exec_alias, "")):
            continue
        rf, rz = d / "rows.jsonl", d / "rows.jsonl.gz"
        text = rf.read_text() if rf.exists() else gzip.decompress(rz.read_bytes()).decode()
        per_task = _per_task(text)
        key = man["method"] + (f"@{man['learn_model']}" if man.get("learn_model") else "")
        groups[key].append(per_task)
        if man.get("learn_model") in (None, "ds-flash") or not man.get("learn_model"):
            groups.setdefault(man["method"], [])
            if key != man["method"]:
                groups[man["method"]].append(per_task)
    return groups


def task_means(runs: list[dict], category: str) -> dict[str, list[float]]:
    out: dict[str, list[float]] = defaultdict(list)
    for run in runs:
        for t, v in run.items():
            if category == "all" or v["category"] == category:
                out[t].append(v["reward"])
    return out


def paired(a_runs, b_runs, category: str, n_boot: int = 4000, seed: int = 0) -> dict:
    A, B = task_means(a_runs, category), task_means(b_runs, category)
    tasks = sorted(set(A) & set(B))
    if not tasks:
        return {"n_tasks": 0}
    rng = random.Random(seed)

    def stat(ts, ra, rb):
        return 100 * sum((sum(ra[t]) / len(ra[t])) - (sum(rb[t]) / len(rb[t])) for t in ts) / len(ts)

    point = stat(tasks, A, B)
    boots = []
    for _ in range(n_boot):
        ts = [rng.choice(tasks) for _ in tasks]
        drawn = sorted(set(ts))  # sorted: set order varies between processes (hash seed), so the CI did too
        ra = {t: [rng.choice(A[t]) for _ in A[t]] for t in drawn}
        rb = {t: [rng.choice(B[t]) for _ in B[t]] for t in drawn}
        boots.append(stat(ts, ra, rb))
    boots.sort()
    lo, hi = boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]
    mean_a = 100 * sum(sum(A[t]) / len(A[t]) for t in tasks) / len(tasks)
    mean_b = 100 * sum(sum(B[t]) / len(B[t]) for t in tasks) / len(tasks)
    return {"n_tasks": len(tasks), "runs_a": len(a_runs), "runs_b": len(b_runs), "a": round(mean_a, 1),
            "b": round(mean_b, 1), "diff": round(point, 1), "ci95": [round(lo, 1), round(hi, 1)]}


def between_run_sd(runs: list[dict], category: str) -> float | None:
    if len(runs) < 2:
        return None
    vals = []
    for run in runs:
        xs = [v["reward"] for v in run.values() if category == "all" or v["category"] == category]
        if xs:  # frozen-memory runs (transplants) have no serving rows
            vals.append(100 * sum(xs) / len(xs))
    if len(vals) < 2:
        return None
    m = sum(vals) / len(vals)
    return round((sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5, 2)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default="banking_l1")
    p.add_argument("--exec", default="ds-flash")
    p.add_argument("--pairs", nargs="+", required=True)
    p.add_argument("--out", default="")
    p.add_argument("--include-chains", action="store_true",
                   help="also count complete first phases of retention chains (results/slb_chain)")
    p.add_argument("--phase", default="test", choices=["test", "serving"],
                   help="serving: pair the served episodes (same stream for every method) = online performance")
    p.add_argument("--merge", nargs="*", default=[],
                   help="FROM=INTO: count group FROM as runs of INTO (e.g. scoped and unscoped notes are the same "
                        "method on a single-scenario stream)")
    p.add_argument("--only", nargs="*", default=[], help="use only run directories whose name starts with this prefix, e.g. "
                   "slb_b2eq_ for the equal-budget replication")
    a = p.parse_args()
    global PHASE
    PHASE = a.phase
    groups = load_runs(a.scenario, a.exec, a.include_chains, a.only)
    for m in a.merge:
        src, dst = m.split("=")
        groups[dst] = groups.get(dst, []) + groups.pop(src, [])
    res: dict = {"scenario": a.scenario, "exec": a.exec, "phase": a.phase, "only": a.only, "groups": {k: len(v) for k, v in groups.items()},
                 "between_run_sd_hidden": {k: between_run_sd(v, "hidden") for k, v in groups.items()},
                 "pairs": {}}
    for pr in a.pairs:
        x, y = pr.split(":")
        if x not in groups or y not in groups:
            res["pairs"][pr] = {"missing": [g for g in (x, y) if g not in groups]}
            continue
        res["pairs"][pr] = {c: paired(groups[x], groups[y], c) for c in ("hidden", "fully_specified")}
    txt = json.dumps(res, indent=1)
    print(txt)
    if a.out:
        Path(a.out).write_text(txt)


if __name__ == "__main__":
    main()
