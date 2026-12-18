"""ConceptARC analysis (counts only). Arms are given as LABEL=run1+run2 (several runs = repeats, averaged per task).

    analyze_ca.py --base fresh=dev_fresh_r0+dev_fresh_r1 --arm cl8@GA=dev_clGA08 ... [--out results/...json]

An arm label ending in @GA / @GB names the half of the experience behind it: DEV tasks of that half are level B
(familiar concept group), of the other half level C (unfamiliar group). Paired differences against the base arm,
per task, with a bootstrap over tasks clustered by concept group.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
from collections import defaultdict
from pathlib import Path

RUNS = Path("/home/user/carc/ca")
METRICS = ["any3", "top1", "solved", "calls", "usd", "tout", "zero_call", "verified", "pcv"]


def per_task(runs: list[str]) -> dict[str, dict[str, float]]:
    acc: dict[str, list[dict]] = defaultdict(list)
    for r in runs:
        for line in (RUNS / r / "records.jsonl").read_text().splitlines():
            x = json.loads(line)
            acc[x["tid"]].append(x)
    out = {}
    for tid, xs in acc.items():
        out[tid] = {"group": xs[0]["group"], "half": xs[0]["half"],
                    "any3": st.mean(sum(x["any3"]) / len(x["any3"]) for x in xs),
                    "top1": st.mean(sum(x["top1"]) / len(x["top1"]) for x in xs),
                    "solved": st.mean(float(x["solved"]) for x in xs),
                    "calls": st.mean(x["calls"] for x in xs), "usd": st.mean(x["usd"] for x in xs),
                    "tout": st.mean(x["tout"] for x in xs),
                    "zero_call": st.mean(float(x["calls"] == 0 and x["verified"]) for x in xs),
                    "verified": st.mean(float(x["verified"]) for x in xs),
                    # per-call verified rate (share of model calls yielding a demo-verified program); zero-call = 1
                    "pcv": st.mean((x.get("n_verified") or 0) / x["n_tried"] if x.get("n_tried") else
                                   (1.0 if x["verified"] else 0.0) for x in xs),
                    "paths": [x["path"] for x in xs], "n": len(xs)}
    return out


def boot(diffs: dict[str, float], groups: dict[str, str], n: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    by = defaultdict(list)
    for t, d in diffs.items():
        by[groups[t]].append(d)
    gs = sorted(by)
    rng = random.Random(seed)
    means = []
    for _ in range(n):
        pick = [x for g in (rng.choice(gs) for _ in gs) for x in by[g]]
        means.append(sum(pick) / len(pick))
    means.sort()
    m = sum(diffs.values()) / len(diffs)
    return m, means[int(0.025 * n)], means[int(0.975 * n)]


def summary(T: dict[str, dict], tids: list[str]) -> dict[str, float]:
    return {m: round(st.mean(T[t][m] for t in tids), 4) for m in METRICS} | {"n": len(tids)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--arm", action="append", default=[])
    p.add_argument("--out", default="")
    a = p.parse_args()
    bl, br = a.base.split("=")
    B = per_task(br.split("+"))
    res = {"base": {"label": bl, "runs": br, "all": summary(B, sorted(B))}, "arms": []}
    print(f"{bl}: {res['base']['all']}")
    for spec in a.arm:
        lab, runs = spec.split("=")
        A = per_task(runs.split("+"))
        common = sorted(set(A) & set(B))
        half = lab.split("@")[1] if "@" in lab else None
        levels = {"all": common}
        if half:
            levels["B_same_half"] = [t for t in common if A[t]["half"] == half]
            levels["C_other_half"] = [t for t in common if A[t]["half"] != half]
        row = {"label": lab, "runs": runs, "levels": {}}
        for lv, tids in levels.items():
            if not tids:
                continue
            d = {"arm": summary(A, tids), "base": summary(B, tids)}
            groups = {t: A[t]["group"] for t in tids}
            for m in ("any3", "top1", "calls", "usd", "tout", "zero_call", "pcv"):
                mm, lo, hi = boot({t: A[t][m] - B[t][m] for t in tids}, groups)
                d[f"d_{m}"] = [round(mm, 4), round(lo, 4), round(hi, 4)]
            d["worse_any3"] = [t for t in tids if A[t]["any3"] < B[t]["any3"] - 1e-9]
            d["better_any3"] = [t for t in tids if A[t]["any3"] > B[t]["any3"] + 1e-9]
            d["paths"] = dict(sorted({p_: sum(A[t]["paths"].count(p_) for t in tids)
                                      for p_ in ("episode", "search", "llm", "none")}.items()))
            row["levels"][lv] = d
            print(f"{lab:14s} {lv:13s} n={len(tids):2d} any3 {d['arm']['any3']:.3f} (base {d['base']['any3']:.3f}) "
                  f"d={d['d_any3']}  calls {d['arm']['calls']:.2f} (base {d['base']['calls']:.2f}) d={d['d_calls']}  "
                  f"pcv {d['arm']['pcv']:.3f} (base {d['base']['pcv']:.3f}) d={d['d_pcv']}  zero-call {d['arm']['zero_call']:.2f}")
        res["arms"].append(row)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
