"""Per-episode behaviour of each arm on stored evaluation episodes (experience stores written by eval_families.py).

Measures (means per episode, by arm and family):
  all         invalid calls (failure class "invalid")
  mech        submits (any submit call), measurements before the first fit (all of them if it never fits), distinct
              hypothesised forms fitted, achieved given a submission
  workshop    inspect actions
  servicelab  inspect actions, failed actions (failure class "failed"), and three measures of ignoring feedback:
              stale repeats - an exact call (name + arguments) that already failed in this episode, retried with no
                successful state change (failure class "none") since it failed;
              stale repeats, R8 definition - as reported in R8: reset only by positive reward, and invalid / noop
                calls count as failures (over-counts: retrying after installing a missing prerequisite is legitimate);
              incompatible retries - an exact call already answered "incompatible with this environment" (always futile)

Episode ids are "<lifetime>/<arm>-<family>-<seed>-r<rep>".

    python behaviour_report.py --stores A/experience.sqlite [...] [--arms frozen,sw25] --md OUT.md
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from collections import defaultdict
from pathlib import Path
from statistics import mean


def key(call):
    return json.dumps([call.get("name"), call.get("arguments")], sort_keys=True, default=str)


def episode_measures(fam, steps):
    calls = [(s["extra"].get("call") or {}) for s in steps]
    names = [c.get("name") for c in calls]
    fcs = [s["failure_class"] for s in steps]
    m = {"invalid": sum(f == "invalid" for f in fcs), "decisions": len(steps),
         "achieved": float(any(s["achieved"] for s in steps))}
    if fam == "mech":
        first_fit = next((i for i, n in enumerate(names) if n == "fit"), len(names))
        m["submits"] = float("submit" in names)
        m["measures_before_fit"] = sum(n == "measure" for n in names[:first_fit])
        m["forms_fitted"] = len({str((c.get("arguments") or {}).get("form")) for c in calls if c.get("name") == "fit"})
    if fam in ("workshop", "servicelab"):
        m["inspects"] = sum(n == "inspect" for n in names)
    if fam == "servicelab":
        m["failed"] = sum(f == "failed" for f in fcs)
        failed, stale, failed8, stale8, incompat, futile = set(), 0, set(), 0, set(), 0
        for c, f, st in zip(calls, fcs, steps):
            k = key(c)
            stale += k in failed
            stale8 += k in failed8
            futile += k in incompat
            if f == "none":
                failed.clear()
            elif f == "failed":
                failed.add(k)
            if float(st["reward"]) > 1e-9:
                failed8.clear()
            elif f in ("failed", "invalid", "noop"):
                failed8.add(k)
            if f == "failed" and "incompatible" in st["next_obs"]:
                incompat.add(k)
        m["stale_repeats"] = stale
        m["stale_repeats_r8"] = stale8
        m["incompatible_retries"] = futile
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stores", nargs="+", required=True)
    ap.add_argument("--arms", default="")
    ap.add_argument("--md", required=True)
    ap.add_argument("--title", default="Behaviour on test episodes")
    a = ap.parse_args()
    want = [x for x in a.arms.split(",") if x]
    per = defaultdict(list)                                  # (arm, family) -> [measures]
    for p in a.stores:
        eps = defaultdict(list)
        for ep, body in sqlite3.connect(p).execute("select episode, body from steps order by episode, t"):
            eps[ep].append(json.loads(body))
        for ep, steps in eps.items():
            arm, fam, _seed, _rep = ep.split("/", 1)[1].rsplit("-", 3)
            if want and arm not in want:
                continue
            per[(arm, fam)].append(episode_measures(fam, steps))
    arms = want or sorted({k[0] for k in per})
    rows = [("mech", "submits", "episodes that submit"), ("mech", "measures_before_fit", "measurements before the first fit"),
            ("mech", "forms_fitted", "distinct hypothesised forms fitted"), ("mech", "ach_given_submit", "achieved, given a submission"),
            ("workshop", "inspects", "inspect actions"), ("servicelab", "inspects", "inspect actions"),
            ("servicelab", "failed", "failed actions"),
            ("servicelab", "stale_repeats", "stale repeats (no successful state change since the failure)"),
            ("servicelab", "stale_repeats_r8", "stale repeats, R8 definition (no reward since; failed/invalid/noop)"),
            ("servicelab", "incompatible_retries", "retries of a variant already reported incompatible"),
            ("mech", "invalid", "invalid calls"), ("servicelab", "invalid", "invalid calls"), ("workshop", "invalid", "invalid calls")]
    L = [f"# {a.title}", "", "Per episode, mean over test episodes.", "",
         "| family | measure | " + " | ".join(arms) + " |", "|---|---|" + "---:|" * len(arms)]
    for fam, k, label in rows:
        vals = []
        for arm in arms:
            ms = per.get((arm, fam), [])
            if k == "ach_given_submit":
                ms = [m for m in ms if m.get("submits")]
                vals.append(f"{mean(m['achieved'] for m in ms):.2f}" if ms else "-")
            else:
                vals.append(f"{mean(m[k] for m in ms):.2f}" if ms and k in ms[0] else "-")
        if any(v != "-" for v in vals):
            L.append(f"| {fam} | {label} | " + " | ".join(vals) + " |")
    L.append("")
    L.append("Episodes: " + ", ".join(f"{arm}/{fam} {len(v)}" for (arm, fam), v in sorted(per.items())))
    Path(a.md).write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
