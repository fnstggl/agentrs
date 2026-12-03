"""Commitment measures on ServiceLab-Strategic results (live evidence, runs 2-10: CAM re-deliberates every decision and
never commits to an outward action). From the per-decision records of each objective (``lcl.decisions``), up to its
verified achievement:

  read_share     executed information actions (servicelab.inspect, internal.*, wait) / all decisions
  first_write    decisions before the first state-changing action (install / deploy / plugin / bundle)
  max_run        longest run of consecutive state-changing actions on one route (an executed multi-step option)
  runs2 / runs3  number of such runs of length >= 2 / >= 3
  write_switch   route changes between consecutive state-changing actions

    python ms_commit.py ROOT [--prefix learn] [--arms L,MS0,MS] [--seeds 1,2] [--worlds 0,1] [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Optional, Sequence

WRITE_PREFIXES = ("servicelab.install_", "platform.", "marketplace.", "bundle.")


def route(op: str) -> str:
    if op.startswith("servicelab."):
        return "selfhost"
    return op.split(".", 1)[0]


def is_write(op: str) -> bool:
    return op.startswith(WRITE_PREFIXES)


def measures(o: Dict[str, Any]) -> Optional[Dict[str, float]]:
    rows = (o.get("lcl") or {}).get("decisions") or []
    if not rows:
        return None
    n_ach = (o.get("servicelab") or {}).get("decisions_to_achieve")
    ops = [str(r.get("op", "")) for r in rows]
    if n_ach:                                   # up to achievement (after it nothing remains to commit to)
        ops = ops[: int(n_ach)] if int(n_ach) <= len(ops) else ops
    w = [is_write(x) for x in ops]
    first = next((i for i, x in enumerate(w) if x), len(ops))
    runs: List[int] = []
    cur, last_route = 0, None
    switches, prev_w_route = 0, None
    for op, x in zip(ops, w):
        if x:
            r = route(op)
            if prev_w_route is not None and r != prev_w_route:
                switches += 1
            prev_w_route = r
            if cur and r == last_route:
                cur += 1
            else:
                if cur:
                    runs.append(cur)
                cur = 1
            last_route = r
        else:
            if cur:
                runs.append(cur)
            cur, last_route = 0, None
    if cur:
        runs.append(cur)
    return {"n": len(ops), "read_share": sum(1 for x in w if not x) / max(1, len(ops)), "first_write": first,
            "max_run": max(runs) if runs else 0, "runs2": sum(1 for r in runs if r >= 2),
            "runs3": sum(1 for r in runs if r >= 3), "write_switch": switches}


def collect(root: str, prefix: str, arm: str, seeds: Sequence[int], worlds: Sequence[int], tag: str = ""
            ) -> List[Dict[str, float]]:
    out = []
    for w in worlds:
        for s in seeds:
            p = os.path.join(root, f"w{w}", f"{prefix}_{arm}_s{s}{tag}.json")
            if not os.path.exists(p):
                continue
            with open(p) as f:
                for o in json.load(f).get("objectives", []):
                    m = measures(o)
                    if m is not None and not o.get("error"):
                        out.append(m)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--prefix", default="learn")
    ap.add_argument("--arms", default="L,MS0,MS")
    ap.add_argument("--seeds", default="1,2")
    ap.add_argument("--worlds", default="0,1")
    ap.add_argument("--json", default="")
    ap.add_argument("--tag", default="", help="run-name suffix of a condition (e.g. _procr)")
    a = ap.parse_args(argv)
    seeds = [int(x) for x in a.seeds.split(",") if x]
    worlds = [int(x) for x in a.worlds.split(",") if x]
    rep: Dict[str, Any] = {}
    print(f"{'arm':5} {'obj':>4} {'read_share':>10} {'first_write':>11} {'max_run':>8} {'runs>=2':>8} {'runs>=3':>8} "
          f"{'write_switch':>12}")
    for arm in [x for x in a.arms.split(",") if x]:
        ms = collect(a.root, a.prefix, arm, seeds, worlds, a.tag)
        if not ms:
            continue
        agg = {k: round(sum(m[k] for m in ms) / len(ms), 3) for k in ms[0]}
        agg["objectives"] = len(ms)
        rep[arm] = agg
        print(f"{arm:5} {len(ms):>4} {agg['read_share']:>10} {agg['first_write']:>11} {agg['max_run']:>8} "
              f"{agg['runs2']:>8} {agg['runs3']:>8} {agg['write_switch']:>12}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rep, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
