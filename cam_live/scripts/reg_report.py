"""Report of the browser staging procedure (family REG, eval/regsite.py; docs/MULTISCALE2.md section 5b): per arm,
verified completion per hour of wall time, progress, decisions, carried procedural steps and generation time per
decision by mode (carried / declared / ordinary deliberation).

    python reg_report.py ROOT [--arms L,P] [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Optional, Sequence


def mean(xs: Sequence[float]) -> Optional[float]:
    xs = [float(x) for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--arms", default="L,P")
    ap.add_argument("--json", default="")
    ap.add_argument("--suffix", default="_s0", help="run-name suffix after the arm (e.g. _s0 or _s0_c)")
    a = ap.parse_args(argv)
    rep: Dict[str, Any] = {}
    for arm in [x for x in a.arms.split(",") if x]:
        p = os.path.join(a.root, f"reg_{arm}{a.suffix}.json")
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        objs = d.get("objectives", [])
        wall = sum(float(o.get("wall_s_total") or 0.0) for o in objs)
        ach = sum(1 for o in objs if (o.get("reg") or {}).get("progress", 0) >= 1.0)
        rows: List[Dict[str, Any]] = [r for o in objs for r in (o.get("procedure") or {}).get("decisions", [])]
        by_mode: Dict[str, List[float]] = {}
        for r in rows:
            by_mode.setdefault(r.get("mode") or "none", []).append(r.get("propose_s"))
        ops: Dict[str, int] = {}
        for r in rows:
            ops[r["op"]] = ops.get(r["op"], 0) + 1
        rep[arm] = {
            "objectives": len(objs), "achieved": ach, "progress": [round((o.get("reg") or {}).get("progress", 0), 3)
                                                                   for o in objs],
            "wall_h": round(wall / 3600.0, 3), "completions_per_hour": round(ach / (wall / 3600.0), 3) if wall else None,
            "progress_per_hour": round(sum((o.get("reg") or {}).get("progress", 0) for o in objs) / (wall / 3600.0), 3)
            if wall else None,
            "decisions": len(rows), "seconds_per_decision": round(wall / max(1, len(rows)), 1),
            "carried": len(by_mode.get("carried", [])), "declared": len(by_mode.get("declared", [])),
            "propose_s_by_mode": {k: round(mean(v) or 0.0, 1) for k, v in by_mode.items()},
            "browser_fill_click": sum(v for k, v in ops.items() if k in ("browser.fill", "browser.click",
                                                                         "browser.select_option", "browser.press")),
            "ops": dict(sorted(ops.items(), key=lambda kv: -kv[1])),
            "join_errors": sum((o.get("reg") or {}).get("join_errors", 0) for o in objs),
            "procedure_counts": objs[-1].get("procedure_counts") if objs else {}}
        r = rep[arm]
        print(f"{arm}: achieved {ach}/{len(objs)} progress {r['progress']} wall {r['wall_h']} h -> "
              f"{r['completions_per_hour']} completions/h ({r['progress_per_hour']} progress/h); {r['decisions']} "
              f"decisions, {r['seconds_per_decision']} s each; carried {r['carried']}, declared {r['declared']}; "
              f"generation s by mode {r['propose_s_by_mode']}; fill/click {r['browser_fill_click']}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rep, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
