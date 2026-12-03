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
        READS = ("internal.inspect", "wait", "browser.inspect", "browser.read", "browser.wait_for", "sandbox.job_status",
                 "sandbox.read_file", "sandbox.list_files")
        def is_read(op: str) -> bool:
            return op in READS or op.startswith(("web.", "email.list", "email.read", "email.search")) or \
                (op.startswith("discord.") and op.split(".", 1)[1].startswith(("get", "list")))
        acts = ("browser.fill", "browser.click", "browser.select_option", "browser.press")
        first_act = []
        for o in objs:
            ds = (o.get("procedure") or {}).get("decisions", [])
            first_act.append(next((i for i, r in enumerate(ds) if r["op"] in acts), None))
        milestones: Dict[str, Any] = {}
        for k, o in enumerate(objs):                   # decisions and minutes to each verified milestone (first)
            ev = (o.get("reg") or {}).get("events") or []
            t0, d0 = o.get("t_start"), o.get("decision_start", 0)
            m = {}
            for e in ev:
                name = e.get("event")
                if name in ("account_created", "signed_in", "published", "observed") and name not in m:
                    m[name] = {"decision": (e["decision"] - d0 + 1) if e.get("decision") is not None else None,
                               "minutes": round((e["wall"] - t0) / 60.0, 1) if (e.get("wall") and t0) else None}
            milestones[str(k)] = m
        subs = [sg for o in objs for sg in ((o.get("subgoals") or {}).get("subgoals") or [])]
        rep[arm] = {"milestones": milestones,
                    "subgoals": [{"text": x.get("text", "")[:120], "decisions": [x.get("declared_at"), x.get("ended_at")],
                                  "end": str(x.get("reason", ""))[:120], "marker": x.get("marker"),
                                  "board": x.get("board_events"), "obsolete": x.get("obsolete_belief")} for x in subs],
            "reads": sum(1 for r in rows if is_read(r["op"])), "read_share": round(
                sum(1 for r in rows if is_read(r["op"])) / max(1, len(rows)), 3),
            "first_fill_or_click_at": first_act,
            "sg_declared": len(by_mode.get("sg_declared", [])), "sg_focused": len(by_mode.get("sg_focused", [])),
            "sg_subgoals": [r["plan"][0] for r in rows if r.get("mode") == "sg_declared" and r.get("plan")][:12],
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
              f"generation s by mode {r['propose_s_by_mode']}; fill/click {r['browser_fill_click']}; read share "
              f"{r['read_share']}; first fill/click at {r['first_fill_or_click_at']}; SG declared {r['sg_declared']} "
              f"focused {r['sg_focused']}; milestones {r['milestones']}")
        for x in r["subgoals"]:
            print(f"   subgoal {x['decisions']}: {x['text'][:80]!r} -> {x['end'][:60]!r}; board {x['board']}; "
                  f"marker {x['marker']}; obsolete {x['obsolete']}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rep, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
