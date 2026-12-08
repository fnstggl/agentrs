"""Markdown tables of the committed calibration summaries (results/*.json) for docs/LEARNABILITY.md.

    python experiments/discovery/families/tables.py [FAMILY ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

RES = Path(__file__).resolve().parent / "results"


def frac(d):
    return f"{d['k']}/{d['n']}" if d else "-"


def sci(x):
    if x is None:
        return "-"
    if x == 0:
        return "0"
    if x >= 0.995:
        return "1.00"
    if x >= 0.01:
        return f"{x:.2f}"
    return f"{x:.1e}"


def checks_table(fams):
    rows = ["| family / type | worlds | possible | reachable (state0) | control clean | observable | observable in one life "
            "| type-blind | false pos. | roles identified | threshold resolution | privileged chain (median actions / energy) |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for f in fams:
        d = json.loads((RES / f"{f}.json").read_text())
        c = d["checks"]
        tr = c.get("threshold_max_undistinguished_delta") or []
        rows.append(f"| {f} | {d['n_worlds']} | {frac(c['possible'])} | {frac(c['reachable'])} | "
                    f"{frac(c['control_clean'])} | {frac(c['observable'])} | {frac(c['observable_one_life'])} | "
                    f"{frac(c['observable_type_blind'])} | {frac(c['obs_false_positive'])} | "
                    f"{frac(c.get('identifiable_roles'))} | {('+-' + str(max(tr))) if tr else 'n/a'} | "
                    f"{c.get('reach_actions_median')} / {c.get('reach_energy_median')} |")
    rows.append("")
    rows.append("Energy is the net energy the controller spent up to the trigger (negative: it gained energy).")
    return "\n".join(rows)


def disc_table(fams, key="trigger"):
    budgets = ["1e3", "1e4", "1e5", "1e6", "1e7"]
    idx = {"1e3": 0, "1e4": 2, "1e5": 4, "1e6": 6, "1e7": 8}
    rows = ["| family / type | policy | world-episodes | q per episode [95% CI] | transitions per event | " +
            " | ".join(f"P(N={b})" for b in budgets) + " |", "|---|---|---|---|---|" + "---|" * len(budgets)]
    for f in fams:
        d = json.loads((RES / f"{f}.json").read_text())
        for pol, v in d["discoverability"].items():
            if "summary" not in v:
                continue
            s = v["summary"]
            qk = "q_trigger" if key == "trigger" else "q_observed"
            q, ci = s[qk], s[qk + "_ci95"]
            k = s["episodes_triggered"] if key == "trigger" else s["episodes_observed"]
            et = (s["transitions"] / k) if k else None
            ets = f"{et:.2g}" if et else f">{s['transitions'] / 3.0:.2g}"
            cells = []
            for b in budgets:
                row = v[key][idx[b]]
                a, (lo, hi) = row["analytic"], row["analytic_ci95"]
                mc = row.get("renewal_mc")
                cells.append((f"{sci(mc)}" if mc is not None else f"{sci(a)} [{sci(lo)}, {sci(hi)}]"))
            rows.append(f"| {f} | {pol} | {s['world_episodes']} | {sci(q)} [{sci(ci[0])}, {sci(ci[1])}] | {ets} | "
                        + " | ".join(cells) + " |")
    return "\n".join(rows)


if __name__ == "__main__":
    fams = sys.argv[1:] or sorted(p.stem for p in RES.glob("*.json") if not p.stem.startswith("L2"))
    print(checks_table(fams))
    print()
    print(disc_table(fams))
    print()
    print(disc_table(fams, "trigger_observed"))
