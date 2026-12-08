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


def chain_tables(fams):
    """Family C: feasibility and chain length; direct stage rates from state0; chained estimates."""
    a = ["| rung | worlds | possible | reachable | control clean | privileged chain: median actions [range] / energy |",
         "|---|---|---|---|---|---|"]
    b = ["| rung | policy | world-episodes | P(kit) | P(loaded) | P(fire) | P(fuel) | P(credit) direct [95% CI] |",
         "|---|---|---|---|---|---|---|---|"]
    c = ["| rung | policy | chained P(success per world-episode) [conservative 95%] | E[transitions to first success] "
         "[95%] | factors |", "|---|---|---|---|---|"]
    for f in fams:
        d = json.loads((RES / f"{f}.json").read_text())
        ch = d["checks"]
        rr = ch.get("reach_actions_range") or ["-", "-"]
        a.append(f"| {f} | {d['n_worlds']} | {frac(ch['possible'])} | {frac(ch['reachable'])} | "
                 f"{frac(ch['control_clean'])} | {ch['reach_actions_median']} [{rr[0]}, {rr[1]}] / "
                 f"{ch['reach_energy_median']} |")
        for pol, v in d["direct"].items():
            cr = v["credit"]
            b.append(f"| {f} | {pol} | {v['world_episodes']} | {sci(v['kit']['q'])} | {sci(v['loaded']['q'])} | "
                     f"{sci(v['fire']['q'])} | {sci(v['fuel']['q'])} | {sci(cr['q'])} [{sci(cr['ci95'][0])}, "
                     f"{sci(cr['ci95'][1])}] |")
        for pol, v in d["chain"].items():
            lo, hi = v["ci95_conservative"]
            e = v["expected_transitions_to_first_success"]
            el, eh = v["expected_transitions_ci95"]
            fs = "; ".join(f"{x['factor']} {sci(x['q'])}" for x in v["factors"])
            c.append(f"| {f} | {pol} | {sci(v['p_success_per_episode'])} [{sci(lo)}, {sci(hi)}] | "
                     f"{(f'{e:.2g}' if e else 'inf')} [{(f'{el:.2g}' if el else '-')}, {(f'{eh:.2g}' if eh else 'inf')}] | {fs} |")
    return "\n".join(a) + "\n\n" + "\n".join(b) + "\n\n" + "\n".join(c)


def chain_alternatives(d: dict, pol: str) -> dict:
    """Two factorisations of P(success per world-episode) from a family C (or L2) compact record, plus the direct
    measurement: (i) via the carried kit, as recorded; (ii) via the loaded cell measured directly from state0
    (P(loaded | start) * P(fire | loaded) * P(fuel | fire) * P(credit | fuel)); (iii) direct q(credit) from state0.
    Returns {"via_kit", "via_loaded", "direct", "ratio_kit_direct", "ratio_loaded_direct"} (None where undefined)."""
    direct = d["direct"][pol] if "direct" in d else d["staged"]["conditional"]["start"][pol]
    cond = d["conditional"] if "conditional" in d else d["staged"]["conditional"]

    def prod(factors):
        est, lo, hi = 1.0, 1.0, 1.0
        for ev, frm in factors:
            src = direct if frm == "start" else cond.get(frm, {}).get(pol)
            if src is None:
                return None
            e = src[ev]
            est *= e["q"]
            lo *= e["ci95"][0]
            hi *= e["ci95"][1]
        return {"p": est, "ci95": [lo, hi]}
    has = set(cond)
    via_loaded = (prod([("loaded", "start"), ("fire", "loaded"), ("fuel", "fire"), ("credit", "fuel")])
                  if {"loaded", "fire", "fuel"} <= has else
                  prod([("fire", "start"), ("fuel", "fire"), ("credit", "fuel")]) if {"fire", "fuel"} <= has else None)
    via_kit = (prod([("kit", "start"), ("loaded", "kit"), ("fire", "loaded"), ("fuel", "fire"), ("credit", "fuel")])
               if {"kit", "loaded", "fire", "fuel"} <= has else None)
    q = direct["credit"]["q"]
    out = {"via_kit": via_kit, "via_loaded": via_loaded, "direct": direct["credit"],
           "mean_transitions_per_episode": direct["mean_transitions_per_episode"]}
    out["ratio_kit_direct"] = (via_kit["p"] / q) if (via_kit and q > 0) else None
    out["ratio_loaded_direct"] = (via_loaded["p"] / q) if (via_loaded and q > 0) else None
    return out


if __name__ == "__main__":
    fams = sys.argv[1:] or sorted(p.stem for p in RES.glob("*.json") if not p.stem.startswith("L2"))
    cf = [f for f in fams if f.startswith("C-")]
    fams = [f for f in fams if not f.startswith("C-")]
    if cf:
        print(chain_tables(cf))
        print()
    if not fams:
        sys.exit(0)
    print(checks_table(fams))
    print()
    print(disc_table(fams))
    print()
    print(disc_table(fams, "trigger_observed"))
