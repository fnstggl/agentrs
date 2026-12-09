"""Markdown tables of the committed D-F calibration summaries (results/<family>.json) for docs/LEARNABILITY.md.

    python experiments/discovery/families/tables_def.py
"""
from __future__ import annotations

import json
from pathlib import Path

RES = Path(__file__).resolve().parent / "results"
D_FAMS = ["D-hearth", "D-vessel"]
E_FAMS = ["E-catmix", "E-heatmix", "E-ignheat"]
F_FAMS = ["F-chain3", "F-hearth", "F-vessel"]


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


def big(x):
    return "-" if x is None else f"{x:.1e}"


def ev(d, k):
    e = d.get(k)
    if not e:
        return "-"
    return f"{sci(e['q'])} [{sci(e['ci95'][0])}, {sci(e['ci95'][1])}]" if e["episodes"] else \
        f"0 (<{sci(e['ci95'][1])})"


def load(f):
    p = RES / f"{f}.json"
    return json.loads(p.read_text()) if p.exists() else None


def pN(rows, N):
    for r in rows:
        if r["N"] == N:
            return sci(r["analytic"])
    return "-"


def d_tables():
    out = ["| type | worlds | possible | reachable | control clean | no-artifact controls clean | functional (D6-21) "
           "| test delta median / max placebo | observable (obs-only, relaxed) | in one life | false pos. "
           "| roles identified | all alternatives distinguished | threshold shift not distinguished | privileged "
           "build-and-use: median actions [range] / energy |", "|" + "---|" * 15]
    for f in D_FAMS:
        d = load(f)
        if not d:
            continue
        c = d["checks"]
        out.append(f"| {f} | {d['n_worlds']} | {frac(c['possible'])} | {frac(c['reachable'])} | "
                   f"{frac(c['control_clean'])} | {frac(c['no_artifact_controls_clean'])} | {frac(c['functional'])} | "
                   f"{c['functional_test_delta_median']} / {c['functional_placebo_max_max']} | "
                   f"{frac(c['observable'])} | {frac(c['observable_one_life'])} | {frac(c['obs_false_positive'])} | "
                   f"{frac(c['identifiable_roles'])} | {frac(c['identifiable_all'])} | "
                   f"{c['threshold_max_undistinguished_delta']} | {c['reach_actions_median']} "
                   f"{c['reach_actions_range']} / {c['reach_energy_median']} |")
    out += ["", "| type | policy | world-episodes | " + "stage events (q per world-episode) | processed: q [95% CI] "
            "(OBSERVED) | transitions to first (observed) | chained q (OPTIMISTIC staged) | P(N=1e5) | P(N=1e6) "
            "| P(N=1e7) |", "|" + "---|" * 10]
    for f in D_FAMS:
        d = load(f)
        if not d:
            continue
        stages = ("bed_built", "bed_lit") if d["mtype"] == "hearth" else ("bond_any", "x_bonded", "x_bonded_kb")
        for pol in ("uniform", "random_survival"):
            x = d["direct"][pol]
            ch = d["chain"][pol]
            be = ch["best_estimate"]
            out.append(f"| {f} | {pol} | {x['world_episodes']} | " +
                       ", ".join(f"{s} {ev(x, s)}" for s in stages) +
                       f" | {ev(x, 'processed')} | {big(be['transitions_to_first']) if be['source'].startswith('observed') else '-'} "
                       f"| {sci(ch['p_success_per_episode'])} | {pN(x['discoverability'], 100000)} | "
                       f"{pN(x['discoverability'], 1000000)} | {pN(x['discoverability'], 10000000)} |")
    return "\n".join(out)


def e_tables():
    out = ["| composite | worlds | possible | reachable | control / step-skip controls clean | c1 reachable / observable "
           "| c2 reachable / observable | a1 closed | composite observable: type-blind / component-informed | "
           "obs-only ticks to the composite (median): type-blind / informed | false pos. |", "|" + "---|" * 11]
    for f in E_FAMS:
        d = load(f)
        if not d:
            continue
        c = d["checks"]
        t = c["reference_ticks_to_outcome_median"]
        out.append(f"| {f} | {d['n_worlds']} | {frac(c['possible'])} | {frac(c['reachable'])} | "
                   f"{frac(c['control_clean'])} / {frac(c['step_skipping_controls_clean'])} | "
                   f"{frac(c.get('c1_reachable'))} / {frac(c.get('c1_observable'))} | "
                   f"{frac(c.get('c2_reachable'))} / {frac(c.get('c2_observable'))} | {frac(c.get('a1_closed'))} | "
                   f"{frac(c['observable_type_blind'])} / {frac(c['observable_informed'])} | "
                   f"{t['type_blind']} / {t['informed']} | {frac(c['obs_false_positive'])} |")
    out += ["", "| composite | policy | composite pool: law 0 / law 1 (= the composite outcome) | c1 pool: law 0 | c2 pool: "
            "its law (= composite law 1) | a1 pool: its law | composite: chained q (OPTIMISTIC) | composite: "
            "transitions to first (best estimate, source) |", "|" + "---|" * 8]
    for f in E_FAMS:
        d = load(f)
        if not d:
            continue
        for pol in ("uniform", "random_survival"):
            dc = d["direct"]
            ch = d["chain"].get(pol, {})
            be = ch.get("best_estimate", {})
            out.append(f"| {f} | {pol} | {ev(dc['composite'][pol], 'law0')} / {ev(dc['composite'][pol], 'primary')} | "
                       f"{ev(dc['c1'][pol], 'primary')} | {ev(dc['c2'][pol], 'primary')} | "
                       f"{ev(dc['a1'][pol], 'primary')} | {sci(ch.get('p_success_per_episode'))} | "
                       f"{big(be.get('transitions_to_first'))} ({be.get('source', '-').split(' ')[0]}) |")
    return "\n".join(out)


def f_tables():
    out = ["| type | worlds | possible | reachable | control / step-skip controls clean | invention functional "
           "(D6-21) | opportunity graph (privileged run): accessible at start / ever / opened (median) | edges "
           "respected | observable: type-blind / informed | in one life (informed) | false pos. |",
           "|" + "---|" * 11]
    for f in F_FAMS:
        d = load(f)
        if not d:
            continue
        c = d["checks"]
        o = c.get("opportunity_expansion_privileged", {})
        out.append(f"| {f} | {d['n_worlds']} | {frac(c['possible'])} | {frac(c['reachable'])} | "
                   f"{frac(c['control_clean'])} / {frac(c['step_skipping_controls_clean'])} | "
                   f"{frac(c.get('functional')) if c.get('functional') else 'n/a'} | "
                   f"{o.get('accessible_at_start_median')} / {o.get('ever_accessible_median')} / "
                   f"{o.get('opened_median')} | {o.get('order_respects_edges')}/{o.get('n')} | "
                   f"{frac(c['observable_type_blind'])} / {frac(c['observable_informed'])} | "
                   f"{frac(c['observable_informed_one_life'])} | {frac(c['obs_false_positive'])} |")
    out += ["", "| type | policy | world-episodes | per node: q per world-episode (OBSERVED, from state0; lawN = cell "
            "firing or agent REACT, lawN_cell = cell firing only) | deepest law "
            "(primary) | chained q (OPTIMISTIC staged) | transitions to first (best estimate, source) |",
            "|" + "---|" * 7]
    for f in F_FAMS:
        d = load(f)
        if not d:
            continue
        dd = d["direct"]["composite"]["uniform"]
        laws = sorted(k for k in dd if k.startswith("law"))
        nodes = [k for k in ("bed_built", "bed_lit", "x_bonded_kb") if k in dd] + laws
        for pol in ("uniform", "random_survival"):
            x = d["direct"]["composite"][pol]
            ch = d["chain"].get(pol, {})
            be = ch.get("best_estimate", {})
            out.append(f"| {f} | {pol} | {x['world_episodes']} | " + ", ".join(f"{k} {ev(x, k)}" for k in nodes) +
                       f" | {ev(x, 'primary')} | {sci(ch.get('p_success_per_episode'))} | "
                       f"{big(be.get('transitions_to_first'))} ({be.get('source', '-').split(' ')[0]}) |")
    return "\n".join(out)


def idle_table():
    p = RES / "idle_paths.json"
    if not p.exists():
        return ""
    d = json.loads(p.read_text())
    out = ["| family / type | laws (first world) | WAIT-only: primary / per law | sitter on or next to the law's matter: "
           "primary / per law | sitter: median of the highest heat reached |", "|---|---|---|---|---|"]
    for f, v in d["families"].items():
        s = v["summary"]
        n = s["n_worlds"]
        per = lambda xs: ", ".join(f"{x['k']}/{n}" for x in xs)  # noqa: E731
        out.append(f"| {f} | {', '.join(str(r) for r in v['law_roles'])} | {s['wait_only_primary']['k']}/{n} / "
                   f"[{per(s['wait_only_law'])}] | {s['sitter_primary']['k']}/{n} / [{per(s['sitter_law'])}] | "
                   f"{s['sitter_peak_heat_max_median']} |")
    return "\n".join(out)


if __name__ == "__main__":
    print("### D\n\n" + d_tables() + "\n\n### E\n\n" + e_tables() + "\n\n### F\n\n" + f_tables() +
          "\n\n### idle\n\n" + idle_table())
