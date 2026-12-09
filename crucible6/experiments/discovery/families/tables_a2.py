"""Markdown tables for family A v2 and the A v1 vs A v2 comparison (docs/LEARNABILITY.md section 6.4).

    python experiments/discovery/families/tables_a2.py
"""
from __future__ import annotations

import json
from pathlib import Path

RES = Path(__file__).resolve().parent / "results"
TYPES = ("thermal", "ignition", "intake", "mixing", "catalysis")


def load(f):
    p = RES / f"{f}.json"
    return json.loads(p.read_text()) if p.exists() else None


def frac(d):
    return f"{d['k']}/{d['n']}" if d else "-"


def sci(x):
    if x is None:
        return "-"
    if x == 0:
        return "0"
    return f"{x:.2f}" if x >= 0.01 else f"{x:.1e}"


def big(x):
    return "-" if x is None else f"{x:.1e}"


def idle_row(d, fam):
    if d and "idle" in d:
        s = d["idle"]["summary"]
        return f"{s['wait_only_primary']['k']}/{s['n_worlds']} / {s['sitter_primary']['k']}/{s['n_worlds']}"
    ip = json.loads((RES / "idle_paths.json").read_text())["families"].get(fam)
    if ip:
        s = ip["summary"]
        return f"{s['wait_only_primary']['k']}/{s['n_worlds']} / {s['sitter_primary']['k']}/{s['n_worlds']}"
    return "-"


def comparison():
    out = ["| type | version | threshold | possible / reachable / control clean | observable relaxed / one life / "
           "type-blind | false pos. | roles identified / threshold shift not distinguished | idle: WAIT-only / sitter "
           "triggers | random q per world-episode, uniform / random_survival | transitions per event (uniform) | "
           "privileged plan: median actions / energy |", "|" + "---|" * 11]
    for t in TYPES:
        for ver, fam in (("v1", f"A-{t}"), ("v2", f"A2-{t}")):
            d = load(fam)
            if not d:
                continue
            c = d["checks"]
            thr = "-"
            if t in ("thermal", "ignition"):
                thr = "[16, 40]" if ver == "v1" else "window (below)"
            du, ds = d["discoverability"]["uniform"]["summary"], d["discoverability"]["random_survival"]["summary"]
            out.append(f"| {t} | {ver} | {thr} | {frac(c['possible'])} / {frac(c['reachable'])} / "
                       f"{frac(c['control_clean'])} | {frac(c['observable'])} / {frac(c['observable_one_life'])} / "
                       f"{frac(c['observable_type_blind'])} | {frac(c['obs_false_positive'])} | "
                       f"{frac(c['identifiable_roles'])} / {c.get('threshold_max_undistinguished_delta') or '-'} | "
                       f"{idle_row(d, fam)} | {sci(du['q_trigger'])} / {sci(ds['q_trigger'])} | "
                       f"{big(du.get('expected_transitions_to_first_trigger'))} | {c['reach_actions_median']} / "
                       f"{c['reach_energy_median']} |")
    return "\n".join(out)


def window_table():
    out = ["| type | worlds | sitter peak: median [range] | one-agent active peak: median [range] | window width: "
           "median [min, max] | T: median [range] | threshold shift not distinguished (worlds per value) | worlds whose "
           "undistinguished shift < half the window width |", "|---|---|---|---|---|---|---|---|"]
    import statistics
    for t in ("thermal", "ignition"):
        d = load(f"A2-{t}")
        if not d or "window" not in d:
            continue
        w = d["window"]
        sp = [x["sitter_peak"] for x in w]
        ap = [x["one_agent_active_peak"] for x in w]
        wd = [x["width"] for x in w]
        T = [x["T"] for x in w]
        ev = [x for x in w if x.get("evaluated")]
        cnt = {}
        for x in ev:
            k = x["threshold_max_undistinguished_delta"]
            cnt[k] = cnt.get(k, 0) + 1
        ok = sum(1 for x in ev if x["threshold_max_undistinguished_delta"] is not None and
                 x["threshold_max_undistinguished_delta"] < max(1, x["width"]) / 2)
        out.append(f"| A2-{t} | {len(w)} | {statistics.median(sp)} [{min(sp)}, {max(sp)}] | {statistics.median(ap)} "
                   f"[{min(ap)}, {max(ap)}] | {statistics.median(wd)} [{min(wd)}, {max(wd)}] | {statistics.median(T)} "
                   f"[{min(T)}, {max(T)}] | {dict(sorted(cnt.items(), key=lambda kv: (kv[0] is None, kv[0])))} | "
                   f"{ok}/{len(ev)} |")
    return "\n".join(out)


def staged_table():
    out = ["| type | policy | P(faces X | start) (observed) | P(trigger | faced, privileged staged state) | chained q "
           "(OPTIMISTIC) | direct q (OBSERVED, 2e7 transitions) |", "|---|---|---|---|---|---|"]
    for t in ("thermal", "ignition"):
        d = load(f"A2-{t}")
        if not d or "staged" not in d:
            continue
        for pol in ("uniform", "random_survival"):
            ch = d["staged"]["chain"][pol]
            f = ch["factors"]
            q = d["discoverability"][pol]["summary"]
            out.append(f"| A2-{t} | {pol} | {sci(f[0]['q'])} | {sci(f[1]['q'])} | {sci(ch['p_success_per_episode'])} | "
                       f"{sci(q['q_trigger'])} [{sci(q['q_trigger_ci95'][0])}, {sci(q['q_trigger_ci95'][1])}] |")
    return "\n".join(out)


if __name__ == "__main__":
    print(comparison() + "\n\n" + window_table() + "\n\n" + staged_table())
