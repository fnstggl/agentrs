#!/usr/bin/env python
"""Markdown tables for docs/GATE7_PILOT.md from results/summary.json (WS-G7; DEVELOPMENT, DESCRIPTIVE). Reads only
the committed summary (and the run tree's pool manifest for set sizes when present); prints to stdout.

    python experiments/discovery/gate7/report_tables.py [results/summary.json] > /tmp/tables.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARM_ORDER = ("random", "frozen", "wait", "ppo", "ppo_icm", "wm_dreamer")
FAM_ORDER = ("D-hearth", "D-vessel", "E-catmix", "E-heatmix", "E-ignheat", "F-chain3", "F-hearth", "F-vessel")
WSFAM_Q = {"D-hearth": "2.6e-5", "D-vessel": "2.3e-2", "E-catmix": "1.9e-4", "E-heatmix": "4.1e-3", "E-ignheat": "0",
           "F-chain3": "2.7e-3", "F-hearth": "0", "F-vessel": "0"}


def f(v, d=3):
    if v is None:
        return "-"
    if v != 0 and abs(v) < 10 ** -d:
        return f"{v:.1e}"
    return f"{v:.{d}f}"


def ci(r, key="ci95", d=3):
    if not r or not r.get(key):
        return ""
    return f" [{f(r[key][0], d)}, {f(r[key][1], d)}]"


def seeds(vals, d=3):
    return "(" + ", ".join(f(v, d) for v in vals) + ")" if vals else ""


def arms(F):
    return [a for a in ARM_ORDER if a in F["arms"]]


def row_at(A, tgt):
    return A["curve"].get(str(tgt)) or {}


def headline(S, at="final") -> list:
    L = []
    for fam in FAM_ORDER:
        F = S["families"].get(fam)
        if not F:
            continue
        L += [f"**{fam}** (random q, WS-FAM: {WSFAM_Q[fam]})", "",
              "| arm @ budget | held-out primary | minus random | CI95 hi | held-out return | minus random | "
              "minus own init (seeds) | learns at all | ep_len minus init |", "|---|---|---|---|---|---|---|---|---|"]
        for a in arms(F):
            A = F["arms"][a]
            t = A["final"] if at == "final" else at
            if t is None or str(t) not in A["curve"]:
                continue
            c = row_at(A, t)
            p, r, e = c.get("heldout/primary") or {}, c.get("heldout/return") or {}, c.get("heldout/ep_len") or {}
            vr, rr = p.get("vs_random") or {}, r.get("vs_random") or {}
            vi = r.get("vs_init_paired") or {}
            la = A.get("learns_at_all") if at == "final" else None
            lab = "-" if a in ("random", "frozen", "wait") or la is None else ("PASS" if la["pass"] else "no")
            L.append(f"| {a} @{int(t):,} | {f(p.get('mean'))}{ci(p)} | {f(vr.get('delta'))}{ci(vr)} | "
                     f"{f((vr.get('ci95') or [None, None])[1])} | {f(r.get('mean'))}{ci(r)} | "
                     f"{f(rr.get('delta'))}{ci(rr)} | {f(vi.get('delta'))}{ci(vi)} {seeds(vi.get('per_seed'))} | "
                     f"{lab} | {f((e.get('vs_init_paired') or {}).get('delta'), 1)}"
                     f"{ci(e.get('vs_init_paired'), d=1)} |")
        if F.get("sitter"):
            s = F["sitter"]["heldout"]
            L.append(f"| sitter (evaluator-side, heldout) | {f(s.get('primary'))} (any case {f(s.get('primary_any_case'))}) "
                     f"| | | | | | | |")
        L.append("")
    return L


def laws(S) -> list:
    L = ["| type | arm @ final | " + " | ".join(f"law{r} cell / REACT" for r in range(4)) + " | opened |",
         "|---|---|---|---|---|---|---|"]
    for fam in FAM_ORDER:
        F = S["families"].get(fam)
        if not F:
            continue
        for a in arms(F):
            A = F["arms"][a]
            if A["final"] is None:
                continue
            c = row_at(A, A["final"])
            cells = []
            for r in range(4):
                lc, la = c.get(f"heldout/law{r}_cell"), c.get(f"heldout/law{r}_agent")
                cells.append("" if lc is None else f"{f(lc.get('mean'))} / {f((la or {}).get('mean'))}")
            op = c.get("heldout/opened")
            L.append(f"| {fam} | {a} @{int(A['final']):,} | " + " | ".join(cells) +
                     f" | {f((op or {}).get('mean')) if op else '-'} |")
        if F.get("sitter"):
            s = F["sitter"]["heldout"]
            cells = [("" if s.get(f"law{r}_cell") is None else f"{f(s.get(f'law{r}_cell'))} / -") for r in range(4)]
            L.append(f"| {fam} | sitter | " + " | ".join(cells) + " | - |")
    return L


def generalisation(S) -> list:
    L = ["| type | arm @ final | return: familiar / start-moved / held-out / novel | held-out minus familiar | "
         "start-moved minus familiar (paired) | novel minus held-out | primary: familiar / held-out / novel |",
         "|---|---|---|---|---|---|---|"]
    for fam in FAM_ORDER:
        F = S["families"].get(fam)
        if not F:
            continue
        for a in arms(F):
            A = F["arms"][a]
            if A["final"] is None:
                continue
            c = row_at(A, A["final"])

            def m(k):
                return f((c.get(k) or {}).get("mean"))
            g1, g2, g3 = (c.get("gap_heldout_minus_familiar/return") or {}, c.get("moved_minus_familiar/return") or {},
                          c.get("gap_novel_minus_heldout/return") or {})
            L.append(f"| {fam} | {a} @{int(A['final']):,} | {m('familiar/return')} / {m('familiar_moved/return')} / "
                     f"{m('heldout/return')} / {m('novel/return')} | {f(g1.get('delta'))}{ci(g1)} | "
                     f"{f(g2.get('delta'))}{ci(g2)} | {f(g3.get('delta'))}{ci(g3)} | {m('familiar/primary')} / "
                     f"{m('heldout/primary')} / {m('novel/primary')} |")
    return L


def ablation(S) -> list:
    L = ["| type | arm @ final | held-out primary | under WAIT ablation | drop (paired) | ablated minus random |",
         "|---|---|---|---|---|---|"]
    for fam in FAM_ORDER:
        F = S["families"].get(fam)
        if not F:
            continue
        for a in arms(F):
            A = F["arms"][a]
            if A["final"] is None:
                continue
            ab = row_at(A, A["final"]).get("ablation") or {}
            av = ab.get("ablated_vs_random") or {}
            L.append(f"| {fam} | {a} @{int(A['final']):,} | {f(ab.get('unablated'))} | {f(ab.get('ablated'))} | "
                     f"{f(ab.get('drop'))}{ci(ab, 'drop_ci95')} | {f(av.get('delta'))}{ci(av)} |")
    return L


def screens(S) -> list:
    L = []
    for fam in FAM_ORDER:
        F = S["families"].get(fam)
        if not F:
            continue
        for a in arms(F):
            A = F["arms"][a]
            sp = [t for t, ok in A.get("screen", []) if ok]
            la = (A.get("learns_at_all") or {}).get("passing_targets") or []
            if sp or la:
                L.append(f"* {fam} / {a}: screen passes at {sp or 'none'}; learns-at-all (return) passes at "
                         f"{la or 'none'} (final {A['final']})")
    return L or ["* none: no (type, arm, checkpoint) passes the screen or the learns-at-all rule"]


def accounting(S) -> list:
    L = ["| run | status | active transitions | inactive slot-steps | env ticks | episodes | gradient updates | "
         "replayed | imagined | evaluation transitions | CPU-h | wall-h | peak RSS GB | training FLOPs |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    tot = {}
    for rid, r in sorted(S["runs"].items()):
        e, c = r.get("experience") or {}, r.get("compute") or {}
        cpu = ((c.get("cpu_seconds") or 0) + (c.get("cpu_seconds_children") or 0)) / 3600
        wall = (c.get("wall_clock_seconds") or 0) / 3600
        arm = rid.split("-", 1)[0]
        t = tot.setdefault(arm, [0, 0.0, 0.0, 0])
        t[0] += 1
        t[1] += cpu
        t[2] += wall
        t[3] += e.get("agent_environment_transitions") or 0
        L.append(f"| {rid} | {r['status']} | {e.get('agent_environment_transitions', 0):,} | "
                 f"{e.get('inactive_slot_steps', 0):,} | {e.get('environment_ticks', 0):,} | "
                 f"{e.get('episodes_completed', 0):,} | {e.get('gradient_updates', 0):,} | "
                 f"{e.get('replayed_transitions', 0) or 0:,} | {e.get('imagined_model_transitions', 0) or 0:,} | "
                 f"{e.get('evaluation_transitions', 0):,} | {cpu:.3f} | {wall:.3f} | "
                 f"{(c.get('peak_rss_bytes') or 0) / 1e9:.2f} | {c.get('training_flops') or 0:.2e} |")
    L += ["", "| arm | runs | active transitions (sum) | CPU-h | wall-h (sum) |", "|---|---|---|---|---|"]
    for a in ARM_ORDER:
        if a in tot:
            n, cpu, wall, tr = tot[a]
            L.append(f"| {a} | {n} | {tr:,} | {cpu:.2f} | {wall:.2f} |")
    L.append(f"| **all** | {sum(v[0] for v in tot.values())} | {sum(v[3] for v in tot.values()):,} | "
             f"{sum(v[1] for v in tot.values()):.2f} | {sum(v[2] for v in tot.values()):.2f} |")
    return L


def main():
    p = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results" / "summary.json.gz"
    if p.suffix == ".gz":
        import gzip
        S = json.loads(gzip.decompress(p.read_bytes()))
    else:
        S = json.loads(p.read_text())
    out = [f"<!-- generated from {p.name} ({S['generated_utc']}, {S['source_commit'][:12]}) -->", "",
           "## Headline at each arm's final checkpoint", ""] + headline(S) + \
          ["## Common comparison point 3e5", ""] + headline(S, 300000) + \
          ["## Per-law (opportunity-graph) rates, held-out, final", ""] + laws(S) + \
          ["", "## Generalisation side by side (final)", ""] + generalisation(S) + \
          ["", "## WAIT ablation of construction actions (final)", ""] + ablation(S) + \
          ["", "## Screens and learns-at-all passes (every checkpoint)", ""] + screens(S) + \
          ["", "## Accounting per run", ""] + accounting(S)
    print("\n".join(out))


if __name__ == "__main__":
    main()
