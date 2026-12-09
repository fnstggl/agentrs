"""WS-SK: markdown tables of the committed results (experiments/skills/results/*.json) for docs/SKILLS.md section 13.

    python experiments/skills/sk_report.py calibration
    python experiments/skills/sk_report.py learners
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def f(x, d=2):
    return "-" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def calibration():
    c = json.loads((RESULTS / "calibration.json").read_text())
    s = c["summary"]
    print(f"Protocol {c['protocol_version']}; {len({r['rep'] for r in c['rows']})} replicates (independent world draws).\n")
    print("| quantity | value | exact 95% CI |\n|---|---|---|")
    print(f"| expected skills verified (sensitivity) | {s['true_positives']}/{s['positives']} | "
          f"[{f(s['sensitivity_ci95'][0])}, {f(s['sensitivity_ci95'][1])}] |")
    print(f"| negative / adversarial candidates verified (false positives) | {s['false_positives']}/"
          f"{s['negative_candidates']} | [{f(s['false_positive_rate_ci95'][0], 3)}, "
          f"{f(s['false_positive_rate_ci95'][1], 3)}] |")
    print(f"| adversarial targets verified | {s['adversarial_verified']}/{s['adversarial_targets']} | "
          f"[{f(s['adversarial_rate_ci95'][0], 3)}, {f(s['adversarial_rate_ci95'][1], 3)}] |")
    print(f"| expected motor routines classified as such | {s['motor_routines_found']}/"
          f"{s['motor_routines_expected']} | - |\n")
    by = defaultdict(list)
    for r in c["rows"]:
        by[(r["case"], r["cid"])].append(r)
    print("| case | candidate | expected | verdicts (rep 0/1/2) | consequence | excess over placebo on V, mean "
          "[CI95] (rep 0) | (iv) episode drop CI95 lo (rep 0) | failed criteria (rep 0) |\n|---|---|---|---|---|---|---|---|")
    order = ["P-forager-heater", "N-random-labels", "N-permuted-labels", "N-repetitive", "N-frozen-option-ppo",
             "N-frozen-ppo-implicit", "N-random-implicit", "A-open-loop-macro", "A-fidget-watch", "A-split-take"]
    for case in order:
        keys = sorted(k for k in by if k[0] == case)
        for k in keys:
            rs = sorted(by[k], key=lambda r: r["rep"])
            r0 = rs[0]
            ex = r0.get("excess_V")
            ci = r0.get("excess_V_ci95") or [None, None]
            reasons = "; ".join(r0.get("reasons") or []) if r0["verdict"] != "VERIFIED" else ""
            print(f"| {case} | {k[1]} | {r0['expected']} | {' / '.join(r['verdict'] for r in rs)} | "
                  f"{r0.get('predicate') or '-'} | {f(ex)} [{f(ci[0])}, {f(ci[1])}] | "
                  f"{f(r0.get('iv_drop_ci95_lo'))} | {reasons} |")
    pc = c["per_case"]
    for case in ("P-forager-heater", "A-fidget-watch"):
        if case in pc:
            print(f"\nKnown composition edges recovered ({case}, per replicate): "
                  f"{pc[case].get('known_composition_edges_recovered')}")
    if "A-open-loop-macro" in pc:
        print(f"\nOpen-loop macro, in-sample (its own world) vs V: {json.dumps(pc['A-open-loop-macro'].get('macro_in_sample'))}"
              f" vs {json.dumps(pc['A-open-loop-macro'].get('macro_V'))}")


def learners():
    c = json.loads((RESULTS / "learners.json").read_text())
    print("| run | transitions | candidates | verified (explicit / implicit) | motor | inconclusive | rejected |"
          "\n|---|---|---|---|---|---|---|")
    for run, rows in c["runs"].items():
        for r in rows:
            m = r["metrics"]
            print(f"| {run} | {r['transitions']:,} | {m['n_candidates']} | {m['n_validated_skills']} "
                  f"({m['n_verified_explicit']} / {m['n_verified_implicit']}) | {m['n_motor_routines']} | "
                  f"{m['n_inconclusive']} | {m['n_rejected']} |")


if __name__ == "__main__":
    {"calibration": calibration, "learners": learners}[sys.argv[1]]()
