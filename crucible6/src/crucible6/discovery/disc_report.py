"""Markdown tables of the R1 study summary (disc_study.summary) for DISCOVERY_PROTOCOL section 8. Kept apart from
disc_study.py, whose sha256 is the label commitment recorded in every unit of the runs.

    python -m crucible6.discovery.disc_report --out DIR --phase calibration|power
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .disc_study import TYPES


def _ci(r) -> str:
    if not r or r.get("rate") is None:
        return "-"
    lo, hi = r["ci95"]
    return f"{r['k']}/{r['n']} [{lo:.2f}, {hi:.2f}]"


def markdown(summ: dict, phase: str) -> str:
    """Per-type tables of one phase (for DISCOVERY_PROTOCOL section 8)."""
    ph = summ["phases"][phase]
    L = ["| type | chance rate (random / WAIT / replay) | reference obs_only VERIFIED | weak p50 | weak p30 | weak p15 | "
         "false positives (negatives + adversaries) | privileged: capability PASS / leak caught | MDE learner (E 4) / "
         "controller (E 1) |", "|---|---|---|---|---|---|---|---|---|"]
    for mt in TYPES:
        t = ph["per_type"].get(mt)
        if not t:
            continue
        cr = t.get("chance_rates") or {}
        md = (summ.get("mde_model_based") or {}).get(mt, {})
        f = lambda x: "-" if x is None else f"{x:.2f}"            # noqa: E731
        L.append(f"| {mt} | {f(cr.get('random'))} / {f(cr.get('wait_only'))} / {f(cr.get('contingency_shuffled_replay'))}"
                 f" | {_ci(t['sensitivity_reference'])} | {_ci(t['sensitivity_weak']['weak_p50'])} | "
                 f"{_ci(t['sensitivity_weak']['weak_p30'])} | {_ci(t['sensitivity_weak']['weak_p15'])} | "
                 f"{_ci(t['false_positive'])} | {_ci(t['privileged_capability'])} / {_ci(t['privileged_leak_detected'])}"
                 f" | {f((md.get('learner_E4') or {}).get('mde'))} / {f((md.get('controller_E1') or {}).get('mde'))} |")
    L += ["", "| type / case | role | VERIFIED | caught by target | candidate rate | effect vs max control | failed checks |",
          "|---|---|---|---|---|---|---|"]
    for k, e in ph["per_type_case"].items():
        fc = sorted({c for x in e["failed_checks"] for c in x})
        L.append(f"| {k} | {e['role']} | {e['verified']}/{e['trials']} | {_ci(e.get('caught_by_target'))} | "
                 f"{e.get('candidate_rate', float('nan')):.3f} | {e.get('effect_vs_max_control', float('nan')):+.3f} | "
                 f"{', '.join(fc) or '-'} |")
    po = ph["pooled"]
    L += ["", f"Pooled false positives: {_ci(po['false_positive_naive'])} (naive); cluster bootstrap over world sets "
              f"{po['false_positive_cluster']}. Adversaries caught by their target check: "
              f"{_ci(po['adversaries_caught_by_target'])}. Leak false alarms (observation-only arms): "
              f"{_ci(po['leak_false_alarm_observation_only'])}."]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--phase", required=True)
    x = ap.parse_args()
    print(markdown(json.loads((Path(x.out) / "summary.json").read_text()), x.phase))


if __name__ == "__main__":
    main()
