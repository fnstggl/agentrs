"""Markdown tables from a run_bench summary (and the meta-learning summary).

    python3 experiments/swm3/revision/report.py results/swm3/revision/main_summary.json [--metric correct ...]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ARMS = ("swm_diagnose", "bocpd_raw", "bocpd_robust", "bmre_full", "bmre_noprobe", "bmre_noprior")
SHORT = {"swm_diagnose": "SWM", "bocpd_raw": "BOCPD", "bocpd_robust": "rBOCPD", "bmre_full": "BMRE",
         "bmre_noprobe": "BMRE-noprobe", "bmre_noprior": "BMRE-noprior"}


def fmt(cell, m, pct=True, digits=0):
    v = cell.get(m)
    if not v:
        return "-"
    if pct:
        return f"{100 * v['mean']:.{digits}f} [{100 * v['lo']:.{digits}f},{100 * v['hi']:.{digits}f}]"
    return f"{v['mean']:.1f} [{v['lo']:.1f},{v['hi']:.1f}]"


def table(summ, metric, pct=True, conds=None, arms=ARMS):
    meta = summ["meta"]
    conds = conds or meta["conditions"]
    arms = [a for a in arms if a in meta["arms"]]
    lines = ["| condition | " + " | ".join(SHORT[a] for a in arms) + " |", "|---|" + "---|" * len(arms)]
    for c in conds:
        row = [fmt(summ["per_cell"].get(f"{a}|{c}", {}), metric, pct) for a in arms]
        if all(x == "-" for x in row):
            continue
        lines.append(f"| {c} | " + " | ".join(row) + " |")
    row = [fmt(summ["pooled"].get(a, {}), metric, pct) for a in arms]
    lines.append("| **pooled** | " + " | ".join(row) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("summary")
    ap.add_argument("--metric", nargs="*", default=["correct", "noise_attr", "false_change", "regret"])
    a = ap.parse_args()
    s = json.loads(Path(a.summary).read_text())
    for m in a.metric:
        pct = m not in ("regret", "delay", "delay_censored", "adapt_cost", "probes")
        print(f"\n### {m}\n")
        print(table(s, m, pct))
    print("\n### ECE\n")
    for arm, e in s["ece"].items():
        print(arm, e)
    print("\n### paired (bmre_full - other)\n")
    for k, v in s["paired"].items():
        print(k, v)


if __name__ == "__main__":
    main()
