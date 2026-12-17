"""Markdown tables for RESULTS.md from the main and meta summaries.

    python3 experiments/swm3/revision/make_tables.py > results/swm3/revision/tables.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRACK = HERE.parents[2]
sys.path.insert(0, str(HERE))
from report import ARMS, SHORT, table  # noqa: E402

RES = TRACK / "results" / "swm3" / "revision"


def pooled_table(s):
    ms = [("correct", "diag. acc", True), ("action_correct", "action acc", True), ("final_correct", "final diag.", True),
          ("noise_attr", "false noise", True), ("false_change", "false change", True), ("detected", "detected", True),
          ("delay", "delay", False), ("component_correct", "component", True), ("retention", "retention", True),
          ("adapt_cost", "adapt. cost", False), ("regret", "regret", False), ("probes", "probes", False)]
    lines = ["| arm | " + " | ".join(m[1] for m in ms) + " | ECE |", "|---|" + "---|" * (len(ms) + 1)]
    for a in ARMS:
        p = s["pooled"].get(a, {})
        row = []
        for m, _, pct in ms:
            v = p.get(m)
            if not v:
                row.append("-")
            elif pct:
                row.append(f"{100 * v['mean']:.1f} [{100 * v['lo']:.1f},{100 * v['hi']:.1f}]")
            else:
                row.append(f"{v['mean']:.1f} [{v['lo']:.1f},{v['hi']:.1f}]")
        e = s["ece"].get(a, {}).get("ece")
        row.append("-" if e is None else f"{e:.3f}")
        lines.append(f"| {SHORT[a]} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def paired_table(s):
    lines = ["| comparison | metric | mean diff | 95% CI |", "|---|---|---|---|"]
    for k, v in s["paired"].items():
        cmp_, m = k.split("|")
        scale = 1 if m in ("regret", "adapt_cost") else 100
        lines.append(f"| {cmp_} | {m} | {scale * v['mean']:.2f} | [{scale * v['lo']:.2f}, {scale * v['hi']:.2f}] |")
    return "\n".join(lines)


def combined_main(s):
    """arms x conditions: diag acc / false noise / false change / regret in one cell."""
    meta = s["meta"]
    lines = ["| condition | " + " | ".join(SHORT[a] for a in ARMS) + " |", "|---|" + "---|" * len(ARMS)]
    for c in meta["conditions"]:
        row = []
        for a in ARMS:
            cell = s["per_cell"].get(f"{a}|{c}", {})
            acc = cell.get("correct", {}).get("mean")
            fn = cell.get("noise_attr", {}).get("mean")
            fc = cell.get("false_change", {}).get("mean")
            rg = cell.get("regret", {}).get("mean")
            parts = [f"{100 * acc:.0f}" if acc is not None else "-",
                     f"{100 * fn:.0f}" if fn is not None else "·",
                     f"{100 * fc:.0f}" if fc is not None else "·",
                     f"{rg:.1f}" if rg is not None else "-"]
            row.append(" / ".join(parts))
        lines.append(f"| {c} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def meta_tables(m):
    ks = m["meta"]["Ks"]
    out = []
    for split, name in (("same", "(i) held-out streams, training family"), ("heldout", "(ii) held-out family")):
        lines = [f"**{name}** (n per K = {m['curve'][f'{split}|K=0']['n']} runs = streams x replicates)", "",
                 "| K | diag. acc | action acc | false noise | false change | adapt. cost | regret | component | ECE |",
                 "|---|---|---|---|---|---|---|---|---|"]
        for k in ks:
            c = m["curve"][f"{split}|K={k}"]

            def f(key, pct=True):
                v = c.get(key)
                if not v:
                    return "-"
                if pct:
                    return f"{100 * v['mean']:.1f} [{100 * v['lo']:.1f},{100 * v['hi']:.1f}]"
                return f"{v['mean']:.1f} [{v['lo']:.1f},{v['hi']:.1f}]"
            lines.append(f"| {k} | {f('correct')} | {f('action_correct')} | {f('noise_attr')} | {f('false_change')} | "
                         f"{f('adapt_cost', False)} | {f('regret', False)} | {f('component_correct')} | {c.get('ece')} |")
        kmax = max(ks)
        lines.append("")
        for mm in ("correct", "adapt_cost", "regret", "noise_attr", "false_change"):
            v = m["curve"].get(f"{split}|K{kmax}-K0|{mm}")
            if v:
                sc = 1 if mm in ("adapt_cost", "regret") else 100
                lines.append(f"- K={kmax} minus K=0, {mm}: {sc * v['mean']:.2f} [{sc * v['lo']:.2f}, {sc * v['hi']:.2f}] "
                             f"(paired, n = {v['n']})")
        lines.append("")
        lines.append("Per-condition diagnosis accuracy by K: " + "; ".join(
            f"{cond}: " + " / ".join(f"{100 * m['curve'][f'{split}|K={k}']['correct_by_condition'].get(cond, float('nan')):.0f}"
                                     for k in ks)
            for cond in sorted(m["curve"][f"{split}|K=0"]["correct_by_condition"])))
        out.append("\n".join(lines))
    pri = m["priors"]["0"]
    out.append("Learned priors, replicate 0 (K = 0 -> K = 80): " + json.dumps(pri.get("0")) + " -> " +
               json.dumps(pri.get(str(max(ks)))))
    return "\n\n".join(out)


def main():
    s = json.loads((RES / "main_summary.json").read_text())
    print("## Main table: diagnosis accuracy / false noise attribution / false change rate / regret\n")
    print("Cells: accuracy % / false-noise % (exception conditions only, else ·) / false-change % (stable-mechanism"
          " conditions only, else ·) / mean regret (errors per 320-case stream). 100 streams per cell.\n")
    print(combined_main(s))
    print("\n## Pooled over all 19 conditions (95% bootstrap CI)\n")
    print(pooled_table(s))
    print("\n## Paired differences (BMRE full minus other arm; percentage points, regret/adaptation in cases)\n")
    print(paired_table(s))
    for m, pct in (("correct", True), ("noise_attr", True), ("false_change", True), ("regret", False),
                   ("action_correct", True), ("final_correct", True), ("detected", True), ("delay", False),
                   ("component_correct", True), ("retention", True), ("adapt_cost", False), ("probes", False)):
        print(f"\n### {m} (95% CI)\n")
        print(table(s, m, pct))
    mp = RES / "meta_summary.json"
    if mp.exists():
        print("\n## Meta-learning (experience scaling)\n")
        print(meta_tables(json.loads(mp.read_text())))


if __name__ == "__main__":
    main()
