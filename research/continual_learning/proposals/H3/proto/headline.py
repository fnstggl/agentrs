"""Compact per-stream headline tables for PROPOSAL.md §4.3 (reads results/streams/*.json). Prints markdown."""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze import fmt, rr  # noqa: E402
from clr.metrics import summarize  # noqa: E402

RES = os.path.join(HERE, "..", "results", "streams")
ORDER = ["ft", "fresh", "replay", "analytic", "nsp-exact", "nsp-gpm", "nsp-probe", "nsp-probe-m2", "nsp-slot",
         "psp-oracle", "psp-ridge", "kns-ridge", "kns-ridge-m2", "evo-repair"]


def main():
    runs = defaultdict(dict)
    for f in glob.glob(os.path.join(RES, "*.json")):
        d = json.load(open(f))
        runs[(d["stream"], d["learner"])][d["seed"]] = d
    for s in ("facts", "perm", "cig", "comp"):
        print(f"\n**{s}**\n")
        print("| learner | seeds | ACC final | worst task final | forgetting max | just-trained | plasticity vs fresh (late 20%) | "
              "probe max rel dev | routing acc | held-out R² | plasticity collapse task | persistent MB |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for l in ORDER:
            if (s, l) not in runs:
                continue
            M = defaultdict(list)
            for sd, d in sorted(runs[(s, l)].items()):
                fr = runs.get((s, "fresh"), {}).get(sd)
                sm = summarize(rr(d), fresh=rr(fr) if fr else None)
                for k in ("acc_final", "acc_final_min", "forgetting_max", "learning_acc", "plasticity_late_vs_fresh"):
                    M[k].append(sm.get(k))
                M["dev"].append(d.get("audit", {}).get("audit_max_rel"))
                M["route"].append(d.get("routing_acc"))
                M["held"].append(float(np.mean(d["heldout_scores"])) if d.get("heldout_scores") else None)
                M["mb"].append(d["result"]["resources"][-1].get("persistent_bytes", 0) / 1e6)
                dg = np.array([c[-1] for c in d["result"]["curves"]])
                if fr:
                    fd = np.array([c[-1] for c in fr["result"]["curves"]])
                    ma = np.convolve(dg, np.ones(5) / 5, "valid")
                    fma = np.convolve(fd, np.ones(5) / 5, "valid")
                    floor = 0.1 if s in ("perm",) else (0.005 if s == "cig" else -1.0)   # chance / zero level
                    rel = (ma - floor) / np.maximum(fma - floor, 1e-9)
                    idx = np.nonzero(rel < 0.5)[0]
                    M["collapse"].append(int(idx[0]) if len(idx) else None)
            dev = [v for v in M["dev"] if v is not None]
            col = M["collapse"]
            print(f"| {l} | {len(runs[(s, l)])} | {fmt(M['acc_final'])} | {fmt(M['acc_final_min'])} | "
                  f"{fmt(M['forgetting_max'])} | {fmt(M['learning_acc'])} | {fmt(M['plasticity_late_vs_fresh'], 2)} | "
                  f"{('%.1e' % max(dev)) if dev else 'n/a'} | {fmt(M['route'])} | {fmt(M['held'])} | "
                  f"{col if col else 'n/a'} | {np.mean(M['mb']):.1f} |")


if __name__ == "__main__":
    main()
