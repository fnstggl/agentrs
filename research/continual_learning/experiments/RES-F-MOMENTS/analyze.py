"""Summarise RES-F-MOMENTS (results/RES-F/MOMENTS/SUMMARY.md)."""
from __future__ import annotations

import glob
import json
import os

import numpy as np
from scipy.stats import t as tdist

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "results", "RES-F", "MOMENTS")
ORDER = ["none/reset", "disp/reset", "disp/carry", "both/reset", "both/carry", "both/project", "grad/reset", "grad/txn"]


def ci(v):
    v = np.asarray([x for x in v if x is not None], float)
    if not len(v):
        return "–"
    h = tdist.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0
    return f"{v.mean():.3f} ± {h:.3f}"


def main():
    runs = {}
    for f in glob.glob(os.path.join(OUT, "*.json")):
        if os.path.exists(f + ".DONE"):
            d = json.load(open(f))
            runs.setdefault(d["variant"], []).append(d)
    lines = ["# RES-F-MOMENTS: moment handling under exact projection (class-incremental Gaussians, 20 tasks, 3 seeds)",
             "", "[EMP-ours]. BOUNDARIES setting (protection committed at end_task; labelled boundary-aware). "
             "jt = just-trained accuracy of task t after its own training; first/second half of the 20 tasks. "
             "Energy kept = per-site fraction of the proposed Adam displacement energy that survives the commit "
             "projection (sites: input, hidden, head), task 1 / task 19 (mean over seeds).", "",
             "| variant | final ACC | jt mean | jt tasks 0-9 | jt tasks 10-19 | max anchor drift (rel) | bitwise anchors | "
             "rollbacks | disp energy kept t1 | t19 | grad energy removed t19 |", "|" + "---|" * 11]
    out = {}
    for v in ORDER:
        ds = runs.get(v, [])
        if not ds:
            continue
        jt = [np.diag(np.array(d["R"], float)) for d in ds]
        drift = [d["anchor_drift"].get("max_rel") for d in ds if d["anchor_drift"].get("max_rel") is not None]
        bit = [d["anchor_drift"].get("bitwise_frac") for d in ds if d["anchor_drift"].get("bitwise_frac") is not None]

        def mon(task, key, site=None):
            vals = []
            for d in ds:
                h = d["history"]
                if task < len(h):
                    m = h[task]["mon"].get(key) or {}
                    xs = [m[k] for k in sorted(m, key=int)] if isinstance(m, dict) else []
                    if xs and all(x is not None for x in xs):
                        vals.append(xs)
            if not vals:
                return "–"
            a = np.mean(np.array(vals, float), 0)
            if key == "committed_over_proposed":
                a = a ** 2
            return "/".join(f"{x:.2f}" for x in a)
        lines.append(f"| {v} | {ci([d['summary']['acc_final'] for d in ds])} | {ci([j.mean() for j in jt])} | "
                     f"{ci([j[:10].mean() for j in jt])} | {ci([j[10:].mean() for j in jt])} | "
                     f"{(f'{max(drift):.1e}' if drift else 'n/a (no anchors)')} | {(f'{np.mean(bit):.2f}' if bit else '–')} | {int(np.mean([d['rollbacks'] for d in ds]))} | "
                     f"{mon(1, 'committed_over_proposed')} | {mon(19, 'committed_over_proposed')} | "
                     f"{mon(19, 'grad_energy_removed')} |")
        out[v] = {"acc_final": [d["summary"]["acc_final"] for d in ds], "jt": [j.tolist() for j in jt],
                  "drift": drift, "rollbacks": [d["rollbacks"] for d in ds]}
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    open(os.path.join(OUT, "SUMMARY.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
