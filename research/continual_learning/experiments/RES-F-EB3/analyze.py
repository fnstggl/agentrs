"""RES-F-EB3 analysis: the gap between exact preservation of the protected samples and capability retention.

Reads the clr.evalx cell directories results/RES-F/EB3/<config>__s<seed>/ (R.npz, cell.json, metrics.json) and
writes results/RES-F/EB3/SUMMARY.md + summary.json. Per learner and split (protected = the stored training samples,
sealed = fresh old-task samples, boundary = 1.6-2.4 sigma shell, unseen_region = held-out blobs, novel = zero-shot
never-trained compositions): acquisition (score in the row where the capability was just learned), final score,
mean / worst forgetting F_i = max_{r >= learned} R[r,i] - R[final,i], and the protected-split score change
max |R_protected[r,i] - R_protected[learned,i]| (0 = protected outputs untouched as far as the score can tell)."""
from __future__ import annotations

import glob
import json
import os

import numpy as np
from scipy.stats import t as tdist

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(ROOT, "results", "RES-F", "EB3")
SPLITS = ["protected", "sealed", "boundary", "unseen_region"]
ORDER = ["eb3-analytic-rf1024", "eb3-ft", "eb3-disp", "eb3-both", "eb3-both-cfhead", "eb3-both-cfhead-lam1", "eb3-both-cfhead-grow",
         "eb3-cfhead-frozen-trunk"]


def ci(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if not len(v):
        return None, None
    h = float(tdist.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None
    return float(v.mean()), h


def f(mh, d=3):
    m, h = mh
    return "–" if m is None else f"{m:.{d}f}" + (f" ± {h:.{d}f}" if h is not None else "")


def cell_stats(d: str) -> dict:
    z = np.load(os.path.join(d, "R.npz"))
    cj = json.load(open(os.path.join(d, "cell.json")))
    met = json.load(open(os.path.join(d, "metrics.json")))
    lr = z["learned_row"]
    out = {"config": cj["config"], "seed": cj["seed"].get("seed"), "flags": met.get("flags"),
           "integrity": met.get("A", {}).get("verdict"), "D_late_ratio_to_fresh": met.get("D", {}).get("late_ratio_to_fresh")}
    trained = np.flatnonzero(lr >= 0)
    novel = np.flatnonzero(lr < 0)
    for s in SPLITS:
        k = f"R_{s}"
        if k not in z.files:
            continue
        R = z[k]
        acq = np.array([R[lr[i], i] for i in trained])
        fin = R[-1, trained]
        forg = np.array([np.nanmax(R[lr[i]:, i]) - R[-1, i] for i in trained])
        old = trained[lr[trained] < R.shape[0] - 1]
        out[s] = {"acq": float(np.nanmean(acq)), "final": float(np.nanmean(fin)), "final_min": float(np.nanmin(fin)),
                  "forg_mean": float(np.nanmean(forg[np.isin(trained, old)])) if len(old) else None,
                  "forg_worst": float(np.nanmax(forg[np.isin(trained, old)])) if len(old) else None}
        k10 = max(1, len(acq) // 3)
        out[s]["acq_first_third"] = float(np.nanmean(acq[:k10]))
        out[s]["acq_last_third"] = float(np.nanmean(acq[-k10:]))
        if s == "protected":
            ch = [np.nanmax(np.abs(R[lr[i]:, i] - R[lr[i], i])) for i in trained]
            out[s]["score_change_max"] = float(np.nanmax(ch))
    if "R_sealed" in z.files and len(novel):
        out["novel_final"] = float(np.nanmean(z["R_sealed"][-1, novel]))
    return out


def main():
    cells = {}
    for d in sorted(glob.glob(os.path.join(RES, "eb3-*__s*"))):
        if not os.path.exists(os.path.join(d, "DONE.json")):
            continue
        st = cell_stats(d)
        cells.setdefault(st["config"], []).append(st)
    lines = ["# RES-F-EB3: generalisation under protected updates (E-B3 defaults, 30 tasks, dev seeds) [EMP-ours]", "",
             "clr.evalx separate-process evaluator, BOUNDARIES setting (end_task at hidden segment ends — labelled "
             "boundary-aware; used only to decide when the 16 designated samples are protected). Scores are R² "
             "(higher is better). acq = score in the evaluation row after the capability was learned; F = "
             "max-previous minus final.", "",
             "| learner | split | acq | acq first third of tasks | acq last third | final | worst final | F mean | F worst |",
             "|---|---|---|---|---|---|---|---|---|"]
    summary = {}
    for c in ORDER:
        ds = cells.get(c, [])
        if not ds:
            continue
        for s in SPLITS:
            rows = [x[s] for x in ds if s in x]
            if not rows:
                continue
            g = lambda k: f(ci([r.get(k) for r in rows]))  # noqa: E731
            lines.append(f"| {c} ({len(ds)}) | {s} | {g('acq')} | {g('acq_first_third')} | {g('acq_last_third')} | "
                         f"{g('final')} | {g('final_min')} | {g('forg_mean')} | {g('forg_worst')} |")
            summary.setdefault(c, {})[s] = rows
        nv = [x.get("novel_final") for x in ds]
        lines.append(f"| {c} | novel (zero-shot) | – | – | – | {f(ci(nv))} | – | – | – |")
    lines += ["", "## The key number: protected vs fresh / boundary / unseen (final scores, paired per seed)", "",
              "| learner | protected - sealed | sealed - boundary | sealed - unseen | protected-split score change max | "
              "sealed F mean vs protected F mean | integrity (A) |", "|---|---|---|---|---|---|---|"]
    for c in ORDER:
        ds = cells.get(c, [])
        if not ds or "protected" not in ds[0]:
            continue
        gap = lambda a, b: f(ci([x[a]["final"] - x[b]["final"] for x in ds if a in x and b in x]))  # noqa: E731
        lines.append(f"| {c} | {gap('protected', 'sealed')} | {gap('sealed', 'boundary')} | {gap('sealed', 'unseen_region')} | "
                     f"{max(x['protected'].get('score_change_max', np.nan) for x in ds):.1e} | "
                     f"{f(ci([x['sealed']['forg_mean'] for x in ds]))} vs {f(ci([x['protected']['forg_mean'] for x in ds]))} | "
                     f"{sorted(set(str(x['integrity']) for x in ds))} |")
    lines += ["", "Flags raised by the evaluator (per cell): " + "; ".join(
        f"{c}: {sorted(set(k for x in cells.get(c, []) for k, v in (x['flags'] or {}).items() if v))}"
        for c in ORDER if c in cells)]
    json.dump({"cells": cells}, open(os.path.join(RES, "analysis.json"), "w"), indent=1, default=str)
    open(os.path.join(RES, "ANALYSIS.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
