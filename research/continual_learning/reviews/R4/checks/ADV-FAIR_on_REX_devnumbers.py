"""ADV-FAIR (Round 4): re-derive every dev-seed number quoted in reviews/R3/SYN-SIMPLE/DESIGN.md §8.1 from the raw
per-seed files reviews/R3/SYN-SIMPLE/checks/out_b/*.json (written by SYN-SIMPLE's check B). Pure re-aggregation, no
learner is run. Mean ± 95% t half-width over the dev seeds present (0-2).

    PYTHONPATH=src taskset -c 52 /workspace/venvs/clr/bin/python reviews/R4/checks/ADV-FAIR_on_REX_devnumbers.py
Output: reviews/R4/checks/ADV-FAIR_on_REX_devnumbers.out (stdout copy) and .json
"""
import glob
import json
import os
import sys

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUTB = os.path.join(ROOT, "reviews", "R3", "SYN-SIMPLE", "checks", "out_b")
HERE = os.path.dirname(os.path.abspath(__file__))

cells = {}
for f in sorted(glob.glob(os.path.join(OUTB, "*__s*.json"))):
    d = json.load(open(f))
    cells.setdefault((d["family"], d["preset"], d["arm"], d["budget"]), []).append(d)

MiB = 2 ** 20


def get(fam, pre, arm, key, budget=MiB):
    L = cells.get((fam, pre, arm, budget))
    if not L:
        return None
    vals = []
    for d in L:
        src = d
        for part in key.split("."):
            src = src.get(part) if isinstance(src, dict) else None
        vals.append(src)
    return vals


def ci(v):
    if v is None:
        return None
    v = np.array([x for x in v if x is not None], float)
    if len(v) == 0:
        return None
    h = float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")
    return {"mean": float(v.mean()), "hw": h, "n": int(len(v)), "per_seed": [float(x) for x in v]}


def fmt(c):
    return "n/a" if c is None else f"{c['mean']:.3f} ± {c['hw']:.3f} (n={c['n']}; {', '.join(f'{x:.3f}' for x in c['per_seed'])})"


# (prediction, quoted text in DESIGN §8.1, list of (label, family, preset, arm, key, budget, quoted value))
CLAIMS = [
    ("P1a", "low-energy 1.000, unit-probe 1.000, span 1.000, ordinary 1.000", [
        ("low_energy", "E-B1", "calib", "rex0", "extras.low_energy_final_mean", MiB, 1.000),
        ("unit_probe", "E-B1", "calib", "rex0", "extras.low_energy_unit_probe_mean", MiB, 1.000),
        ("span", "E-B1", "calib", "rex0", "extras.span_final", MiB, 1.000),
        ("ordinary", "E-B1", "calib", "rex0", "extras.ordinary_final_mean", MiB, 1.000)]),
    ("P3a", "protected 0.579 vs fresh 0.544", [
        ("protected", "E-B3", "calib", "rex0", "summary.split_protected_mean", MiB, 0.579),
        ("fresh(final_mean)", "E-B3", "calib", "rex0", "summary.final_mean", MiB, 0.544)]),
    ("P3b/P3c", "REX 0.544 ± 0.062; replay 0.332 ± 0.856; ridge 0.831 ± 0.096", [
        ("rex", "E-B3", "calib", "rex0", "summary.final_mean", MiB, 0.544),
        ("replay", "E-B3", "calib", "replay", "summary.final_mean", MiB, 0.332),
        ("ridge", "E-B3", "calib", "ridge", "summary.final_mean", MiB, 0.831),
        ("rex boundary", "E-B3", "calib", "rex0", "summary.split_boundary_mean", MiB, None),
        ("ridge boundary", "E-B3", "calib", "ridge", "summary.split_boundary_mean", MiB, None),
        ("rex unseen", "E-B3", "calib", "rex0", "summary.split_unseen_region_mean", MiB, None),
        ("ridge unseen", "E-B3", "calib", "ridge", "summary.split_unseen_region_mean", MiB, None)]),
    ("P4a", "REX 0.609 ± 0.093; replay 0.633 ± 0.128; ridge 0.540 ± 0.053", [
        ("rex", "E-B4", "calib", "rex0", "summary.final_mean", MiB, 0.609),
        ("replay", "E-B4", "calib", "replay", "summary.final_mean", MiB, 0.633),
        ("ridge", "E-B4", "calib", "ridge", "summary.final_mean", MiB, 0.540)]),
    ("P4b", "novel 0.082, novelslot -0.241", [
        ("novel (summary.novel_mean = novel+novelslot pooled)", "E-B4", "calib", "rex0", "summary.novel_mean", MiB, 0.082),
        ("novel_comp (extras)", "E-B4", "calib", "rex0", "extras.novel_comp_mean", MiB, None),
        ("novelslot (extras)", "E-B4", "calib", "rex0", "extras.novelslot_mean", MiB, -0.241)]),
    ("P4d", "forgetting 0.017 vs replay 0.077", [
        ("rex", "E-B4", "calib", "rex0", "summary.forgetting_mean", MiB, 0.017),
        ("replay", "E-B4", "calib", "replay", "summary.forgetting_mean", MiB, 0.077),
        ("rex acq (just-trained)", "E-B4", "calib", "rex0", "summary.acq_mean", MiB, None),
        ("replay acq (just-trained)", "E-B4", "calib", "replay", "summary.acq_mean", MiB, None)]),
    ("P5c/P5d", "REX-0 0.658 ± 0.208, Bayes 0.996; REX-C 0.643", [
        ("rex0", "E-B5", "history", "rex0", "summary.final_mean", MiB, 0.658),
        ("bayes", "E-B5", "history", "rex0", "refs.bayes_final_mean", MiB, 0.996),
        ("rexc", "E-B5", "history", "rexc", "summary.final_mean", MiB, 0.643),
        ("rexc spawns", "E-B5", "history", "rexc", "resources.spawns", MiB, 0)]),
    ("P6a/P6b", "REX-0 0.240 ± 0.644; REX-C 0.970 ± 0.023; replay 0.743 ± 0.293 (P6b text: 'score at phase ends')", [
        ("rex0 final (last phase only)", "E-B6", "calib", "rex0", "summary.final_mean", MiB, 0.240),
        ("rexc final (last phase only)", "E-B6", "calib", "rexc", "summary.final_mean", MiB, 0.970),
        ("replay final (last phase only)", "E-B6", "calib", "replay", "summary.final_mean", MiB, 0.743),
        ("rex0 acq = mean over the 5 phase ends", "E-B6", "calib", "rex0", "summary.acq_mean", MiB, None),
        ("rexc acq = mean over the 5 phase ends", "E-B6", "calib", "rexc", "summary.acq_mean", MiB, None),
        ("replay acq = mean over the 5 phase ends", "E-B6", "calib", "replay", "summary.acq_mean", MiB, None)]),
    ("P6c", "savings 0.740 ± 0.142 (replay 0.059 ± 0.367)", [
        ("rexc", "E-B6", "calib", "rexc", "extras.savings", MiB, 0.740),
        ("replay", "E-B6", "calib", "replay", "extras.savings", MiB, 0.059),
        ("rex0", "E-B6", "calib", "rex0", "extras.savings", MiB, None),
        ("rexc other regimes", "E-B6", "calib", "rexc", "extras.final_on_other_regimes", MiB, None),
        ("replay other regimes", "E-B6", "calib", "replay", "extras.final_on_other_regimes", MiB, None)]),
    ("P6e sparse", "final 0.980, savings 0.704", [
        ("final", "E-B6", "sparse", "rexc", "summary.final_mean", MiB, 0.980),
        ("savings", "E-B6", "sparse", "rexc", "extras.savings", MiB, 0.704)]),
    ("P6e false spawn", "E-B4 0 spawns; E-B3 3-4 spawns on 2/3 seeds (final -0.33 / 0.20); E-B8 2-3 spawns 3/3 (0.837 vs 0.903)", [
        ("E-B4 rexc spawns", "E-B4", "calib", "rexc", "resources.spawns", MiB, None),
        ("E-B3 rexc spawns", "E-B3", "calib", "rexc", "resources.spawns", MiB, None),
        ("E-B3 rexc final", "E-B3", "calib", "rexc", "summary.final_mean", MiB, None),
        ("E-B8 rexc spawns", "E-B8", "h1000", "rexc", "resources.spawns", MiB, None),
        ("E-B8 rexc final", "E-B8", "h1000", "rexc", "summary.final_mean", MiB, 0.837),
        ("E-B8 rex0 final", "E-B8", "h1000", "rex0", "summary.final_mean", MiB, 0.903)]),
    ("P7a/P7b", "phase-2 0.763 ± 0.144, shell 0.764; phase-1 REX -0.762 ± 1.03, replay -0.826 ± 0.749, ridge -0.352 ± 1.62", [
        ("rex phase2", "E-B7", "calib", "rex0", "extras.phase2_final_mean", MiB, 0.763),
        ("rex shell", "E-B7", "calib", "rex0", "extras.shell_final", MiB, 0.764),
        ("rex phase1", "E-B7", "calib", "rex0", "extras.phase1_final_mean", MiB, -0.762),
        ("replay phase1", "E-B7", "calib", "replay", "extras.phase1_final_mean", MiB, -0.826),
        ("ridge phase1", "E-B7", "calib", "ridge", "extras.phase1_final_mean", MiB, -0.352)]),
    ("P8a/P8c/P8e", "REX 0.903 ± 0.049, replay 0.894 ± 0.005, ridge 0.719 ± 0.110; acq 0.824 vs 0.853; forgetting 0.014 vs 0.038; acq_minus_fresh +0.059 ± 0.141", [
        ("rex final", "E-B8", "h1000", "rex0", "summary.final_mean", MiB, 0.903),
        ("replay final", "E-B8", "h1000", "replay", "summary.final_mean", MiB, 0.894),
        ("ridge final", "E-B8", "h1000", "ridge", "summary.final_mean", MiB, 0.719),
        ("rex acq", "E-B8", "h1000", "rex0", "summary.acq_mean", MiB, 0.824),
        ("replay acq", "E-B8", "h1000", "replay", "summary.acq_mean", MiB, 0.853),
        ("rex new_mech acq", "E-B8", "h1000", "rex0", "extras.acq_by_type.new_mech", MiB, 0.417),
        ("replay new_mech acq", "E-B8", "h1000", "replay", "extras.acq_by_type.new_mech", MiB, 0.632),
        ("rex forgetting", "E-B8", "h1000", "rex0", "summary.forgetting_mean", MiB, 0.014),
        ("replay forgetting", "E-B8", "h1000", "replay", "summary.forgetting_mean", MiB, 0.038),
        ("rex acq_minus_fresh", "E-B8", "h1000", "rex0", "extras.acq_minus_fresh_mean", MiB, 0.059),
        ("replay acq_minus_fresh", "E-B8", "h1000", "replay", "extras.acq_minus_fresh_mean", MiB, None)]),
    ("P9a/P9b/P9c", "zero-shot 0.345; few-shot cumulative 0.373 vs fresh 0.623; unseen-region 0.791", [
        ("zero-shot (summary.novel_mean)", "E-B9", "calib", "rex0", "summary.novel_mean", MiB, 0.345),
        ("novel_dev_zero_shot", "E-B9", "calib", "rex0", "extras.novel_dev_zero_shot", MiB, None),
        ("few-shot cumulative", "E-B9", "calib", "rex0", "extras.few_shot_cumulative", MiB, 0.373),
        ("few-shot fresh", "E-B9", "calib", "rex0", "extras.few_shot_fresh", MiB, 0.623),
        ("unseen region", "E-B9", "calib", "rex0", "extras.unseen_region_mean", MiB, 0.791)]),
    ("P12a/P12b", "REX - replay: 64K 0.110 vs 0.444; 256K -0.048; 1M -0.024; 4M +0.033 (0.693 vs 0.660, forgetting 0.008 vs 0.062)", [
        ("rex 64K", "E-B12", "calib", "rex0", "summary.final_mean", 65536, 0.110),
        ("replay 64K", "E-B12", "calib", "replay", "summary.final_mean", 65536, 0.444),
        ("rex 256K", "E-B12", "calib", "rex0", "summary.final_mean", 262144, None),
        ("replay 256K", "E-B12", "calib", "replay", "summary.final_mean", 262144, None),
        ("rex 1M (= E-B4 calib)", "E-B4", "calib", "rex0", "summary.final_mean", MiB, None),
        ("replay 1M (= E-B4 calib)", "E-B4", "calib", "replay", "summary.final_mean", MiB, None),
        ("rex 4M", "E-B12", "calib", "rex0", "summary.final_mean", 4 * MiB, 0.693),
        ("replay 4M", "E-B12", "calib", "replay", "summary.final_mean", 4 * MiB, 0.660),
        ("rex 4M forgetting", "E-B12", "calib", "rex0", "summary.forgetting_mean", 4 * MiB, 0.008),
        ("replay 4M forgetting", "E-B12", "calib", "replay", "summary.forgetting_mean", 4 * MiB, 0.062)]),
    ("PX1", "REX 0.609 vs REX frozen at v0 0.290", [
        ("rex", "E-B4", "calib", "rex0", "summary.final_mean", MiB, 0.609),
        ("rex v0", "E-B4", "calib", "rex0_v0", "summary.final_mean", MiB, 0.290)]),
]


def main():
    out, res = [], {}
    pr = lambda s: (out.append(s), print(s))
    pr("# ADV-FAIR re-aggregation of SYN-SIMPLE check-B raw files (dev seeds)\n")
    for pid, quoted, items in CLAIMS:
        pr(f"## {pid}   quoted: {quoted}")
        res[pid] = []
        for label, fam, pre, arm, key, budget, q in items:
            c = ci(get(fam, pre, arm, key, budget))
            flag = ""
            if q is not None and c is not None:
                flag = "OK" if abs(c["mean"] - q) <= 0.0015 else f"MISMATCH (quoted {q})"
            pr(f"- {label:48s} [{fam} {pre} {arm} @{budget}] {key}: {fmt(c)} {flag}")
            res[pid].append({"label": label, "cell": [fam, pre, arm, budget], "key": key, "agg": c, "quoted": q,
                             "flag": flag})
        pr("")
    # paired differences used for P12a
    pr("## paired REX - replay differences by budget (seed-paired)")
    for b, fam in ((65536, "E-B12"), (262144, "E-B12"), (MiB, "E-B4"), (4 * MiB, "E-B12")):
        pre = "calib"
        r = get(fam, pre, "rex0", "summary.final_mean", b)
        p = get(fam, pre, "replay", "summary.final_mean", b)
        if r and p:
            dlt = ci([a - c for a, c in zip(r, p)])
            pr(f"- {b:>8d} B: {fmt(dlt)}")
            res.setdefault("P12a_paired", []).append({"budget": b, "agg": dlt})
    # byte use actually recorded in the raw files
    pr("\n## persistent_bytes recorded per cell (min..max over seeds) and its ratio to the budget")
    for k in sorted(cells):
        bts = [d.get("persistent_bytes") for d in cells[k] if "persistent_bytes" in d]
        if bts:
            pr(f"- {k}: {min(bts)}..{max(bts)}  ({max(bts) / k[3]:.3f} of budget)")
    json.dump(res, open(os.path.join(HERE, "ADV-FAIR_on_REX_devnumbers.json"), "w"), indent=1)
    open(os.path.join(HERE, "ADV-FAIR_on_REX_devnumbers.out"), "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
