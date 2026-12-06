#!/usr/bin/env python
"""Preregistered L1 statistics over one or more l1_run.py output directories (seeds may be split across runs).

    python crucible6/scripts/l1_analyze.py RUN_DIR [RUN_DIR ...] [--out analysis.json]

Per evaluation world w and policy: score_w = mean over the world's agents and eval episodes (first episode of every
agent), then the mean over learner (control) seeds. Tests: paired bootstrap over worlds of mean_w(trained - control)
for every co-primary metric x control (Holm across the 4), plus secondary read-outs (hierarchical bootstrap over
seeds and worlds, per-seed comparisons, WAIT-only diagnostic, action histograms). With fewer than the registered
number of seeds the verdict is reported as "INCOMPLETE" (pilot read-out only).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import l1_common as C
import numpy as np


def load(run_dirs):
    data = {}                                   # (policy, seed) -> {metric: [K, W, A]}
    for d in map(Path, run_dirs):
        for f in sorted((d / "eval").glob("*.npz")):
            name = f.stem
            if name == "wait_only":
                key = ("wait_only", 0)
            else:
                pol, s = name.rsplit("_seed", 1)
                key = (pol, int(s))
            if key in data:
                raise ValueError(f"duplicate evaluation {key} in {f}")
            z = np.load(f)
            data[key] = {k: z[k] for k in z.files}
    return data


def per_world(ev: dict, metric: str) -> np.ndarray:
    """[W] score: mean over episodes and agents, counting only recorded first episodes."""
    m = ev["recorded"].astype(np.float64)
    return (ev[metric] * m).sum(axis=(0, 2)) / np.maximum(m.sum(axis=(0, 2)), 1)


def analyze(data: dict, metrics=C.METRICS, controls=C.CONTROLS) -> dict:
    seeds = sorted({s for (p, s) in data if p == "trained"})
    out = {"experiment": C.EXPERIMENT_ID, "learner_seeds": seeds, "metrics": list(metrics),
           "complete": len(seeds) >= len(C.LEARNER_SEEDS), "tests": {}, "secondary": {}}
    pvals = {}
    for metric in list(metrics) + list(C.SECONDARY):
        S = {pol: np.stack([per_world(data[(pol, s)], metric) for s in seeds]) for pol in ("trained",) + tuple(controls)}
        means = {pol: float(v.mean()) for pol, v in S.items()}
        if ("wait_only", 0) in data:
            means["wait_only (Track D diagnostic)"] = float(per_world(data[("wait_only", 0)], metric).mean())
        row = {"means": means}
        for ctl in controls:
            diff = S["trained"].mean(0) - S[ctl].mean(0)
            bt = C.paired_bootstrap(diff)
            row[f"vs_{ctl}"] = bt
            row[f"vs_{ctl}_hierarchical"] = C.hierarchical_bootstrap(S["trained"], S[ctl])
            row[f"vs_{ctl}_per_seed_mean_diff"] = [float((S["trained"][i] - S[ctl][i]).mean()) for i in range(len(seeds))]
            if metric in metrics:
                pvals[f"{metric}|{ctl}"] = bt["p_one_sided"]
        (out["tests"] if metric in metrics else out["secondary"])[metric] = row
    adj = C.holm(pvals)
    passed = True
    for k, (padj, rej) in adj.items():
        metric, ctl = k.split("|")
        r = out["tests"][metric][f"vs_{ctl}"]
        r["p_holm"] = padj
        r["pass"] = bool(rej and r["ci95"][0] > 0)
        passed = passed and r["pass"]
    out["verdict"] = ("PASS" if passed else "NOT PASSED") if out["complete"] else \
        f"INCOMPLETE ({len(seeds)} of {len(C.LEARNER_SEEDS)} registered seeds; pilot read-out, no claim)"
    hist = {}
    for (pol, s), ev in data.items():
        h = ev["action_hist"].sum(0)
        hist.setdefault(pol, np.zeros_like(h))
        hist[pol] = hist[pol] + h
    out["action_frac"] = {p: (h / max(h.sum(), 1)).round(4).tolist() for p, h in hist.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = analyze(load(a.runs))
    txt = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
