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


def load(run_dirs, comparison_dirs=(), eval_subdir="eval"):
    """(policy, seed) -> {metric: [K, W, A]}. Runs in `comparison_dirs` contribute only their trained learner, under
    the policy name "ppo_plain" (L1-B's plain PPO arm); their controls duplicate the treatment runs' and are skipped."""
    data = {}
    sets = set()
    for d, comp in [(Path(r), False) for r in run_dirs] + [(Path(r), True) for r in comparison_dirs]:
        marker = d / eval_subdir / "WORLD_SET_COMMITMENT"      # written by l1_reeval.py
        if marker.exists():
            sets.add(marker.read_text().strip())
        else:
            sets.add(json.loads((d / "manifest.json").read_text())["eval_world_seeds"]["sha256_commitment"])
        for f in sorted((d / eval_subdir).glob("*.npz")):
            name = f.stem
            if name == "wait_only":
                if comp:
                    continue
                key = ("wait_only", 0)
            else:
                pol, s = name.rsplit("_seed", 1)
                if comp and pol != "trained":
                    continue
                key = ("ppo_plain" if comp else pol, int(s))
            if key in data:
                raise ValueError(f"duplicate evaluation {key} in {f}")
            z = np.load(f)
            data[key] = {k: z[k] for k in z.files}
    if len(sets) != 1:
        raise ValueError("runs were evaluated on different world sets; paired comparison impossible")
    return data


def per_world(ev: dict, metric: str) -> np.ndarray:
    """[W] score: mean over episodes and agents, counting only recorded first episodes."""
    m = ev["recorded"].astype(np.float64)
    return (ev[metric] * m).sum(axis=(0, 2)) / np.maximum(m.sum(axis=(0, 2)), 1)


def analyze(data: dict, metrics=C.METRICS, controls=C.CONTROLS) -> dict:
    seeds = sorted({s for (p, s) in data if p == "trained"})
    out = {"learner_seeds": seeds, "metrics": list(metrics),
           "complete": len(seeds) >= len(C.LEARNER_SEEDS), "tests": {}, "secondary": {}}
    pvals = {}
    present = set(next(iter(data.values())).keys())
    secondary = [m for m in ("ep_chem_net", "ep_len", "ep_energy_in", "ep_energy_net", "ep_react_ok", "ep_return")
                 if m not in metrics and m in present]
    for metric in list(metrics) + secondary:
        S = {pol: (np.stack([per_world(data[("wait_only", 0)], metric)] * len(seeds)) if pol == "wait_only" else
                   np.stack([per_world(data[(pol, s)], metric) for s in seeds])) for pol in ("trained",) + tuple(controls)}
        if any(p == "ppo_plain" for p, _ in data):
            ps = sorted({s for (p, s) in data if p == "ppo_plain"})
            means_plain = float(np.stack([per_world(data[("ppo_plain", s)], metric) for s in ps]).mean())
        else:
            means_plain = None
        means = {pol: float(v.mean()) for pol, v in S.items()}
        if ("wait_only", 0) in data:
            means["wait_only (Track D diagnostic)"] = float(per_world(data[("wait_only", 0)], metric).mean())
        if means_plain is not None:
            means["ppo_plain (comparison)"] = means_plain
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
    if any(p == "ppo_plain" for p, _ in data):           # L1-B secondary family: RND vs plain PPO
        ps = sorted({s for (p, s) in data if p == "ppo_plain"})
        fam, pv = {}, {}
        for metric in metrics:
            a = np.stack([per_world(data[("trained", s)], metric) for s in seeds]).mean(0)
            b = np.stack([per_world(data[("ppo_plain", s)], metric) for s in ps]).mean(0)
            fam[metric] = C.paired_bootstrap(a - b)
            pv[metric] = fam[metric]["p_one_sided"]
        for k, (padj, rej) in C.holm(pv).items():
            fam[k]["p_holm"] = padj
            fam[k]["supports_improvement"] = bool(rej and fam[k]["ci95"][0] > 0)
        out["vs_plain_ppo"] = {"plain_ppo_seeds": ps, "tests": fam}
    hist = {}
    for (pol, s), ev in data.items():
        h = ev["action_hist"].sum(0)
        hist.setdefault(pol, np.zeros_like(h))
        hist[pol] = hist[pol] + h
    out["action_frac"] = {p: (h / max(h.sum(), 1)).round(4).tolist() for p, h in hist.items()}
    return out


def _window_mean(rows, key):
    """Episode-weighted mean of a per-rollout episode statistic over rows (rows without ended episodes skipped)."""
    w = [(r[key], r["episodes"]) for r in rows if r.get(key) is not None and r.get("episodes", 0) > 0]
    return float(sum(v * n for v, n in w) / sum(n for _, n in w)) if w else None


def _action_fracs(rows, cfg=C.CFG):
    from crucible6 import schema
    h = np.sum([r["action_hist"] for r in rows], axis=0)
    h = h / max(h.sum(), 1)
    K = cfg.chemistry.n_species
    return {"wait": float(h[schema.A_WAIT]), "move": float(h[schema.A_MOVE]),
            "turn": float(h[schema.A_TURN_L] + h[schema.A_TURN_R]), "grasp": float(h[4:4 + K].sum()),
            "release": float(h[4 + K:4 + 2 * K].sum()), "react": float(h[schema.a_react(cfg)]),
            "apply_heat": float(h[schema.a_heat(cfg)]), "emit": float(h[schema.a_emit(cfg, 0):].sum())}


def curve_summary(run_dir, n_points: int = 10, keys=("ep_len", "ep_energy_in", "ep_react_ok", "ep_energy_net",
                                                     "ep_return")) -> dict:
    """Training-curve read-out: episode-weighted means over n_points equal windows of updates, per seed, plus the
    controls' training-world statistics (same rollout schedule)."""
    d = Path(run_dir)
    out = {}
    for f in sorted(d.glob("seed*/curve.json")):
        rows = json.loads(f.read_text())
        n = len(rows)
        pts = []
        for i in range(n_points):
            win = rows[i * n // n_points:(i + 1) * n // n_points]
            pt = {"agent_steps_end": win[-1]["agent_steps"], "entropy": float(np.mean([r["entropy"] for r in win]))}
            pt.update({k: _window_mean(win, k) for k in keys})
            pt["actions"] = _action_fracs(win)
            pts.append(pt)
        out[f.parent.name] = pts
    cc = d / "control_curves.json"
    if cc.exists():
        ctrl = json.loads(cc.read_text())
        out["controls_training_worlds"] = {name: dict({k: _window_mean(rows, k) for k in keys},
                                                      actions=_action_fracs(rows)) for name, rows in ctrl.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=None)
    ap.add_argument("--curves", action="store_true", help="print the training-curve read-out instead")
    ap.add_argument("--comparison", nargs="*", default=[], help="L1-B plain PPO runs (secondary comparison)")
    ap.add_argument("--eval-subdir", default="eval", help="eval (as run) or eval_v2 (l1_reeval.py)")
    ap.add_argument("--metrics", nargs="*", default=list(C.METRICS))
    ap.add_argument("--controls", nargs="*", default=list(C.CONTROLS), help="random frozen [wait_only]")
    a = ap.parse_args()
    if a.curves:
        print(json.dumps({r: curve_summary(r) for r in a.runs}, indent=1))
        return
    res = analyze(load(a.runs, a.comparison, a.eval_subdir), metrics=tuple(a.metrics), controls=tuple(a.controls))
    txt = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
