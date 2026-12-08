"""L2 statistics (contract v4 7.1: hierarchical bootstrap over seeds x worlds, Holm across controls, preregistered
minimum effects and the per-seed sign criterion, >= 4 of 5 seeds positive; D6-72 ruling 3: P and I both gate).

Scores are tables ``metric -> arm -> float [S_arm, W]``: one value per (learner seed, sealed world), the same world
order in every arm of a metric. P: the per-world P_primary of the arm's predictor (scoring.summarise ->
per_world[world][name]["P_primary"]; `p_table`). I: the per-world mean of I over the world's agent-episodes (intake;
`i_table`). Deterministic baselines have one row (S = 1).

`decide` reuses the L1-A2 code (evalx.l1a2.hierarchical_replicates: worlds resampled with the same draw for every arm,
seeds resampled per arm; evalx.l1a2.holm). For each metric and gating test (candidate vs control c, margin m):
delta = mean(candidate) - mean(c); replicates of the delta; ci95 = 2.5 / 97.5 percentiles; one-sided p for
H0: delta <= m is (1 + #{delta* - m <= 0}) / (n + 1); Holm within the metric; per-seed rule (protocol). A test passes
iff p_holm < alpha, ci95[0] - m > 0 and the per-seed rule holds. A world column that is NaN in any arm of a metric
(e.g. a world without primary entries; identical for every predictor because the primary query set is common) is
dropped from that metric for every arm, and the count is reported.

Verdicts per metric: PASS (every gating test present and passing), FAIL (some present test fails), INCOMPLETE (a
gating arm is missing and no present test fails), NOT_SCORED (no scores). L2: PASS iff P and I both PASS; otherwise
NOT_PASSED (or INCOMPLETE), with each half reported.
"""
from __future__ import annotations

import numpy as np

from .. import l1a2 as L
from .protocol import PAIRED_BY_SEED, PRIMARY_P


def p_table(summaries: list, name: str, worlds: list | None = None) -> np.ndarray:
    """[S, W] per-world P_primary of predictor `name`, one summary per learner seed (len 1 for a baseline)."""
    if worlds is None:
        worlds = list(summaries[0]["per_world"])
    rows = []
    for sm in summaries:
        if list(sm["per_world"]) != list(worlds) and set(sm["per_world"]) != set(worlds):
            raise ValueError("summaries cover different worlds")
        rows.append([np.nan if sm["per_world"][w][name][PRIMARY_P] is None else sm["per_world"][w][name][PRIMARY_P]
                     for w in worlds])
    return np.asarray(rows, np.float64)


def i_table(per_seed_world_I) -> np.ndarray:
    """[S, W] from a list over seeds of per-world I lists (intake.summarise(...) 'per_world_I' style)."""
    return np.asarray([[np.nan if x is None else float(x) for x in row] for row in per_seed_world_I], np.float64)


def _drop_nan_worlds(tab: dict) -> tuple[dict, int]:
    W = {np.asarray(v).shape[1] for v in tab.values()}
    if len(W) != 1:
        raise ValueError(f"arms disagree on the number of worlds: {sorted(W)}")
    keep = np.ones(W.pop(), bool)
    for v in tab.values():
        keep &= np.all(np.isfinite(np.asarray(v, np.float64)), axis=0)
    return {a: np.asarray(v, np.float64)[:, keep] for a, v in tab.items()}, int((~keep).sum())


def _per_seed(cand: np.ndarray, ctrl: np.ndarray, paired: bool, need: int) -> dict:
    cm = cand.mean(axis=1)
    if paired and ctrl.shape[0] == cand.shape[0]:
        d = cm - ctrl.mean(axis=1)
    else:
        paired = False
        d = cm - ctrl.mean()
    n_pos = int(np.sum(d > 0))
    return {"per_seed_delta": d.tolist(), "paired_by_seed": paired, "positive_seeds": n_pos, "required": int(need),
            "pass": bool(n_pos >= need)}


def _metric(metric: str, tab: dict, decision: dict) -> dict:
    tests_def = [tuple(t) for t in decision["tests"][metric]]
    margin = decision["min_effect"][metric]
    if margin is None:
        raise ValueError(f"min_effect[{metric!r}] is not set (margins are registered before scoring)")
    margin = float(margin)
    n = int(decision["bootstrap_resamples"])
    alpha = float(decision["alpha"])
    need = int(decision["per_seed"]["min_positive_seeds"])
    stream = decision["bootstrap_stream"]
    if not stream:
        raise ValueError("bootstrap_stream is not set")
    missing = sorted({a for t in tests_def for a in t if a not in tab or np.asarray(tab[a]).size == 0})
    arms = sorted({a for t in tests_def for a in t if a not in missing})
    out = {"metric": metric, "margin": margin, "missing_arms": missing, "tests": {}}
    if not arms or tests_def[0][0] in missing:
        out["verdict"] = "INCOMPLETE" if missing else "NOT_SCORED"
        return out
    clean, dropped = _drop_nan_worlds({a: tab[a] for a in arms})
    out["dropped_worlds"] = dropped
    out["n_worlds"] = int(next(iter(clean.values())).shape[1])
    if out["n_worlds"] == 0:
        out["verdict"] = "NOT_SCORED"
        return out
    reps = L.hierarchical_replicates(clean, n, f"{stream}/{metric}")
    pvals = {}
    for cand, ctrl in tests_def:
        if ctrl in missing:
            continue
        name = f"{metric}:{cand}_vs_{ctrl}"
        a, b = clean[cand], clean[ctrl]
        d = reps[cand] - reps[ctrl]
        lo, hi = np.percentile(d, [2.5, 97.5])
        p = float((1 + np.sum(d - margin <= 0)) / (n + 1))
        pvals[name] = p
        out["tests"][name] = {"candidate": cand, "control": ctrl, "candidate_mean": float(a.mean()),
                              "control_mean": float(b.mean()), "delta": float(a.mean() - b.mean()),
                              "ci95": [float(lo), float(hi)], "ci95_lo_minus_margin": float(lo - margin),
                              "p_one_sided": p, "n_seeds": {"candidate": int(a.shape[0]), "control": int(b.shape[0])},
                              "per_seed_rule": _per_seed(a, b, ctrl in PAIRED_BY_SEED, need)}
    adj = L.holm(pvals, alpha)
    for name, t in out["tests"].items():
        t["p_holm"], rej = adj[name]
        t["pass"] = bool(rej and t["ci95_lo_minus_margin"] > 0 and t["per_seed_rule"]["pass"])
    if any(not t["pass"] for t in out["tests"].values()):
        out["verdict"] = "FAIL"
    elif missing:
        out["verdict"] = "INCOMPLETE"
    else:
        out["verdict"] = "PASS"
    return out


def decide(scores: dict, decision: dict) -> dict:
    """scores: {"P": {arm: [S, W]}, "I": {arm: [S, W]}} (either may be absent). See the module docstring."""
    res = {}
    for metric in ("P", "I"):
        if metric not in scores or not scores[metric]:
            res[metric] = {"metric": metric, "verdict": "NOT_SCORED", "tests": {}}
        else:
            res[metric] = _metric(metric, scores[metric], decision)
    v = [res[m]["verdict"] for m in ("P", "I")]
    if all(x == "PASS" for x in v):
        verdict = "PASS"
    elif any(x == "FAIL" for x in v):
        verdict = "NOT_PASSED"
    else:
        verdict = "INCOMPLETE"
    return {"verdict": verdict, "halves": {m: res[m]["verdict"] for m in ("P", "I")}, "P": res["P"], "I": res["I"],
            "alpha": float(decision["alpha"]), "bootstrap_resamples": int(decision["bootstrap_resamples"])}
