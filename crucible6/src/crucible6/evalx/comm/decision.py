"""Decision-rule templates for L3 and L8 (INTERFACE_CONTRACTS_v3 8.5; ruling M9: PRIMARY statistics are
meaning-free; ruling M10: shared-policy runs are report-only).

A template is a registry-ready dict (numbers to be fixed in docs/EXPERIMENT_REGISTRY.json BEFORE any run); the
matching ``evaluate_*`` applies it to the measured data and returns pass/fail per component. Nothing here chooses
a threshold: ``delta_Y`` and the budget come from the registered entry.

L3 PRIMARY (all must hold):
  (a) task benefit vs every evaluation control: for c in C1, C2, C3 the paired hierarchical bootstrap (learner seeds
      x sealed worlds) of Y(C0) - Y(c) has CI lower bound > delta_Y and Holm-adjusted one-sided p (H0: diff <= delta_Y)
      < alpha;
  (c) causal influence: mean listener CIC (or the Track D flip rate) has a hierarchical CI lower bound > 0;
  (d) learned, not innate: Y_trained(C0) - Y_init(C0) and Y(C0) - Y(C5 matched-compute no-channel training) both
      exceed delta_Y (CI lower bounds, Holm over the two);
  and the population is >= 2 INDEPENDENT learners (or groups) with >= n_seeds_min seeds. A shared-policy population
  is evaluated the same way but labelled report-only and never passes L3.
L3 SECONDARY (reported; gating only if the registered rule says so): (b) I(M; Z) above its permutation null
  (p < mi_alpha) for the registered meaning Z, and the EGG code metrics (topsim, posdis, bosdis vs permuted controls).

L8 PRIMARY: (a) AUC of the learning curve over the registered budget: C0 populations exceed C5 (no channel) and
  marks-disabled populations by delta_auc (hierarchical bootstrap over seeds x worlds, Holm over the two); (b) a
  mid-training channel ablation reduces later Y (paired, CI lower bound > 0); (c) records: the D6-21 removal test on
  marks written by agents reduces other agents' Y beyond the placebo distribution (fraction of probes beyond the
  placebo distribution >= the registered minimum).
"""
from __future__ import annotations

import numpy as np

from .. import stats

INDEPENDENT_MODES = ("independent", "groups")


def l3_template(experiment_id: str, outcome: str, delta_Y: float, meaning: str | None = None, alpha: float = 0.05,
                mi_alpha: float = 0.01, n_seeds_min: int = 5, n_resamples: int = 10_000,
                controls=("C1", "C2", "C3"), gate_secondary: bool = False) -> dict:
    return {"rule": "L3/v1-template", "experiment_id": experiment_id, "outcome_Y": outcome, "delta_Y": float(delta_Y),
            "alpha": alpha, "controls": list(controls), "n_seeds_min": int(n_seeds_min), "n_resamples": n_resamples,
            "primary": ["a: Y(C0) - Y(c) > delta_Y for every control c (hierarchical bootstrap, Holm)",
                        "c: mean CIC (or flip rate) hierarchical CI lower bound > 0",
                        "d: Y_trained(C0) - Y_init(C0) > delta_Y and Y(C0) - Y(C5) > delta_Y (Holm over the two)",
                        "population: >= 2 independent learners or groups; shared-policy runs are report-only"],
            "secondary": {"meaning": meaning, "mi_alpha": mi_alpha, "metrics": ["I(M;Z) vs permutation null",
                                                                                "topsim", "posdis", "bosdis"],
                          "gating": bool(gate_secondary)}}


def _tests_vs_delta(diffs: dict, delta: float, alpha: float, n_resamples: int, seed: int) -> dict:
    res = {k: stats.hierarchical_bootstrap(d, n_resamples, seed + i, delta=delta) for i, (k, d) in
           enumerate(sorted(diffs.items()))}
    adj = stats.holm_dict({k: r["p_one_sided"] for k, r in res.items()}, alpha)
    for k, r in res.items():
        r["p_holm"], r["rejected"] = adj[k]
        r["pass"] = bool(r["ci"][0] > delta and adj[k][1])
    return res


def evaluate_l3(rule: dict, Y: dict, Y_init, cic_by_seed_episode, population: dict, secondary: dict | None = None,
                seed: int = 0) -> dict:
    """Y: {"C0": [S, W], "C1": ..., "C2": ..., "C3": ..., "C5": [S, W]} outcome per learner seed x sealed world (C1-C3
    on the same checkpoints as C0; C5 a matched-compute run on the same seeds and worlds). Y_init: [S, W] C0 outcome of
    the untrained initial learners. cic_by_seed_episode: [S, E] mean CIC (or flip rate) per learner seed and
    evaluation episode. population: {"mode": "independent" | "groups" | "shared", "n_learners": int}.
    secondary: {"mi": metrics.mi_test(...) result, ...} (optional)."""
    d = rule["delta_Y"]
    alpha, R = rule["alpha"], rule["n_resamples"]
    C0 = np.asarray(Y["C0"], np.float64)
    a = _tests_vs_delta({c: C0 - np.asarray(Y[c], np.float64) for c in rule["controls"]}, d, alpha, R, seed)
    cic = stats.hierarchical_bootstrap(np.asarray(cic_by_seed_episode, np.float64), R, seed + 50, delta=0.0)
    cic["pass"] = bool(cic["ci"][0] > 0)
    dd = _tests_vs_delta({"trained_vs_init": C0 - np.asarray(Y_init, np.float64),
                          "C0_vs_C5": C0 - np.asarray(Y["C5"], np.float64)}, d, alpha, R, seed + 100)
    mode = population.get("mode")
    independent = mode in INDEPENDENT_MODES and int(population.get("n_learners", 0)) >= 2
    seeds_ok = C0.shape[0] >= rule["n_seeds_min"]
    primary_pass = all(r["pass"] for r in a.values()) and cic["pass"] and all(r["pass"] for r in dd.values())
    sec = {}
    if secondary and secondary.get("mi") is not None:
        if secondary["mi"].get("null", "message") == "message":
            raise ValueError("the MI secondary needs a cluster-level null: mi_test(..., groups=<world of each "
                             "message>) (C6-COMM-1(b): a per-message null is anti-conservative)")
        sec["mi_above_null"] = bool(secondary["mi"]["p"] < rule["secondary"]["mi_alpha"])
        sec["mi_null"] = secondary["mi"]["null"]
    sec_ok = (not rule["secondary"]["gating"]) or sec.get("mi_above_null", False)
    out = {"rule": rule["rule"], "experiment_id": rule["experiment_id"],
           "a_task_benefit_vs_controls": a, "c_causal_influence": cic, "d_learned": dd,
           "population": {"mode": mode, "n_learners": population.get("n_learners"), "independent": independent,
                          "n_seeds": int(C0.shape[0]), "seeds_ok": seeds_ok},
           "secondary": sec, "primary_pass": bool(primary_pass)}
    if mode == "shared":
        out["report_only"] = "shared-policy population (ruling M10): never evidence that two learners agreed"
    out["pass"] = bool(primary_pass and independent and seeds_ok and sec_ok and mode != "shared")
    return out


def l8_template(experiment_id: str, outcome: str, budget: float, delta_auc: float, delta_ablation: float = 0.0,
                record_min_fraction: float = 0.5, alpha: float = 0.05, n_seeds_min: int = 5,
                n_resamples: int = 10_000) -> dict:
    return {"rule": "L8/v1-template", "experiment_id": experiment_id, "outcome_Y": outcome, "budget": float(budget),
            "delta_auc": float(delta_auc), "delta_ablation": float(delta_ablation),
            "record_min_fraction": float(record_min_fraction), "alpha": alpha, "n_seeds_min": int(n_seeds_min),
            "n_resamples": n_resamples,
            "primary": ["a: AUC(C0) - AUC(C5) > delta_auc and AUC(C0) - AUC(marks off) > delta_auc (Holm)",
                        "b: a mid-training channel ablation reduces later Y (CI lower bound > delta_ablation)",
                        "c: removal of agent-written marks reduces other agents' Y beyond the placebo distribution "
                        "in >= record_min_fraction of probes"]}


def evaluate_l8(rule: dict, auc: dict, later_Y_intact, later_Y_ablated, record_probes, population: dict,
                seed: int = 0) -> dict:
    """auc: {"C0": [S, W], "C5": [S, W], "marks_off": [S, W]} normalised AUC per seed x world (transmission.curve_auc);
    later_Y_*: [S, W] outcome after the mid-training point with / without the channel ablated from then on;
    record_probes: list of booleans (removal effect beyond the placebo distribution, per probe)."""
    R = rule["n_resamples"]
    A0 = np.asarray(auc["C0"], np.float64)
    a = _tests_vs_delta({"C0_vs_C5": A0 - np.asarray(auc["C5"], np.float64),
                         "C0_vs_marks_off": A0 - np.asarray(auc["marks_off"], np.float64)}, rule["delta_auc"],
                        rule["alpha"], R, seed)
    b = stats.hierarchical_bootstrap(np.asarray(later_Y_intact, np.float64) - np.asarray(later_Y_ablated, np.float64),
                                     R, seed + 10, delta=rule["delta_ablation"])
    b["pass"] = bool(b["ci"][0] > rule["delta_ablation"])
    probes = [bool(x) for x in record_probes]
    frac = float(np.mean(probes)) if probes else 0.0
    c = {"probes": len(probes), "fraction_beyond_placebo": frac, "wilson": stats.proportion_ci(sum(probes), len(probes)),
         "pass": bool(probes) and frac >= rule["record_min_fraction"]}
    mode = population.get("mode")
    independent = mode in INDEPENDENT_MODES and int(population.get("n_learners", 0)) >= 2
    seeds_ok = A0.shape[0] >= rule["n_seeds_min"]
    primary = all(r["pass"] for r in a.values()) and b["pass"] and c["pass"]
    out = {"rule": rule["rule"], "experiment_id": rule["experiment_id"], "a_auc": a, "b_mid_training_ablation": b,
           "c_records": c, "population": {"mode": mode, "independent": independent, "seeds_ok": seeds_ok},
           "primary_pass": bool(primary)}
    if mode == "shared":
        out["report_only"] = "shared-policy population (ruling M10)"
    out["pass"] = bool(primary and independent and seeds_ok and mode != "shared")
    return out


__all__ = ["l3_template", "evaluate_l3", "l8_template", "evaluate_l8", "INDEPENDENT_MODES"]
