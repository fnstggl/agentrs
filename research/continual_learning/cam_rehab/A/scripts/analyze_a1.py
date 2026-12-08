"""Analysis of CAM-REHAB-A1 (failure-mode reproduction). Reads only raw artifacts; writes summary.json + figures."""
from __future__ import annotations

import glob
import json
import os

import numpy as np

import expkit  # noqa: F401
from expkit import RESULTS, atomic_json

from camrehab.metrics import mean_ci

EXP = "CAM-REHAB-A1"
D = os.path.join(RESULTS, EXP)


def jl(path):
    """JSON lines; reads the gzip-compressed copy (path + ".gz") when the plain file is absent."""
    import gzip
    if not os.path.exists(path) and os.path.exists(path + ".gz"):
        with gzip.open(path + ".gz", "rt") as f:
            return [json.loads(x) for x in f if x.strip()]
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


def update_stats(rows):
    app = [r for r in rows if r.get("applied")]
    lcl = [r for r in app if r["trigger"].startswith("lcl per-decision")]
    mat = [r for r in app if r["trigger"].startswith("matured")]

    def tot(rs, key):
        return float(sum(r["weight_delta"]["experiential"] for r in rs)) if key == "exp" else \
            float(sum(r["module_delta"].get("core_blocks", 0) + r["module_delta"].get("core_state", 0) for r in rs))

    def probe(rs):
        return float(sum(r.get("probe_db", 0.0) for r in rs))

    def ratio(rs):
        v = [r["weight_delta"]["experiential"] / max(r["grad_norm_preclip"]["experiential"], 1e-12) for r in rs
             if r["grad_norm_preclip"]["experiential"] > 0]
        return float(np.median(v)) if v else None

    exp_l, exp_m = tot(lcl, "exp"), tot(mat, "exp")
    core_l, core_m = tot(lcl, "core"), tot(mat, "core")
    pl, pm = probe(lcl), probe(mat)
    ym = [r["metrics"]["lcl"]["y_mean"] for r in app if "lcl" in r.get("metrics", {}) and "y_mean" in r["metrics"]["lcl"]]
    vp = [r["metrics"]["lcl"].get("verified_pos", 0.0) for r in app if "lcl" in r.get("metrics", {}) and "y_mean" in r["metrics"]["lcl"]]
    return {"n_lcl": len(lcl), "n_matured": len(mat),
            "lcl_share_exp_step_length": exp_l / max(exp_l + exp_m, 1e-12),
            "lcl_share_core_step_length": core_l / max(core_l + core_m, 1e-12),
            "lcl_share_probe_drift": pl / max(pl + pm, 1e-12),
            "median_delta_over_grad_lcl": ratio(lcl), "median_delta_over_grad_matured": ratio(mat),
            "median_grad_exp_lcl": float(np.median([r["grad_norm_preclip"]["experiential"] for r in lcl])) if lcl else None,
            "median_grad_exp_matured": float(np.median([r["grad_norm_preclip"]["experiential"] for r in mat])) if mat else None,
            "median_dexp_lcl": float(np.median([r["weight_delta"]["experiential"] for r in lcl])) if lcl else None,
            "median_dexp_matured": float(np.median([r["weight_delta"]["experiential"] for r in mat])) if mat else None,
            "lcl_y_mean_mean": float(np.mean(ym)) if ym else None, "lcl_y_mean_max": float(np.max(ym)) if ym else None,
            "lcl_batches_with_verified_pos": float(np.mean([v > 0 for v in vp])) if vp else None,
            "retention_in_share_of_updates": float(np.mean(["retention" in r["providers"] for r in app]))}


def gate_analysis(res, proms):
    """Join CAM's own promotion decisions with the independent evaluator's per-family measurements."""
    ck = res["checkpoints"]                       # ck[0] = init, ck[r+1] = after run r
    trained_at = {}
    for run in res["runs"]:
        trained_at.setdefault(run["family"], run["run"])
    keys = [("heldout_learned_norm", lambda fe: fe["heldout_learned"]["norm_return"]),
            ("ver_auroc", lambda fe: fe["pred"].get("ver_auroc")),
            ("within_spearman", lambda fe: fe["pred"].get("within_spearman")),
            ("world_mse", lambda fe: -fe["pred"].get("world_mse", np.nan))]
    # pre-registered thresholds (manifest refutation criterion); the other metrics are reported without a threshold
    thr = {"heldout_learned_norm": 0.1, "ver_auroc": 0.05, "within_spearman": 0.0, "world_mse": 0.0}
    out = []
    for r, run in enumerate(res["runs"]):
        row = {"run": r, "family": run["family"], "end_promotion": {k: run["end_promotion"].get(k) for k in
                                                                    ("promoted", "had_baseline", "reasons")},
               "promotions_in_run": [{k: p.get(k) for k in ("promoted", "had_baseline", "reason")}
                                     for p in proms if p.get("run") == f"run{r}"],
               "drops": {}}
        for fi, fe in enumerate(ck[r + 1]["families"]):
            fam = fe["family"]
            if fam not in trained_at or trained_at[fam] >= r or fam == run["family"]:
                continue
            first = trained_at[fam] + 1
            for name, get in keys:
                hist = [get(ck[t]["families"][fi]) for t in range(first, r + 1)]
                hist = [h for h in hist if h is not None and np.isfinite(h)]
                now = get(fe)
                if not hist or now is None or not np.isfinite(now):
                    continue
                best = max(hist)
                after = hist[0]                     # right after the family's own (first) training run
                row["drops"].setdefault(fam, {})[name] = {
                    "best": best, "after_training": after, "now": now, "drop": best - now, "drop_vs_after": after - now,
                    "exceeds": (best - now) > thr[name] if thr[name] > 0 else None,
                    "exceeds_vs_after": (after - now) > thr[name] if thr[name] > 0 else None}
        exceeded = any(v.get("exceeds") for d in row["drops"].values() for v in d.values())
        row["independent_degradation"] = exceeded
        row["independent_degradation_vs_after"] = any(v.get("exceeds_vs_after") for d in row["drops"].values()
                                                      for v in d.values())
        # the state evaluated after run r is a promoted state if the run-end promotion was granted, or if it was
        # refused and the learner was rolled back to the run's last promoted state
        ep = run["end_promotion"]
        row["promoted_state_at_run_end"] = bool(ep.get("promoted") or ep.get("rolled_back"))
        granted = [p for p in proms if p.get("run") == f"run{r}" and p.get("promoted")]
        row["evaluated_state_promoted_without_baseline"] = bool(granted) and not granted[-1].get("had_baseline")
        row["run_first_grant_without_baseline"] = bool(granted) and not granted[0].get("had_baseline")
        row["missed_by_gate"] = bool(exceeded and row["promoted_state_at_run_end"])
        row["first_promotion_without_baseline"] = bool(row["promotions_in_run"]) and \
            not row["promotions_in_run"][0].get("had_baseline")
        out.append(row)
    return out


def counterfactual_carried_baseline(proms, max_ret=0.1, max_val=0.5):
    """For the first promotion attempt of every warm-started run: would CAM's OWN gate have refused it if the baseline
    (last granted promotion of the previous runs) had been carried across the warm start? Uses only the metrics the
    gate logged (retention sets present in both rows; validation metrics)."""
    out = []
    last_granted = None
    by_run = {}
    for p in proms:
        by_run.setdefault(p["run"], []).append(p)
    for run in sorted(by_run, key=lambda r: int(r[3:])):
        rows = by_run[run]
        first = rows[0]
        if last_granted is not None:
            reasons = []
            for k, old in last_granted["retention"].items():
                if k in first["retention"] and first["retention"][k] < old - max_ret:
                    reasons.append(f"retention {k} dropped {old - first['retention'][k]:.3g}")
            for k, old in last_granted["validation"].items():
                if k in first["validation"] and first["validation"][k] < old - max_val:
                    reasons.append(f"validation {k} dropped {old - first['validation'][k]:.3g}")
            out.append({"run": run, "actual_promoted": first["promoted"], "actual_had_baseline": first["had_baseline"],
                        "would_refuse_with_carried_baseline": bool(reasons), "reasons": reasons[:6]})
        for p in rows:
            if p["promoted"]:
                last_granted = p
    return out


def main():
    summ = {"exp": EXP, "arms": {}}
    for arm in ("sparse", "informative"):
        per_seed = []
        for sd in sorted(glob.glob(os.path.join(D, arm, "seed*"))):
            if not os.path.exists(os.path.join(sd, "DONE.json")):
                continue
            res = json.load(open(os.path.join(sd, "result.json")))
            ups = jl(os.path.join(sd, "logs", "updates.jsonl"))
            proms = jl(os.path.join(sd, "logs", "promotions.jsonl"))
            decs = [d for d in jl(os.path.join(sd, "logs", "decisions.jsonl")) if d.get("learning")]
            st = update_stats(ups)
            st["alpha_zero_frac"] = float(np.mean([d["alpha"] == 0.0 for d in decs]))
            st["alpha_mean"] = float(np.mean([d["alpha"] for d in decs]))
            st["U_max_median"] = float(np.median([d["U_max"] for d in decs]))
            st["U_spread_median"] = float(np.median([d["U_spread"] for d in decs]))
            st["tv_ord_base_mean"] = float(np.mean([d["tv_ord_base"] for d in decs]))
            st["n_decisions"] = len(decs)
            st["promotions"] = {"attempts": len(proms), "granted": sum(p["promoted"] for p in proms),
                                "granted_without_baseline": sum(p["promoted"] and not p["had_baseline"] for p in proms),
                                "refused": sum(not p["promoted"] for p in proms),
                                "refused_for_forgetting": sum(any("forgetting" in x for x in p["reasons"]) for p in proms),
                                "refused_no_heldout": sum(any("held-out" in x for x in p["reasons"]) for p in proms),
                                "rollbacks": sum(bool(p.get("rolled_back")) for p in proms)}
            st["gate"] = gate_analysis(res, proms)
            cf = counterfactual_carried_baseline(proms)
            st["counterfactual_carried_baseline"] = cf
            st["warm_start_first_promotions_granted"] = sum(c["actual_promoted"] for c in cf)
            st["warm_start_first_promotions_missed"] = sum(c["actual_promoted"] and c["would_refuse_with_carried_baseline"]
                                                           for c in cf)
            st["n_warm_starts"] = len(cf)
            st["missed_by_gate_runs"] = sum(g["missed_by_gate"] for g in st["gate"])
            st["independent_degradation_runs"] = sum(g["independent_degradation"] for g in st["gate"])
            st["independent_degradation_vs_after_runs"] = sum(g["independent_degradation_vs_after"] for g in st["gate"])
            st["missed_by_gate_vs_after_runs"] = sum(g["independent_degradation_vs_after"] and g["promoted_state_at_run_end"]
                                                     for g in st["gate"])
            st["runs_with_first_grant_without_baseline"] = sum(g["run_first_grant_without_baseline"] for g in st["gate"])
            st["n_runs"] = len(st["gate"])
            st["gate_saw_forgetting_runs"] = sum(any("forgetting" in x for p in proms if p.get("run") == f"run{g['run']}"
                                                     for x in p["reasons"]) for g in st["gate"])
            ws = [c["weights"] for c in res["checkpoints"]]
            st["stable_rank_core_blocks"] = [w["core_blocks"]["stable_rank_mean"] for w in ws]
            st["stable_rank_trunk"] = [w["trunk"]["stable_rank_mean"] for w in ws]
            st["eff_rank_core_blocks"] = [w["core_blocks"]["eff_rank_frac_mean"] for w in ws]
            st["norm_core_blocks"] = [w["core_blocks"]["norm"] for w in ws]
            st["dormant_mean"] = [c["activations"]["dormant_mean"] for c in res["checkpoints"]]
            st["erank_b"] = [c["activations"]["erank_b"] for c in res["checkpoints"]]
            st["b_pairwise_rel_dist"] = [c["activations"]["b_pairwise_rel_dist"] for c in res["checkpoints"]]
            st["seed"] = res["seed"]
            per_seed.append(st)
        if not per_seed:
            continue
        agg = {}
        for k in ("lcl_share_exp_step_length", "lcl_share_core_step_length", "lcl_share_probe_drift",
                  "median_delta_over_grad_lcl", "median_delta_over_grad_matured", "median_grad_exp_lcl",
                  "median_grad_exp_matured", "median_dexp_lcl", "median_dexp_matured", "lcl_y_mean_mean",
                  "lcl_batches_with_verified_pos", "retention_in_share_of_updates", "alpha_zero_frac", "alpha_mean",
                  "U_max_median", "tv_ord_base_mean", "missed_by_gate_runs", "independent_degradation_runs",
                  "independent_degradation_vs_after_runs", "missed_by_gate_vs_after_runs", "gate_saw_forgetting_runs",
                  "runs_with_first_grant_without_baseline", "warm_start_first_promotions_granted",
                  "warm_start_first_promotions_missed", "n_warm_starts"):
            agg[k] = mean_ci([s[k] for s in per_seed])
        agg["stable_rank_core_blocks_first_last"] = mean_ci([s["stable_rank_core_blocks"][-1] / s["stable_rank_core_blocks"][0]
                                                             for s in per_seed])
        agg["dormant_first_last"] = [(s["dormant_mean"][0], s["dormant_mean"][-1]) for s in per_seed]
        summ["arms"][arm] = {"aggregate": agg, "per_seed": per_seed}
    atomic_json(os.path.join(D, "summary.json"), summ)
    figures(summ)
    print(json.dumps({a: {k: (v["mean"] if isinstance(v, dict) and "mean" in v else v)
                          for k, v in s["aggregate"].items()} for a, s in summ["arms"].items()}, indent=1))


def figures(summ):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # noqa: BLE001
        return
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for arm, s in summ["arms"].items():
        for st in s["per_seed"]:
            ax[0].plot(st["stable_rank_core_blocks"], color="C0" if arm == "sparse" else "C1", alpha=0.7,
                       label=arm if st["seed"] == 0 else None)
            ax[1].plot(st["dormant_mean"], color="C0" if arm == "sparse" else "C1", alpha=0.7,
                       label=arm if st["seed"] == 0 else None)
    ax[0].set_title("core blocks: mean stable rank")
    ax[1].set_title("dormant SwiGLU units (mean fraction)")
    for a in ax:
        a.set_xlabel("checkpoint (0 = init, k = after run k)")
        a.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(D, "fig_spectra.png"), dpi=120)


if __name__ == "__main__":
    main()
