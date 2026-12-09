"""REHAB-VERIFY independent re-analysis of CAM-REHAB-A1 (own code; never imports cam_rehab/A/scripts analysis code).

For each A1 cell (builder seeds in results/cam_rehab/A, fresh seeds in reviews/repro/code/REHAB-VERIFY/out/A):
  1. LCL share of summed experiential step length (raw updates.jsonl, own parse) and of core step length.
  2. Fraction of LEARNING decisions with authority alpha == 0 (raw decisions.jsonl).
  3. Core-block stable rank end / start, recomputed from the saved final weights (agent_final.pt) and from the
     initial weights re-instantiated from the seed, with own SVD (stable rank = ||W||_F^2 / sigma_max^2, every 2-D
     core_blocks weight with min dim >= 4; ratio of means as the builder AND median per-matrix ratio).
  4. Counterfactual promotion gate: for each warm-started run's FIRST promotion attempt, would CAM's gate
     (credit/checkpoint.py:919-999@c8db8c48a: baseline = last granted promotion, max_retention_drop 0.1,
     max_validation_drop 0.5, every baseline metric must be measured) have refused it with the previous run's
     baseline? Two variants: (a) builder's rule (only metrics present in both rows), (b) CAM's literal rule (a baseline
     metric that is not measured is itself a refusal). Each refusal is attributed to metric types.
usage: python indep_a1.py <out.json>
"""
from __future__ import annotations

import glob
import gzip
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
ROOTS = {"builder": os.path.join(ROOT, "results/cam_rehab/A/CAM-REHAB-A1"),
         "fresh": os.path.join(HERE, "out/A/CAM-REHAB-A1")}


def jl(p):
    if os.path.exists(p):
        return [json.loads(x) for x in open(p) if x.strip()]
    return [json.loads(x) for x in gzip.open(p + ".gz", "rt") if x.strip()]


def stable_rank(W):
    """||W||_F^2 / sigma_max^2; None for an all-zero matrix (zero-initialised projections)."""
    s = np.linalg.svd(W.astype(np.float64), compute_uv=False)
    return None if s[0] == 0 else float((s ** 2).sum() / s[0] ** 2)


def core_matrices(state, group_of):
    out = {}
    for n, t in state.items():
        if group_of(n) == "core_blocks" and t.dim() == 2 and min(t.shape) >= 4:
            out[n] = t.detach().double().numpy()
    return out


def initial_state(seed, cfg):
    """Re-instantiate the research model exactly as CamAgent does (torch.manual_seed(seed); ModelConfig(seed))."""
    sys.path[:0] = [os.path.join(ROOT, "cam_rehab", "common"), os.path.join(ROOT, "src")]
    import torch
    from camrehab.envs import RAW_DIMS
    from camrehab.model import CamResearchModel, ModelConfig
    torch.manual_seed(seed)
    m = CamResearchModel(ModelConfig(**{**cfg, "seed": seed}), RAW_DIMS)
    return {n: p.detach().clone() for n, p in m.named_parameters()}, CamResearchModel.module_group_of


def gate(first, base, literal):
    reasons = []
    for kind, maxdrop in (("retention", 0.1), ("validation", 0.5)):
        for k, old in base[kind].items():
            if k not in first[kind]:
                if literal:
                    reasons.append(("not_measured", kind, k))
                continue
            if first[kind][k] < old - maxdrop:
                typ = "agreement" if "agreement" in k else ("world_loss" if "world" in k else k)
                reasons.append(("drop", kind, typ, round(old - first[kind][k], 4)))
    return reasons


def analyse(cell):
    import torch
    res = json.load(open(os.path.join(cell, "result.json")))
    ups = jl(os.path.join(cell, "logs", "updates.jsonl"))
    decs = jl(os.path.join(cell, "logs", "decisions.jsonl"))
    proms = jl(os.path.join(cell, "logs", "promotions.jsonl"))
    app = [u for u in ups if u.get("applied")]
    is_lcl = lambda u: u["trigger"].startswith("lcl")
    is_mat = lambda u: u["trigger"].startswith("matured")
    exp = {"lcl": sum(u["weight_delta"]["experiential"] for u in app if is_lcl(u)),
           "mat": sum(u["weight_delta"]["experiential"] for u in app if is_mat(u))}
    core = {k: sum(u["module_delta"].get("core_blocks", 0) + u["module_delta"].get("core_state", 0)
                   for u in app if f(u)) for k, f in (("lcl", is_lcl), ("mat", is_mat))}
    other = [u["trigger"] for u in app if not is_lcl(u) and not is_mat(u)]
    learn_decs = [d for d in decs if d.get("learning")]
    out = {"seed": res["seed"], "n_updates_applied": len(app), "n_lcl": sum(map(is_lcl, app)),
           "n_matured": sum(map(is_mat, app)), "other_applied_triggers": sorted(set(other)),
           "lcl_share_exp": exp["lcl"] / (exp["lcl"] + exp["mat"]),
           "lcl_share_core": core["lcl"] / (core["lcl"] + core["mat"]),
           "n_learning_decisions": len(learn_decs),
           "alpha_zero_frac": float(np.mean([d["alpha"] == 0.0 for d in learn_decs])),
           "alpha_max": float(max(d["alpha"] for d in learn_decs)),
           "n_eval_decisions": len(decs) - len(learn_decs)}
    # LCL target information
    ym = [u["metrics"]["lcl"]["y_mean"] for u in app if is_lcl(u) and "lcl" in u.get("metrics", {})]
    vp = [u["metrics"]["lcl"].get("verified_pos", 0.0) for u in app if is_lcl(u) and "lcl" in u.get("metrics", {})]
    out["lcl_target_mean"] = float(np.mean(ym)) if ym else None
    out["lcl_batches_with_verified_pos"] = float(np.mean([v > 0 for v in vp])) if vp else None
    # stable rank from weights
    sd = torch.load(os.path.join(cell, "agent_final.pt"), weights_only=False)
    final = sd["learner"]["model"]
    init, group_of = initial_state(res["seed"], sd["model_cfg"])
    Mi, Mf = core_matrices(init, group_of), core_matrices(final, group_of)
    assert set(Mi) == set(Mf) and Mi, "core matrices mismatch"
    sri = {n: stable_rank(W) for n, W in Mi.items()}
    srf = {n: stable_rank(W) for n, W in Mf.items()}
    nz = [n for n in sri if sri[n] is not None]
    z = sorted(n for n in sri if sri[n] is None)
    # (i) builder convention: a zero matrix counts as stable rank 0 in the mean
    out["stable_rank_init_mean_zero_as_0"] = float(np.mean([sri[n] or 0.0 for n in sri]))
    out["stable_rank_final_mean"] = float(np.mean([srf[n] or 0.0 for n in srf]))
    out["stable_rank_ratio_of_means"] = out["stable_rank_final_mean"] / out["stable_rank_init_mean_zero_as_0"]
    # (ii) only matrices that are non-zero at initialisation
    out["stable_rank_ratio_of_means_nonzero_init"] = float(np.mean([srf[n] for n in nz]) / np.mean([sri[n] for n in nz]))
    out["stable_rank_median_per_matrix_ratio"] = float(np.median([srf[n] / sri[n] for n in nz]))
    out["n_core_matrices"] = len(sri)
    out["zero_init_matrices"] = z
    out["final_stable_rank_of_zero_init_matrices"] = [round(srf[n], 3) for n in z]
    out["builder_logged_init_stable_rank"] = res["checkpoints"][0]["weights"]["core_blocks"]["stable_rank_mean"]
    out["builder_logged_final_stable_rank"] = res["checkpoints"][-1]["weights"]["core_blocks"]["stable_rank_mean"]
    # optimizer moments in the saved final state (FAITHFULNESS §3 says empty after a refused run-end promotion)
    opt = sd["learner"].get("optimizers", {})
    out["final_optimizer_state_entries"] = {k: len(v.get("state", {})) for k, v in opt.items()}
    # promotion counterfactual
    by_run = {}
    for p in proms:
        by_run.setdefault(p["run"], []).append(p)
    last_granted, cf = None, []
    for run in sorted(by_run, key=lambda r: int(r[3:])):
        rows = by_run[run]
        first = rows[0]
        if last_granted is not None:
            a = gate(first, last_granted, literal=False)
            b = gate(first, last_granted, literal=True)
            cf.append({"run": run, "granted": bool(first["promoted"]), "had_baseline": bool(first["had_baseline"]),
                       "refuse_builder_rule": bool(a), "refuse_cam_literal": bool(b),
                       "refuse_drop_types": sorted({r[2] for r in a if r[0] == "drop"}),
                       "refuse_only_on_agreement": bool(a) and all(r[0] == "drop" and r[2] == "agreement" for r in a)})
        for p in rows:
            if p["promoted"]:
                last_granted = p
    g = [c for c in cf if c["granted"]]
    out["warm_start_first_attempts"] = len(cf)
    out["warm_start_first_granted"] = len(g)
    out["granted_with_no_baseline"] = sum(not c["had_baseline"] for c in g)
    out["granted_refused_builder_rule"] = sum(c["refuse_builder_rule"] for c in g)
    out["granted_refused_cam_literal"] = sum(c["refuse_cam_literal"] for c in g)
    out["granted_refused_only_on_agreement"] = sum(c["refuse_only_on_agreement"] for c in g)
    out["granted_refused_world_loss"] = sum("world_loss" in c["refuse_drop_types"] for c in g)
    out["counterfactual"] = cf
    return out


def t_ci(x):
    from scipy import stats
    a = np.asarray(x, float)
    n = len(a)
    if n < 2:
        return {"n": n, "mean": float(a.mean()) if n else None, "values": a.tolist()}
    h = stats.t.ppf(0.975, n - 1) * a.std(ddof=1) / math.sqrt(n)
    return {"n": n, "mean": float(a.mean()), "lo": float(a.mean() - h), "hi": float(a.mean() + h), "values": a.tolist()}


def main():
    out = {"cells": {}, "aggregate": {}}
    for src, root in ROOTS.items():
        for arm in ("sparse", "informative"):
            for cell in sorted(glob.glob(os.path.join(root, arm, "seed*"))):
                if not os.path.exists(os.path.join(cell, "DONE.json")):
                    continue
                key = f"{src}/{arm}/{os.path.basename(cell)}"
                out["cells"][key] = analyse(cell)
                print(key, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out["cells"][key].items()
                            if k not in ("counterfactual",)}, flush=True)
    for src in ROOTS:
        for arm in ("sparse", "informative"):
            rows = [v for k, v in out["cells"].items() if k.startswith(f"{src}/{arm}/")]
            if not rows:
                continue
            out["aggregate"][f"{src}/{arm}"] = {k: t_ci([r[k] for r in rows]) for k in (
                "lcl_share_exp", "lcl_share_core", "alpha_zero_frac", "stable_rank_ratio_of_means",
                "stable_rank_ratio_of_means_nonzero_init", "stable_rank_median_per_matrix_ratio", "lcl_target_mean", "lcl_batches_with_verified_pos")}
            out["aggregate"][f"{src}/{arm}"]["promotion_counts"] = {
                k: [r[k] for r in rows] for k in ("warm_start_first_attempts", "warm_start_first_granted",
                                                   "granted_with_no_baseline", "granted_refused_builder_rule",
                                                   "granted_refused_cam_literal", "granted_refused_only_on_agreement",
                                                   "granted_refused_world_loss")}
    with open(sys.argv[1] + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(sys.argv[1] + ".tmp", sys.argv[1])


if __name__ == "__main__":
    main()
