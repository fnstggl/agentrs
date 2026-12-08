"""Analysis of CAM-REHAB-A3 (functional plasticity): aged vs fresh, paired by seed."""
from __future__ import annotations

import glob
import json
import os

import numpy as np

import expkit  # noqa: F401
from expkit import RESULTS, atomic_json

from camrehab.metrics import mean_ci

EXP = "CAM-REHAB-A3"
D = os.path.join(RESULTS, EXP)
LEARNERS = ["aged_sparse", "aged_informative", "fresh"]
METRICS = {"norm_return": lambda ck: ck["heldout"]["norm_return"],
           "ver_auroc": lambda ck: ck["pred"].get("ver_auroc"),
           "within_spearman": lambda ck: ck["pred"].get("within_spearman"),
           "neg_world_mse": lambda ck: -ck["pred"]["world_mse"] if ck["pred"].get("world_mse") is not None else None,
           "neg_ver_brier": lambda ck: -ck["pred"]["ver_brier"] if ck["pred"].get("ver_brier") is not None else None}


def main():
    R = {}
    for L in LEARNERS:
        for sd in sorted(glob.glob(os.path.join(D, L, "seed*"))):
            if os.path.exists(os.path.join(sd, "DONE.json")):
                r = json.load(open(os.path.join(sd, "result.json")))
                R[(L, r["seed"])] = r
    seeds = sorted({s for _, s in R})
    summ = {"exp": EXP, "seeds": seeds, "learners": {}, "paired_vs_fresh": {}}
    for L in LEARNERS:
        rs = [R[(L, s)] for s in seeds if (L, s) in R]
        if not rs:
            continue
        e = {}
        for m, get in METRICS.items():
            vals = [[get(ck) for ck in r["checkpoints"]] for r in rs]
            e[m] = {"auc": mean_ci([np.nanmean([v for v in vs if v is not None]) for vs in vals]),
                    "final": mean_ci([vs[-1] for vs in vals]),
                    "gain": mean_ci([(vs[-1] - vs[0]) if vs[-1] is not None and vs[0] is not None else None
                                     for vs in vals]),
                    "curve_mean": [float(np.nanmean([vs[i] if vs[i] is not None else np.nan for vs in vals]))
                                   for i in range(len(vals[0]))]}
        e["probe_auc"] = mean_ci([r["probe"]["auc"] for r in rs])
        e["probe_final"] = mean_ci([r["probe"]["final"] for r in rs])
        e["probe_reset_moments_auc"] = mean_ci([r["probe_reset_moments"]["auc"] for r in rs])
        e["probe_curve_mean"] = np.mean([[c for _, c in r["probe"]["curve"]] for r in rs], 0).tolist()
        e["dormant_start"] = mean_ci([r["activations_start"]["dormant_mean"] for r in rs])
        e["erank_b_start"] = mean_ci([r["activations_start"]["erank_b"] for r in rs])
        e["erank_z_start"] = mean_ci([r["activations_start"]["erank_z"] for r in rs])
        e["stable_rank_core_start"] = mean_ci([r["weights_start"]["core_blocks"]["stable_rank_mean"] for r in rs])
        e["train_success"] = mean_ci([float(np.mean([t["success"] for t in r["train"]])) for r in rs])
        summ["learners"][L] = e
    for L in ("aged_sparse", "aged_informative"):
        pairs = [(R[(L, s)], R[("fresh", s)]) for s in seeds if (L, s) in R and ("fresh", s) in R]
        if not pairs:
            continue
        p = {}
        for m, get in METRICS.items():
            p[m + "_auc_diff"] = mean_ci([np.nanmean([get(ck) for ck in a["checkpoints"] if get(ck) is not None])
                                         - np.nanmean([get(ck) for ck in b["checkpoints"] if get(ck) is not None])
                                         for a, b in pairs])
        p["probe_auc_diff (lower loss = more plastic)"] = mean_ci([a["probe"]["auc"] - b["probe"]["auc"] for a, b in pairs])
        p["probe_auc_ratio"] = mean_ci([a["probe"]["auc"] / b["probe"]["auc"] for a, b in pairs])
        p["probe_reset_moments_auc_diff"] = mean_ci([a["probe_reset_moments"]["auc"] - b["probe_reset_moments"]["auc"]
                                                     for a, b in pairs])
        summ["paired_vs_fresh"][L] = p
    # probe v2 (registered deviation): supersedes the v1 probe fields above
    P = {}
    for L in LEARNERS:
        for sd in sorted(glob.glob(os.path.join(D, "probe_v2", L, "seed*"))):
            if os.path.exists(os.path.join(sd, "DONE.json")):
                r = json.load(open(os.path.join(sd, "result.json")))
                P[(L, r["seed"])] = r["probe"]
    if P:
        pv = {"note": "v2 supersedes v1 (v1 clamped probabilities, freezing saturated heads)", "learners": {}, "paired": {}}
        for L in LEARNERS:
            ps = [P[(L, s)] for s in seeds if (L, s) in P]
            if ps:
                pv["learners"][L] = {"floor": float(np.mean([p["target_entropy_floor"] for p in ps])),
                                     "excess_curve_mean": np.mean([p["excess_curve"] for p in ps], 0).tolist(),
                                     "excess_auc": mean_ci([p["excess_auc"] for p in ps])}
        for L in ("aged_sparse", "aged_informative"):
            pr = [(P[(L, s)], P[("fresh", s)]) for s in seeds if (L, s) in P and ("fresh", s) in P]
            if pr:
                pv["paired"][L] = {"excess_step0_diff": mean_ci([a["excess_curve"][0] - b["excess_curve"][0] for a, b in pr]),
                                   "excess_after_50_diff": mean_ci([a["excess_after_50"] - b["excess_after_50"] for a, b in pr]),
                                   "excess_after_300_diff": mean_ci([a["excess_curve"][-1] - b["excess_curve"][-1] for a, b in pr]),
                                   "excess_auc_ratio": mean_ci([a["excess_auc"] / b["excess_auc"] for a, b in pr])}
        summ["probe_v2"] = pv
    atomic_json(os.path.join(D, "summary.json"), summ)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
        for i, (L, e) in enumerate(summ["learners"].items()):
            ax[0].plot(e["norm_return"]["curve_mean"], marker="o", label=L, color=f"C{i}")
            ax[1].plot(e["ver_auroc"]["curve_mean"], marker="o", label=L, color=f"C{i}")
            pv2 = summ.get("probe_v2", {}).get("learners", {}).get(L)
            if pv2:
                ax[2].semilogy([max(x, 1e-4) for x in pv2["excess_curve_mean"]], marker=".", label=L, color=f"C{i}")
        ax[0].set_title("held-out normalised return (fresh task)")
        ax[1].set_title("verified-outcome AUROC (fresh task)")
        ax[2].set_title("supervised probe v2: excess BCE over target entropy")
        ax[0].set_xlabel("checkpoint (x20 episodes)")
        ax[1].set_xlabel("checkpoint (x20 episodes)")
        ax[2].set_xlabel("probe step / 25")
        for a in ax:
            a.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(D, "fig_plasticity.png"), dpi=120)
    except Exception:  # noqa: BLE001
        pass
    print(json.dumps(summ["paired_vs_fresh"], indent=1, default=str))
    for L, e in summ["learners"].items():
        print(L, {k: round(v["auc"]["mean"], 3) for k, v in e.items() if isinstance(v, dict) and "auc" in v},
              "probe", round(e["probe_auc"]["mean"], 4), "dormant", e["dormant_start"]["mean"],
              "srank", e["stable_rank_core_start"]["mean"])


if __name__ == "__main__":
    main()
