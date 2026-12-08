"""Part 6 item 7: relationship between prediction accuracy, learned value calibration and behavioural improvement.

Data: every evaluated (experiment, condition/cell, seed, checkpoint) of a learned CAM model in CAM-REHAB-A2 (parametric,
combined, cam_live with its learned policy) and CAM-REHAB-A4 (all cells, init and trained). Behaviour = held-out
normalised return of the policy that acts on the learned values (0 = uniform random, 1 = true-model planner), on sealed
episodes with common random numbers. Cluster bootstrap over seeds for every correlation.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

import expkit  # noqa: F401
from expkit import RESULTS, atomic_json

from camrehab.metrics import spearman

PRED = ["ver_auroc", "ver_brier", "ver_bce", "ver_ece", "q_ece_vs_oracle", "q_brier_oracle", "world_mse", "fast_mse",
        "within_spearman", "within_ver_auroc", "within_top1", "within_regret"]


def rows():
    out = []
    for sd in sorted(glob.glob(os.path.join(RESULTS, "CAM-REHAB-A2", "*", "seed*"))):
        if not os.path.exists(os.path.join(sd, "DONE.json")):
            continue
        r = json.load(open(os.path.join(sd, "result.json")))
        if r["cond"] not in ("parametric", "combined", "cam_live"):
            continue
        for ck in r["checkpoints"]:
            beh = ck["heldout_learned"] if r["cond"] == "cam_live" else ck["heldout"]
            out.append({"exp": "A2", "cell": r["cond"], "seed": r["seed"], "episodes": ck["episodes"],
                        "behaviour": beh["norm_return"], **{k: ck["pred"].get(k) for k in PRED}})
    for sd in sorted(glob.glob(os.path.join(RESULTS, "CAM-REHAB-A1", "informative", "seed*"))):
        if not os.path.exists(os.path.join(sd, "DONE.json")):
            continue
        r = json.load(open(os.path.join(sd, "result.json")))
        for i, ck in enumerate(r["checkpoints"]):
            for fe in ck["families"]:
                out.append({"exp": "A1", "cell": fe["family"], "seed": r["seed"], "episodes": i,
                            "behaviour": fe["heldout_learned"]["norm_return"], **{k: fe["pred"].get(k) for k in PRED}})
    for sd in sorted(glob.glob(os.path.join(RESULTS, "CAM-REHAB-A4", "*", "seed*"))):
        if not os.path.exists(os.path.join(sd, "DONE.json")):
            continue
        r = json.load(open(os.path.join(sd, "result.json")))
        for tag in ("init", "trained"):
            e = r[tag]
            out.append({"exp": "A4", "cell": r["cell"], "seed": r["seed"], "episodes": 0 if tag == "init" else 80,
                        "behaviour": e["heldout"]["norm_return"], **{k: e["pred"].get(k) for k in PRED}})
        for g, e in r.get("reset", {}).items():
            out.append({"exp": "A4", "cell": f"reset:{g}", "seed": r["seed"], "episodes": 80,
                        "behaviour": e["heldout"]["norm_return"], **{k: e["pred"].get(k) for k in PRED}})
    return out


def boot_corr(R, a, b, n_boot=2000, seed=0):
    pts = [(r["seed"], r["exp"], r[a], r[b]) for r in R if r.get(a) is not None and r.get(b) is not None]
    if len(pts) < 5:
        return {"rho": None, "n": len(pts)}
    rho = spearman([p[2] for p in pts], [p[3] for p in pts])
    clusters = sorted({(p[0], p[1]) for p in pts})
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        pick = [clusters[i] for i in rng.integers(len(clusters), size=len(clusters))]
        sample = [p for c in pick for p in pts if (p[0], p[1]) == c]
        v = spearman([p[2] for p in sample], [p[3] for p in sample])
        if v is not None:
            bs.append(v)
    return {"rho": rho, "lo": float(np.percentile(bs, 2.5)) if bs else None,
            "hi": float(np.percentile(bs, 97.5)) if bs else None, "n": len(pts), "clusters": len(clusters)}


def main():
    R = rows()
    out = {"n_points": len(R), "correlations_with_behaviour": {}, "pred_vs_pred": {}, "dissociations": {}}
    for k in PRED:
        out["correlations_with_behaviour"][k] = boot_corr(R, k, "behaviour")
    for a, b in (("ver_auroc", "within_ver_auroc"), ("ver_auroc", "within_spearman"), ("q_ece_vs_oracle", "within_spearman"),
                 ("world_mse", "within_spearman"), ("ver_brier", "q_ece_vs_oracle")):
        out["pred_vs_pred"][f"{a}~{b}"] = boot_corr(R, a, b)
    # dissociation counts: good pooled prediction but no within-decision discrimination / no behaviour
    ok = [r for r in R if r.get("ver_auroc") is not None and r.get("within_ver_auroc") is not None]
    out["dissociations"] = {
        "n": len(ok),
        "pooled_auroc_ge_0.65_and_within_auroc_le_0.55": int(sum(r["ver_auroc"] >= 0.65 and r["within_ver_auroc"] <= 0.55 for r in ok)),
        "pooled_auroc_ge_0.65_and_behaviour_le_0.1": int(sum(r["ver_auroc"] >= 0.65 and r["behaviour"] <= 0.1 for r in ok)),
        "within_spearman_ge_0.3_and_behaviour_le_0.1": int(sum((r.get("within_spearman") or 0) >= 0.3 and r["behaviour"] <= 0.1 for r in ok)),
        "mean_pooled_minus_within_auroc": float(np.mean([r["ver_auroc"] - r["within_ver_auroc"] for r in ok])) if ok else None}
    atomic_json(os.path.join(RESULTS, "item7_audit.json"), {"summary": out, "points": R})
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        keys = ["ver_auroc", "within_ver_auroc", "within_spearman", "q_ece_vs_oracle", "world_mse", "ver_brier"]
        fig, ax = plt.subplots(2, 3, figsize=(12, 7))
        for a, k in zip(ax.ravel(), keys):
            for i, ex in enumerate(("A1", "A2", "A4")):
                pts = [(r[k], r["behaviour"]) for r in R if r["exp"] == ex and r.get(k) is not None]
                if pts:
                    a.scatter(*zip(*pts), s=10, alpha=0.6, color=f"C{i}", label=ex)
            c = out["correlations_with_behaviour"][k]
            a.set_title(f"{k}: rho {c['rho'] if c['rho'] is None else round(c['rho'], 2)}")
            a.set_ylabel("held-out normalised return")
            a.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS, "fig_item7.png"), dpi=120)
    except Exception:  # noqa: BLE001
        pass
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
