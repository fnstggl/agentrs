"""Analysis of CAM-REHAB-A2 (decision usefulness, matched budgets). Raw artifacts -> summary.json + figure."""
from __future__ import annotations

import glob
import json
import os

import numpy as np

import expkit  # noqa: F401
from expkit import RESULTS, atomic_json

from camrehab.metrics import mean_ci

EXP = "CAM-REHAB-A2"
D = os.path.join(RESULTS, EXP)
CONDS = ["frozen", "context", "retrieval", "parametric", "combined", "cam_live", "param_init"]


def load():
    out = {}
    for c in CONDS:
        for sd in sorted(glob.glob(os.path.join(D, c, "seed*"))):
            if os.path.exists(os.path.join(sd, "DONE.json")):
                r = json.load(open(os.path.join(sd, "result.json")))
                out[(c, r["seed"])] = r
    return out


def curve(r, key="heldout", field="norm_return"):
    return [ck[key][field] for ck in r["checkpoints"] if key in ck]


def main():
    R = load()
    seeds = sorted({s for _, s in R})
    summ = {"exp": EXP, "seeds": seeds, "conditions": {}, "paired": {}, "cam_live": {}}
    for c in CONDS:
        rs = [R[(c, s)] for s in seeds if (c, s) in R]
        if not rs:
            continue
        eps = [ck["episodes"] for ck in rs[0]["checkpoints"]]
        summ["conditions"][c] = {
            "episodes": eps,
            "final_norm_return": mean_ci([curve(r)[-1] for r in rs]),
            "final_success": mean_ci([curve(r, field="success")[-1] for r in rs]),
            "final_return": mean_ci([curve(r, field="return")[-1] for r in rs]),
            "n_train_decisions": mean_ci([float(sum(e["steps"] for e in r["train"])) for r in rs]),
            "auc_norm_return": mean_ci([float(np.mean(curve(r))) for r in rs]),
            "gain_norm_return": mean_ci([curve(r)[-1] - curve(r)[0] for r in rs]),
            "train_success": mean_ci([float(np.mean([e["success"] for e in r["train"]])) for r in rs]),
            "curve_mean": [float(np.mean([curve(r)[i] for r in rs])) for i in range(len(eps))],
            "ref_oracle_success": float(np.mean([r["checkpoints"][0]["heldout"]["ref_oracle_success"] for r in rs])),
            "ref_random_success": float(np.mean([r["checkpoints"][0]["heldout"]["ref_random_success"] for r in rs])),
            "pred_final": {k: mean_ci([r["checkpoints"][-1]["pred"].get(k) for r in rs])
                           for k in ("ver_auroc", "ver_brier", "q_ece_vs_oracle", "within_spearman", "within_top1",
                                     "world_mse", "fast_mse")},
        }
    for a, b in (("parametric", "frozen"), ("parametric", "context"), ("retrieval", "frozen"), ("context", "frozen"),
                 ("combined", "parametric"), ("combined", "context"), ("cam_live", "context"), ("cam_live", "frozen"),
                 ("param_init", "frozen"), ("parametric", "retrieval"), ("parametric", "param_init")):
        pairs = [(R[(a, s)], R[(b, s)]) for s in seeds if (a, s) in R and (b, s) in R]
        if pairs:
            summ["paired"][f"{a}-{b}"] = {"final_norm_return": mean_ci([curve(x)[-1] - curve(y)[-1] for x, y in pairs]),
                                          "auc_norm_return": mean_ci([np.mean(curve(x)) - np.mean(curve(y)) for x, y in pairs]),
                                          "final_return": mean_ci([curve(x, field="return")[-1] - curve(y, field="return")[-1]
                                                                   for x, y in pairs]),
                                          "final_success": mean_ci([curve(x, field="success")[-1] - curve(y, field="success")[-1]
                                                                    for x, y in pairs])}
    rs = [R[("cam_live", s)] for s in seeds if ("cam_live", s) in R]
    if rs:
        al = []
        import gzip
        for sd in sorted(glob.glob(os.path.join(D, "cam_live", "seed*", "logs", "decisions.jsonl*"))):
            fh = gzip.open(sd, "rt") if sd.endswith(".gz") else open(sd)
            decs = [json.loads(x) for x in fh if x.strip()]
            decs = [d for d in decs if d.get("learning")]
            al.append((float(np.mean([d["alpha"] == 0 for d in decs])), float(np.mean([d["alpha"] for d in decs])),
                       float(np.mean([d["tv_ord_base"] for d in decs]))))
        summ["cam_live"] = {"alpha_zero_frac": mean_ci([a for a, _, _ in al]), "alpha_mean": mean_ci([b for _, b, _ in al]),
                            "tv_ordinary_vs_base": mean_ci([c for _, _, c in al]),
                            "final_alpha": mean_ci([r["checkpoints"][-1]["diag"]["lcl"]["alpha"] for r in rs]),
                            "learned_policy_final_norm_return": mean_ci([curve(r, "heldout_learned")[-1] for r in rs]),
                            "learned_minus_ordinary_final": mean_ci([curve(r, "heldout_learned")[-1] - curve(r)[-1] for r in rs])}
    atomic_json(os.path.join(D, "summary.json"), summ)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for i, (c, s) in enumerate(summ["conditions"].items()):
            ax.plot(s["episodes"], s["curve_mean"], marker="o", label=c, color=f"C{i}")
        ax.set_xlabel("learning episodes (matched decision budget)")
        ax.set_ylabel("held-out normalised return\n(0 = random, 1 = planner)")
        ax.set_title(f"CAM-REHAB-A2, mean over {len(seeds)} seeds")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(D, "fig_usefulness.png"), dpi=120)
    except Exception:  # noqa: BLE001
        pass
    for c, s in summ["conditions"].items():
        f = s["final_norm_return"]
        print(f"{c:11s} final nret {f['mean']:.3f} [{f['lo'] if f['lo'] is None else round(f['lo'], 3)}, "
              f"{f['hi'] if f['hi'] is None else round(f['hi'], 3)}] auc {s['auc_norm_return']['mean']:.3f}")
    for k, v in summ["paired"].items():
        f = v["final_norm_return"]
        print(f"  {k:24s} {f['mean']:+.3f} [{f['lo']}, {f['hi']}]")
    print(json.dumps(summ.get("cam_live"), indent=1, default=str)[:1500])


if __name__ == "__main__":
    main()
