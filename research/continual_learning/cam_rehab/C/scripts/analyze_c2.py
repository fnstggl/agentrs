"""Analysis of CAM-REHAB-C2 (cross-warm-start random-walk check) from the raw weight snapshots and result files.
Statistics (registered): successive-increment cosine c, diffusion ratio R, MSD exponent b, on parameters and on the
functional output U over sealed probe states; capability slope; across-warm-start displacement ratio rehab / cam_live."""
from __future__ import annotations

import glob
import json
import os

import numpy as np

import ckit
from ckit import RESULTS, atomic_json

from camrehab.metrics import mean_ci

EXP = "CAM-REHAB-C2"
BASE = os.path.join(RESULTS, EXP)


def flat(npz_path, groups=None):
    z = np.load(npz_path)
    keys = sorted(z.files)
    if groups is not None:
        from camrehab.model import CamResearchModel
        keys = [k for k in keys if CamResearchModel.module_group_of(k) in groups]
    return np.concatenate([z[k].astype(np.float64).ravel() for k in keys])


def rw_stats(thetas):
    """thetas[0] = initial, thetas[k] = end of run k. Statistics over the across-warm-start increments k >= 2."""
    th = np.stack(thetas)
    D = np.diff(th, axis=0)[1:]                                      # D_k = theta_k - theta_{k-1}, k = 2..K
    n = np.linalg.norm(D, axis=1)
    cos = [float(D[i] @ D[i + 1] / max(n[i] * n[i + 1], 1e-30)) for i in range(len(D) - 1)]
    tot = float(np.linalg.norm(th[-1] - th[1]) ** 2)
    R = tot / max(float((n ** 2).sum()), 1e-30)
    K = len(th) - 1
    lags = np.arange(1, K - 1)
    msd = [np.mean([np.linalg.norm(th[1 + i + m] - th[1 + i]) ** 2 for i in range(0, K - m)]) for m in lags]
    b = float(np.polyfit(np.log(lags), np.log(np.maximum(msd, 1e-30)), 1)[0]) if len(lags) >= 2 else None
    return {"cos_mean": float(np.mean(cos)), "cos": cos, "R": R, "msd_exponent": b, "incr_norms": n.tolist(),
            "displacement_sum": float(n.sum()), "first_run_norm": float(np.linalg.norm(th[1] - th[0])),
            "end_to_end_after_run1": float(np.sqrt(tot))}


def main():
    cells = {}
    for f in glob.glob(os.path.join(BASE, "*", "*", "seed*", "result.json")):
        regime, arm, sd = f.split(os.sep)[-4:-1]
        d = os.path.dirname(f)
        if not os.path.exists(os.path.join(d, "DONE.json")):
            continue
        r = json.load(open(f))
        K = len(r["runs"])
        th = [flat(os.path.join(d, "weights", f"run{k}.npz")) for k in range(K + 1)]
        U = [np.concatenate([np.asarray(r["runs"][k]["U"][f"f{q}"], float).ravel() for q in range(4)]) for k in range(K)]
        st = {"params": rw_stats(th)}
        st["U"] = rw_stats([U[0]] + U)                              # functional: run 1 as the start (no initial probe)
        ret = [np.mean([r["runs"][k]["eval"][f"learned/f{q}"]["norm_return"] for q in range(4)]) for k in range(K)]
        reto = [np.mean([r["runs"][k]["eval"][f"ordinary/f{q}"]["norm_return"] for q in range(4)]) for k in range(K)]
        st["capability_learned"] = ret
        st["capability_ordinary"] = reto
        st["capability_slope_learned"] = float(np.polyfit(np.arange(K), ret, 1)[0])
        st["capability_slope_ordinary"] = float(np.polyfit(np.arange(K), reto, 1)[0])
        st["promotions"] = [x["promotion"] for x in r["runs"]]
        st["governed"] = r.get("governed")
        cells.setdefault(regime, {}).setdefault(arm, {})[int(sd[4:])] = st
    summ = {"per_cell": cells, "aggregate": {}}
    for regime, arms in cells.items():
        agg = {}
        for arm, seeds in arms.items():
            v = list(seeds.values())
            agg[arm] = {k: mean_ci([x["params"][k] for x in v]) for k in ("cos_mean", "R", "msd_exponent",
                                                                           "displacement_sum", "first_run_norm")}
            agg[arm].update({f"U_{k}": mean_ci([x["U"][k] for x in v]) for k in ("cos_mean", "R", "msd_exponent",
                                                                                 "displacement_sum")})
            agg[arm]["capability_slope_learned"] = mean_ci([x["capability_slope_learned"] for x in v])
            agg[arm]["capability_slope_ordinary"] = mean_ci([x["capability_slope_ordinary"] for x in v])
            agg[arm]["n"] = len(v)
            c, R, b = agg[arm]["cos_mean"], agg[arm]["R"], agg[arm]["msd_exponent"]
            if c["lo"] is not None and R["lo"] is not None and b["lo"] is not None:
                agg[arm]["random_walk"] = bool(c["lo"] >= -0.2 and c["hi"] <= 0.2 and R["lo"] <= 1 <= R["hi"]
                                               and b["lo"] <= 1 <= b["hi"])
                agg[arm]["form"] = ("directed" if (R["lo"] > 1 and b["lo"] > 1) else
                                    "bounded / mean-reverting" if (R["hi"] < 1 and b["hi"] < 1) else
                                    "random-walk-like" if agg[arm]["random_walk"] else "mixed")
        if "cam_live" in arms and "rehab" in arms:
            s = sorted(set(arms["cam_live"]) & set(arms["rehab"]))
            ratio = [arms["rehab"][k]["params"]["displacement_sum"] / arms["cam_live"][k]["params"]["displacement_sum"]
                     for k in s]
            uratio = [arms["rehab"][k]["U"]["displacement_sum"] / max(1e-12, arms["cam_live"][k]["U"]["displacement_sum"])
                      for k in s]
            cr = mean_ci(ratio)
            agg["rehab_over_cam_displacement"] = cr
            agg["rehab_over_cam_U_displacement"] = mean_ci(uratio)
            agg["rehab_stops_it"] = bool(cr["hi"] is not None and cr["hi"] < 0.5)
            agg["capability_slope_diff_learned"] = mean_ci([arms["rehab"][k]["capability_slope_learned"] -
                                                            arms["cam_live"][k]["capability_slope_learned"] for k in s])
        summ["aggregate"][regime] = agg
    atomic_json(os.path.join(BASE, "summary.json"), summ)
    print(json.dumps(summ["aggregate"], indent=1, default=str)[:4000])


if __name__ == "__main__":
    main()
