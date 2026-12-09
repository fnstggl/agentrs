"""Claim 6: independent re-analysis of CAM-REHAB-C2 (warm-start drift) from the raw weight snapshots (reviewer code;
does not import analyze_c2 / camrehab.metrics).

Per cell (DONE only): theta_0 = initial, theta_k = end of run k (k = 1..8); increments across warm starts
D_k = theta_k - theta_{k-1}, k = 2..8.
  c        mean cosine of successive increments (registered)
  R        |theta_8 - theta_1|^2 / sum_k |D_k|^2 (registered)
  b_ta     MSD exponent, time-averaged MSD over all origins >= run 1 (what analyze_c2.py computes)
  b_reg    MSD exponent with the single origin theta_1, |theta_{1+m} - theta_1|^2, m = 1..6 (registered text)
  p_signflip(R)  exact randomisation p-value of R under independently sign-flipped increments (2^7 patterns): the
           null of a symmetric random walk with the observed step lengths (R is order-invariant, so it only tests the
           directions' correlation)
  radial   share of increment energy along theta_{k-1} (the weight-decay / norm-change direction) and |theta_k|
  groups   share of across-warm-start displacement energy and R per parameter group (first name component)
Across arms (paired seeds): rehab / cam_live displacement ratio sum_k |D_k| (registered 'stops it' iff CI < 0.5).
usage: python indep_c2.py -> results/cam_rehab/VERIFY-C/indep_c2.json
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

from vc_common import OUT_ROOT, REHABC_RESULTS, atomic_json, fmt_ci, t_ci  # noqa: E402

BASE = os.path.join(REHABC_RESULTS, "CAM-REHAB-C2")


def load_thetas(d: str, K: int):
    th, keys = [], None
    for k in range(K + 1):
        z = np.load(os.path.join(d, "weights", f"run{k}.npz"))
        if keys is None:
            keys = sorted(z.files)
        assert sorted(z.files) == keys
        th.append({n: z[n].astype(np.float64).ravel() for n in keys})
    return keys, th


def flat(t, keys):
    return np.concatenate([t[n] for n in keys])


def stats(TH: np.ndarray) -> dict:
    K = len(TH) - 1
    D = np.diff(TH, axis=0)[1:]                               # k = 2..K
    n = np.linalg.norm(D, axis=1)
    cos = [float(D[i] @ D[i + 1] / max(n[i] * n[i + 1], 1e-300)) for i in range(len(D) - 1)]
    tot = float(np.linalg.norm(TH[-1] - TH[1]) ** 2)
    R = tot / max(float((n ** 2).sum()), 1e-300)
    lags = np.arange(1, K - 1)
    msd_ta = [np.mean([np.linalg.norm(TH[1 + i + m] - TH[1 + i]) ** 2 for i in range(0, K - m)]) for m in lags]
    msd_reg = [np.linalg.norm(TH[1 + m] - TH[1]) ** 2 for m in lags]
    b_ta = float(np.polyfit(np.log(lags), np.log(np.maximum(msd_ta, 1e-300)), 1)[0])
    b_reg = float(np.polyfit(np.log(lags), np.log(np.maximum(msd_reg, 1e-300)), 1)[0])
    # exact sign-flip null for R
    m = len(D)
    G = D @ D.T
    signs = ((np.arange(2 ** m)[:, None] >> np.arange(m)[None]) & 1) * 2 - 1
    Rnull = np.einsum("si,ij,sj->s", signs, G, signs) / max(float((n ** 2).sum()), 1e-300)
    p_R = float((Rnull >= R - 1e-12).mean())
    # radial share: projection of D_k on the unit vector of theta_{k-1}
    rad = []
    for k in range(2, K + 1):
        u = TH[k - 1] / max(np.linalg.norm(TH[k - 1]), 1e-300)
        dk = TH[k] - TH[k - 1]
        rad.append(float((dk @ u) ** 2 / max(dk @ dk, 1e-300)))
    radial_signed = [float((TH[k] - TH[k - 1]) @ TH[k - 1] / max(np.linalg.norm(TH[k] - TH[k - 1]) *
                                                                   np.linalg.norm(TH[k - 1]), 1e-300))
                     for k in range(2, K + 1)]
    return {"c": float(np.mean(cos)), "R": R, "b_ta": b_ta, "b_reg": b_reg, "p_signflip_R": p_R,
            "R_null_mean": float(Rnull.mean()), "disp_sum": float(n.sum()), "radial_share_mean": float(np.mean(rad)),
            "cos_D_theta_prev_mean": float(np.mean(radial_signed)),
            "norm_theta": [float(np.linalg.norm(t)) for t in TH]}


def main():
    cells = {}
    for f in sorted(glob.glob(os.path.join(BASE, "*", "*", "seed*", "result.json"))):
        regime, arm, sd = f.split(os.sep)[-4:-1]
        d = os.path.dirname(f)
        if not os.path.exists(os.path.join(d, "DONE.json")):
            continue
        r = json.load(open(f))
        K = len(r["runs"])
        keys, th = load_thetas(d, K)
        TH = np.stack([flat(t, keys) for t in th])
        st = stats(TH)
        grp = {}
        groups = sorted({k.split(".")[0] for k in keys})
        tot_e = float(sum(np.linalg.norm(TH[k] - TH[k - 1]) ** 2 for k in range(2, K + 1)))
        for g in groups:
            gk = [k for k in keys if k.split(".")[0] == g]
            THg = np.stack([flat(t, gk) for t in th])
            e = float(sum(np.linalg.norm(THg[k] - THg[k - 1]) ** 2 for k in range(2, K + 1)))
            sg = stats(THg) if e > 0 else None
            grp[g] = {"energy_share": e / max(tot_e, 1e-300), "n": int(THg.shape[1]),
                      **({k2: sg[k2] for k2 in ("c", "R", "radial_share_mean")} if sg else {})}
        st["groups"] = grp
        st["K"] = K
        st["n_params"] = int(TH.shape[1])
        cells.setdefault(regime, {}).setdefault(arm, {})[int(sd[4:])] = st
    out = {"snapshot_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "per_cell": cells, "agg": {}}
    for regime, arms in cells.items():
        A = {}
        for arm, seeds in arms.items():
            v = list(seeds.values())
            A[arm] = {k: t_ci([x[k] for x in v]) for k in ("c", "R", "b_ta", "b_reg", "radial_share_mean",
                                                           "cos_D_theta_prev_mean", "disp_sum")}
            A[arm]["p_signflip_R"] = [x["p_signflip_R"] for x in v]
            A[arm]["seeds"] = sorted(seeds)
            c, R, bt, br = A[arm]["c"], A[arm]["R"], A[arm]["b_ta"], A[arm]["b_reg"]
            if c["lo"] is not None:
                A[arm]["random_walk_registered_rule_b_ta"] = bool(-0.2 <= c["lo"] and c["hi"] <= 0.2 and
                                                                  R["lo"] <= 1 <= R["hi"] and bt["lo"] <= 1 <= bt["hi"])
                A[arm]["random_walk_registered_rule_b_reg"] = bool(-0.2 <= c["lo"] and c["hi"] <= 0.2 and
                                                                   R["lo"] <= 1 <= R["hi"] and br["lo"] <= 1 <= br["hi"])
            gs = sorted({g for x in v for g in x["groups"]})
            A[arm]["groups"] = {g: {k: t_ci([x["groups"][g].get(k) for x in v if g in x["groups"]])
                                    for k in ("energy_share", "c", "R")} for g in gs}
        if "cam_live" in arms and "rehab" in arms:
            s = sorted(set(arms["cam_live"]) & set(arms["rehab"]))
            A["ratio_rehab_over_cam_disp"] = t_ci([arms["rehab"][k]["disp_sum"] / arms["cam_live"][k]["disp_sum"]
                                                   for k in s])
            A["ratio_seeds"] = s
        out["agg"][regime] = A
    atomic_json(os.path.join(OUT_ROOT, "indep_c2.json"), out)
    for regime, A in out["agg"].items():
        for arm in ("cam_live", "rehab"):
            if arm not in A:
                continue
            a = A[arm]
            print(regime, arm, "c", fmt_ci(a["c"]), "R", fmt_ci(a["R"]), "b_ta", fmt_ci(a["b_ta"]), "b_reg",
                  fmt_ci(a["b_reg"]), "radial", fmt_ci(a["radial_share_mean"]), "cos(D,theta)",
                  fmt_ci(a["cos_D_theta_prev_mean"]), "pR", [round(p, 3) for p in a["p_signflip_R"]],
                  "RW(b_ta)", a.get("random_walk_registered_rule_b_ta"), "RW(b_reg)", a.get("random_walk_registered_rule_b_reg"))
            top = sorted(a["groups"].items(), key=lambda kv: -(kv[1]["energy_share"]["mean"] or 0))[:5]
            print("   groups:", [(g, round(v["energy_share"]["mean"], 3), round(v["c"]["mean"] or 0, 2),
                                  round(v["R"]["mean"] or 0, 2)) for g, v in top])
        if "ratio_rehab_over_cam_disp" in A:
            print(regime, "rehab/cam displacement", fmt_ci(A["ratio_rehab_over_cam_disp"]), A["ratio_seeds"])


if __name__ == "__main__":
    main()
