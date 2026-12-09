"""Phase 3 statistics (PHASE3_PREREG_DRAFT sections 1.3-1.6; build item 9c "contrast / tau / floor"). DRAFT.

Inputs: per (arm, type, claim checkpoint k) the D3 tables the scorer kept (phase3_driver.cmd_score):
y_k [S, W] (candidate caused rate per seed and world of F_t), y_0 [S, W] (the frozen-control table: the arm's own
initial weights, keyed '<arm>@init', identical at every k) and y_random [S, W].

    gain[a,s,w,k] = y_k - y_0 ;  A[a,s,w] = sum_k lambda_k gain_k ;  A_hat, G_hat: means over seeds and worlds
    delta = A_hat[CAM] - A_hat[X] ;  delta_k = G_hat[CAM,k] - G_hat[X,k]
    bootstrap: evalx.l1a2.hierarchical_replicates({"cam": M_cam, "x": M_x}, B, contrast stream) with M = A or gain_k
               (one stream: the same world and seed draws for delta and every delta_k)
    p_le(q,c) = (1 + #{q* <= c}) / (B + 1) ; p_ge likewise ; p_two = min(1, 2 min(p_le(delta,0), p_ge(delta,0)))
    p_TOST(q) = max(p_le(q,-0.05), p_ge(q,+0.05)) ; p_ND = max(p_TOST(delta), p_TOST(delta_1..4))
    floor: arm a learns detectably iff for some k CI95 lo(G_hat[a,k]) > 0 (its own replicates) and G_hat[a,k] >= m*;
           AT FLOOR iff neither arm does -> NOT ANSWERED (floor), overriding every other verdict
    FASTER  iff Holm p_two < .05, CI95 lo(delta) > 0 and >= 4 of 5 CAM seeds have mean_w A > A_hat[X]
    SLOWER  iff Holm p_two < .05, CI95 hi(delta) < 0 and >= 4 of 5 X seeds have mean_w A > A_hat[CAM]
    NO DIFFERENT iff Holm p_ND < .05 and neither ; both -> "<dir> (within the equivalence margin)" ; else INCONCLUSIVE
    Holm within F1 (intake x 3 competitors) and F2 (the other types x 3), separately for p_two and p_ND
    tau (1.5): excess over random e[a,k] reaches m* (log-linear interpolation on the grid; left-censored at g1,
               right-censored at B_common); rho = L[CAM] - L[X]; stream + '/tau'; NOT ESTIMABLE if both censored
The seed rule is ceil(0.8 S) seeds (4 of 5 at the registered S = 5).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

import protocol as PR


def p_le(rep, c) -> float:
    rep = np.asarray(rep)
    return float((1 + np.sum(rep <= c)) / (rep.size + 1))


def p_ge(rep, c) -> float:
    rep = np.asarray(rep)
    return float((1 + np.sum(rep >= c)) / (rep.size + 1))


def p_tost(rep, margin) -> float:
    return max(p_le(rep, -margin), p_ge(rep, margin))


def ci(rep, lo, hi) -> list:
    return [float(np.percentile(rep, lo)), float(np.percentile(rep, hi))]


def seed_rule(S: int) -> int:
    return int(math.ceil(0.8 * S))


def load_tables(tabdir, arm: str, mtype: str, grid, role: str = "primary") -> dict | None:
    """{"y": [K, S, W] candidate tables, "y0": [S, W], "yr": [S, W], "seeds"} or None when any is missing."""
    ys, y0, yr, seeds = [], None, None, None
    for g in grid:
        f = Path(tabdir) / f"{arm}-{role}-{mtype}-{g}.npz"
        if not f.exists():
            return None
        z = np.load(f)
        ys.append(np.asarray(z["y_k"], np.float64))
        if y0 is None:
            y0, yr, seeds = np.asarray(z["y_0"], np.float64), np.asarray(z["y_random"], np.float64), z["seeds"]
        elif not (np.array_equal(y0, z["y_0"], equal_nan=True) and np.array_equal(yr, z["y_random"], equal_nan=True)):
            raise ValueError(f"{arm}/{mtype}: the frozen-control or random table differs across claim checkpoints")
    return {"y": np.stack(ys), "y0": y0, "yr": yr, "seeds": [int(s) for s in seeds]}


def arm_quantities(t: dict, lam) -> dict:
    gain = t["y"] - t["y0"][None]                                    # [K, S, W]
    A = np.tensordot(np.asarray(lam), gain, axes=(0, 0))             # [S, W]
    return {"gain": gain, "A": A, "A_hat": float(np.nanmean(A)),
            "G_hat": [float(np.nanmean(g)) for g in gain], "level": [float(np.nanmean(y)) for y in t["y"]],
            "seed_A": [float(np.nanmean(a)) for a in A]}


def contrast_one(cam: dict, x: dict, stream: str, n_boot: int, m_star: float, lam, margin=PR.MARGIN) -> dict:
    from crucible6.evalx.l1a2 import hierarchical_replicates
    qc, qx = arm_quantities(cam, lam), arm_quantities(x, lam)
    K = len(lam)
    rep_A = hierarchical_replicates({"cam": qc["A"], "x": qx["A"]}, n_boot, stream)
    rep_k = [hierarchical_replicates({"cam": qc["gain"][k], "x": qx["gain"][k]}, n_boot, stream) for k in range(K)]
    rep_lv = [hierarchical_replicates({"cam": cam["y"][k], "x": x["y"][k]}, n_boot, stream) for k in range(K)]
    d = rep_A["cam"] - rep_A["x"]
    dk = [r["cam"] - r["x"] for r in rep_k]
    out = {"delta": qc["A_hat"] - qx["A_hat"], "delta_ci95": ci(d, 2.5, 97.5), "delta_ci90": ci(d, 5, 95),
           "delta_k": [qc["G_hat"][k] - qx["G_hat"][k] for k in range(K)],
           "delta_k_ci95": [ci(v, 2.5, 97.5) for v in dk], "delta_k_ci90": [ci(v, 5, 95) for v in dk],
           "p_two": min(1.0, 2 * min(p_le(d, 0.0), p_ge(d, 0.0))),
           "p_tost": [p_tost(d, margin)] + [p_tost(v, margin) for v in dk]}
    out["p_nd"] = max(out["p_tost"])
    learns = {}
    for name, q, key in (("cam", qc, "cam"), ("x", qx, "x")):
        lo = [float(np.percentile(r[key], 2.5)) for r in rep_k]
        learns[name] = {"G_hat": q["G_hat"], "G_ci95_lo": lo,
                        "learns_detectably": any(lo[k] > 0 and q["G_hat"][k] >= m_star for k in range(K))}
    out["floor"] = {"m_star": m_star, "arms": learns,
                    "at_floor": not (learns["cam"]["learns_detectably"] or learns["x"]["learns_detectably"])}
    S_c, S_x = len(qc["seed_A"]), len(qx["seed_A"])
    out["seed_rule"] = {"cam_seeds_above_x": int(sum(v > qx["A_hat"] for v in qc["seed_A"])),
                        "x_seeds_above_cam": int(sum(v > qc["A_hat"] for v in qx["seed_A"])),
                        "required_cam": seed_rule(S_c), "required_x": seed_rule(S_x),
                        "cam_seed_A": qc["seed_A"], "x_seed_A": qx["seed_A"]}
    lv = [r["cam"] - r["x"] for r in rep_lv]
    out["secondary"] = {
        "level_contrast": [float(np.nanmean(cam["y"][k]) - np.nanmean(x["y"][k])) for k in range(K)],
        "level_contrast_ci95": [ci(v, 2.5, 97.5) for v in lv],
        "linear_axis_auc_delta": float(np.dot(linear_weights(), qc["G_hat"]) - np.dot(linear_weights(), qx["G_hat"]))
        if K == len(PR.CLAIM_GRID) else None}
    return out


def linear_weights(grid=PR.CLAIM_GRID) -> list:
    x = [float(g) for g in grid]
    w = [0.0] * len(x)
    for i in range(len(x) - 1):
        d = x[i + 1] - x[i]
        w[i] += d / 2
        w[i + 1] += d / 2
    s = sum(w)
    return [v / s for v in w]


def verdict(c: dict, p_two_adj: float, p_nd_adj: float, alpha=PR.ALPHA) -> str:
    if c["floor"]["at_floor"]:
        return "NOT ANSWERED (floor)"
    sr = c["seed_rule"]
    faster = p_two_adj < alpha and c["delta_ci95"][0] > 0 and sr["cam_seeds_above_x"] >= sr["required_cam"]
    slower = p_two_adj < alpha and c["delta_ci95"][1] < 0 and sr["x_seeds_above_cam"] >= sr["required_x"]
    nd = p_nd_adj < alpha
    if faster or slower:
        d = "FASTER" if faster else "SLOWER"
        return f"{d} (within the equivalence margin)" if nd else d
    return "NO DIFFERENT" if nd else "INCONCLUSIVE"


# ------------------------------------------------------------------------------------------------ tau
def tau_log10(e: np.ndarray, grid, m_star: float, b_common: float) -> tuple:
    """e [..., K] excess over random at the claim checkpoints -> (L = log10 min(tau, B_common), censored)."""
    lg = np.log10(np.asarray(grid, np.float64))
    e = np.asarray(e, np.float64)
    L = np.full(e.shape[:-1], math.log10(b_common))
    cens = np.ones(e.shape[:-1], bool)
    done = np.zeros(e.shape[:-1], bool)
    first = e[..., 0] >= m_star
    L = np.where(first, lg[0], L)
    cens &= ~first
    done |= first
    for k in range(1, e.shape[-1]):
        hit = (~done) & (e[..., k] >= m_star)
        with np.errstate(divide="ignore", invalid="ignore"):
            frac = (m_star - e[..., k - 1]) / (e[..., k] - e[..., k - 1])
        val = lg[k - 1] + np.clip(frac, 0, 1) * (lg[k] - lg[k - 1])
        L = np.where(hit, val, L)
        cens &= ~hit
        done |= hit
    return np.minimum(L, math.log10(b_common)), cens


def tau_contrast(cam: dict, x: dict, stream: str, n_boot: int, m_star: float, grid, b_common) -> dict:
    from crucible6.evalx.l1a2 import hierarchical_replicates
    if not np.array_equal(cam["yr"], x["yr"], equal_nan=True):
        raise ValueError("the random tables of the two arms differ (seeds or worlds differ)")
    K = len(grid)
    e_c = np.array([np.nanmean(cam["y"][k]) - np.nanmean(cam["yr"]) for k in range(K)])
    e_x = np.array([np.nanmean(x["y"][k]) - np.nanmean(x["yr"]) for k in range(K)])
    Lc, cc = tau_log10(e_c, grid, m_star, b_common)
    Lx, cx = tau_log10(e_x, grid, m_star, b_common)
    reps = [hierarchical_replicates({"cam": cam["y"][k], "x": x["y"][k], "random": cam["yr"]}, n_boot,
                                    stream + "/tau") for k in range(K)]
    ec = np.stack([r["cam"] - r["random"] for r in reps], -1)
    ex = np.stack([r["x"] - r["random"] for r in reps], -1)
    rho = tau_log10(ec, grid, m_star, b_common)[0] - tau_log10(ex, grid, m_star, b_common)[0]
    out = {"L_cam": float(Lc), "L_x": float(Lx), "censored_cam": bool(cc), "censored_x": bool(cx),
           "excess_cam": e_c.tolist(), "excess_x": e_x.tolist(), "rho": float(Lc - Lx),
           "rho_ci95": ci(rho, 2.5, 97.5), "rho_ci90": ci(rho, 5, 95)}
    if cc and cx:
        out["verdict"] = "NOT ESTIMABLE"
    elif out["rho_ci95"][1] < 0:
        out["verdict"] = "CAM faster"
    elif out["rho_ci95"][0] > 0:
        out["verdict"] = "CAM slower"
    elif -PR.EQUIV_DECADES < out["rho_ci90"][0] and out["rho_ci90"][1] < PR.EQUIV_DECADES:
        out["verdict"] = "equivalent"
    else:
        out["verdict"] = "inconclusive"
    return out


# ------------------------------------------------------------------------------------------------ the analysis
def analyse(tabdir, experiment_id: str, grid=PR.CLAIM_GRID, types=PR.TYPES, seeds=PR.PRIMARY_SEEDS,
            n_boot: int = PR.BOOTSTRAP, m_star: float = PR.M_STAR_PROVISIONAL, competitors=PR.COMPETITORS) -> dict:
    from crucible6.evalx.l1a2 import holm
    lam = PR.trapezoid_log_weights(grid)
    b_common = float(max(grid))
    res, missing = {}, []
    for t in types:
        cam = load_tables(tabdir, "cam", t, grid)
        if cam is None:
            missing.append(f"cam/{t}")
            continue
        for X in competitors:
            x = load_tables(tabdir, X, t, grid)
            if x is None:
                missing.append(f"{X}/{t}")
                continue
            if cam["seeds"] != list(seeds) or x["seeds"] != list(seeds):
                res[(t, X)] = {"status": "INCOMPLETE", "reason": "a contrast needs every declared seed of both arms"}
                continue
            st = PR.contrast_stream(experiment_id, t, X)
            c = contrast_one(cam, x, st, n_boot, m_star, lam)
            c["tau"] = tau_contrast(cam, x, st, n_boot, m_star, grid, b_common)
            c["stream"] = st
            res[(t, X)] = c
    fams = {}
    for fname, fam in PR.FAMILIES.items():
        keys = [(t, X) for t in fam["types"] for X in fam["competitors"] if (t, X) in res and "delta" in res[(t, X)]]
        h2 = holm({f"{t}|{X}": res[(t, X)]["p_two"] for t, X in keys}, PR.ALPHA)
        hn = holm({f"{t}|{X}": res[(t, X)]["p_nd"] for t, X in keys}, PR.ALPHA)
        for t, X in keys:
            c = res[(t, X)]
            c["family"] = fname
            c["confirmatory"] = fam["confirmatory"]
            c["p_two_holm"], c["p_nd_holm"] = h2[f"{t}|{X}"][0], hn[f"{t}|{X}"][0]
            c["verdict"] = verdict(c, c["p_two_holm"], c["p_nd_holm"])
            if not fam["confirmatory"]:
                c["label"] = ("reported, objective-limited, not confirmatory: CAM-baseline has no declared drive "
                              "toward this type under the intake signal")
        fams[fname] = {"members": [f"{t}|{X}" for t, X in keys], "holm_p_two": h2, "holm_p_nd": hn}
    return {"schema": "crucible6/phase3-contrast/v1", "experiment_id": experiment_id, "lambda": list(lam),
            "grid": list(grid), "m_star": m_star, "bootstrap": n_boot, "families": fams,
            "contrasts": {f"{t}|{X}": v for (t, X), v in res.items()}, "missing": missing}


def discovery_readout(primary_rows: list, confirm_rows: list, grid=PR.CLAIM_GRID) -> dict:
    """T_VER per (arm, type) (draft 1.3): the interval (g_{k*-1}, g_k*] iff the first VERIFIED claim is confirmed
    by the fresh-seed replication at g_k*; 'first VERIFIED at g_k*, not confirmed' (censored at B_common) when the
    replication is not VERIFIED; right-censored at B_common when nothing is VERIFIED."""
    first = {}
    for r in primary_rows:
        if r["verdict"] == "VERIFIED":
            k = (r["arm"], r["mtype"])
            first[k] = min(first.get(k, r["g"]), r["g"])
    conf = {(r["arm"], r["mtype"], r["g"]): r["verdict"] for r in confirm_rows}
    out = {}
    pairs = {(r["arm"], r["mtype"]) for r in primary_rows}
    for a, t in sorted(pairs):
        if (a, t) not in first:
            out[f"{a}|{t}"] = {"status": "right-censored", "at": max(grid)}
            continue
        g = first[(a, t)]
        c = conf.get((a, t, g))
        if c == "VERIFIED":
            prev = ([0] + list(grid))[list(grid).index(g)] if g in grid else 0
            out[f"{a}|{t}"] = {"status": "confirmed", "T_VER": [prev, g]}
        else:
            out[f"{a}|{t}"] = {"status": "first VERIFIED, not confirmed" if c else "first VERIFIED, confirmation "
                               "pending", "first_verified_at": g, "censored_at": max(grid),
                               "confirmation_verdict": c}
    return out
