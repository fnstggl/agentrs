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

Independence (lead, via the coordinator, 2026-12-09): this is the Phase 3 driver's OWN transcription of draft
1.4.2-1.4.4, written from the draft text; it does not import WS-STAT's `statval/p3_contrast.py`. `canonical()` and
`run_fixture()` give the numbers and verdicts in one flat form so that tests/test_phase3_contrast_cross.py can run
both implementations on WS-STAT's shared fixtures and require identical results. Readings of the draft that a
second transcription could take differently (each is a candidate if the two disagree):
* lambda: the EXACT trapezoid weights on log10 n (normalised); the draft prints them rounded to 4 decimals;
* "the arm's own CI95 lower bound of G_hat[a, k]" (floor): the arm's own replicates of the SAME contrast bootstrap
  (the stream of that (type, X)), so CAM's floor status is computed per contrast;
* percentiles: numpy's default (linear interpolation) on the B replicates;
* "at least 4 of 5 seeds": ceil(0.8 S) seeds whose mean over worlds of A exceeds the OTHER arm's point estimate;
* Holm: evalx.l1a2.holm within F1 (3) and within F2 (12), separately for p_two and p_ND; a family with missing
  members is adjusted over the members present.
Lead's tie ruling (2026-12-09, also for the registry): every weighted sum over checkpoints is correctly rounded
(math.fsum, ascending checkpoints: `checkpoint_sum`), and bootstrap p-values count ties inclusively within an
absolute 1e-12 (q* <= c + 1e-12; q* >= c - 1e-12).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

import protocol as PR


TIE_TOL = 1e-12          # lead's tie ruling (2026-12-09): ties count inclusively within an absolute 1e-12


def p_le(rep, c) -> float:
    """(1 + #{q* <= c}) / (B + 1), a replicate within 1e-12 of c counted as a tie (inclusive)."""
    rep = np.asarray(rep)
    return float((1 + np.sum(rep <= c + TIE_TOL)) / (rep.size + 1))


def p_ge(rep, c) -> float:
    """(1 + #{q* >= c}) / (B + 1), ties inclusive within 1e-12 (mirror of p_le)."""
    rep = np.asarray(rep)
    return float((1 + np.sum(rep >= c - TIE_TOL)) / (rep.size + 1))


def checkpoint_sum(weights, arrays) -> np.ndarray:
    """sum_k weights[k] * arrays[k] over the checkpoints in ascending order, CORRECTLY ROUNDED per element
    (math.fsum; lead's tie ruling 2026-12-09): order-independent, so two transcriptions agree bit for bit."""
    arrs = [np.asarray(a, np.float64) for a in arrays]
    shape = arrs[0].shape
    flat = [a.ravel() for a in arrs]
    out = np.array([math.fsum(float(w) * f[i] for w, f in zip(weights, flat)) for i in range(flat[0].size)],
                   np.float64)
    return out.reshape(shape)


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
    A = checkpoint_sum(lam, list(gain))                               # [S, W], ascending checkpoints, fsum
    return {"gain": gain, "A": A, "A_hat": float(np.nanmean(A)),
            "G_hat": [float(np.nanmean(g)) for g in gain], "level": [float(np.nanmean(y)) for y in t["y"]],
            "seed_A": [float(np.nanmean(a)) for a in A]}


# ------------------------------------------------------------------------------------------------ inference
# THE SWAPPABLE COMPONENT (lead, D6-108): how p-values and CIs are produced from per-arm, per-seed, per-world data.
# Everything else (gain over the initial weights, the fsum log-axis weights, Holm, the seed-agreement rule, the
# TOSTs, the floor and the verdict logic) uses only this interface:
#     inf = INFERENCE.compare(cam_matrix [S_c, W], x_matrix [S_x, W], stream)
#     inf.p_le(c), inf.p_ge(c)          one-sided p-values of the CAM-minus-X difference against c
#     inf.p_two()                       the two-sided directional p-value against 0
#     inf.ci(lo_pct, hi_pct)            an interval for the difference
#     inf.arm_ci(arm, lo_pct, hi_pct)   an interval for one arm's own mean ("cam" / "x"; the floor's CI95 lower bound)
# The drafted method (draft 1.4.2) is HierarchicalBootstrap. D6-108: WS-STAT found it anti-conservative (FASTER /
# SLOWER size about 12 % with kappa-4 seed heterogeneity); a seed-level method will replace it after WS-STAT's
# diagnostic and re-validation. No alternative is implemented here yet.
class BootstrapComparison:
    """One quantity's hierarchical-bootstrap replicates (draft 1.4.2)."""

    def __init__(self, reps: dict):
        self.reps = reps
        self.diff = reps["cam"] - reps["x"]

    def p_le(self, c) -> float:
        return p_le(self.diff, c)

    def p_ge(self, c) -> float:
        return p_ge(self.diff, c)

    def p_two(self) -> float:
        return min(1.0, 2 * min(self.p_le(0.0), self.p_ge(0.0)))

    def ci(self, lo, hi) -> list:
        return ci(self.diff, lo, hi)

    def arm_ci(self, arm: str, lo, hi) -> list:
        return ci(self.reps[arm], lo, hi)


class HierarchicalBootstrap:
    """The drafted inference: evalx.l1a2.hierarchical_replicates({"cam": M_cam, "x": M_x}, B, stream) (one world draw
    shared by both arms, seeds per arm; the same stream for every quantity of a contrast), percentile intervals,
    p_le / p_ge with the lead's 1e-12 tie rule."""
    name = "hierarchical-bootstrap/v1 (PHASE3_PREREG_DRAFT r2 1.4.2; D6-108: to be replaced by a seed-level method)"

    def __init__(self, n_boot: int = PR.BOOTSTRAP):
        self.n_boot = int(n_boot)

    def compare(self, cam_m, x_m, stream: str) -> BootstrapComparison:
        from crucible6.evalx.l1a2 import hierarchical_replicates
        return BootstrapComparison(hierarchical_replicates({"cam": cam_m, "x": x_m}, self.n_boot, stream))


def contrast_one(cam: dict, x: dict, stream: str, n_boot: int, m_star: float, lam, margin=PR.MARGIN,
                 inference=None) -> dict:
    """One (type, X) contrast (draft 1.4.2-1.4.3); `inference` defaults to HierarchicalBootstrap(n_boot)."""
    inf = inference or HierarchicalBootstrap(n_boot)
    qc, qx = arm_quantities(cam, lam), arm_quantities(x, lam)
    K = len(lam)
    iA = inf.compare(qc["A"], qx["A"], stream)
    ik = [inf.compare(qc["gain"][k], qx["gain"][k], stream) for k in range(K)]
    ilv = [inf.compare(cam["y"][k], x["y"][k], stream) for k in range(K)]

    def tost(i):
        return max(i.p_le(-margin), i.p_ge(margin))
    out = {"inference": getattr(inf, "name", type(inf).__name__),
           "delta": qc["A_hat"] - qx["A_hat"], "delta_ci95": iA.ci(2.5, 97.5), "delta_ci90": iA.ci(5, 95),
           "delta_k": [qc["G_hat"][k] - qx["G_hat"][k] for k in range(K)],
           "delta_k_ci95": [i.ci(2.5, 97.5) for i in ik], "delta_k_ci90": [i.ci(5, 95) for i in ik],
           "p_two": iA.p_two(), "p_tost": [tost(iA)] + [tost(i) for i in ik]}
    out["p_nd"] = max(out["p_tost"])
    learns = {}
    for name, q in (("cam", qc), ("x", qx)):
        lo = [i.arm_ci(name, 2.5, 97.5)[0] for i in ik]
        learns[name] = {"G_hat": q["G_hat"], "G_ci95_lo": lo,
                        "learns_detectably": any(lo[k] > 0 and q["G_hat"][k] >= m_star for k in range(K))}
    out["floor"] = {"m_star": m_star, "arms": learns,
                    "at_floor": not (learns["cam"]["learns_detectably"] or learns["x"]["learns_detectably"])}
    S_c, S_x = len(qc["seed_A"]), len(qx["seed_A"])
    out["seed_rule"] = {"cam_seeds_above_x": int(sum(v > qx["A_hat"] for v in qc["seed_A"])),
                        "x_seeds_above_cam": int(sum(v > qc["A_hat"] for v in qx["seed_A"])),
                        "required_cam": seed_rule(S_c), "required_x": seed_rule(S_x),
                        "cam_seed_A": qc["seed_A"], "x_seed_A": qx["seed_A"]}
    out["secondary"] = {
        "level_contrast": [float(np.nanmean(cam["y"][k]) - np.nanmean(x["y"][k])) for k in range(K)],
        "level_contrast_ci95": [i.ci(2.5, 97.5) for i in ilv],
        "linear_axis_auc_delta": float(math.fsum(w * g for w, g in zip(linear_weights(), qc["G_hat"]))
                                       - math.fsum(w * g for w, g in zip(linear_weights(), qx["G_hat"])))
        if K == len(PR.CLAIM_GRID) else None}
    return out


def linear_weights(grid=PR.CLAIM_GRID) -> list:
    x = [float(g) for g in grid]
    w = [0.0] * len(x)
    for i in range(len(x) - 1):
        d = x[i + 1] - x[i]
        w[i] += d / 2
        w[i + 1] += d / 2
    s = math.fsum(w)
    return [v / s for v in w]


def decision(c: dict, p_two_adj: float, p_nd_adj: float, alpha=PR.ALPHA) -> dict:
    """Draft 1.4.4 row by row. `faster` / `slower` / `nd` are the directional and equivalence conditions without the
    floor (the floor overrides them in the verdict). CI comparisons are strict (no tolerance)."""
    sr = c["seed_rule"]
    faster = bool(p_two_adj < alpha and c["delta_ci95"][0] > 0 and sr["cam_seeds_above_x"] >= sr["required_cam"])
    slower = bool(p_two_adj < alpha and c["delta_ci95"][1] < 0 and sr["x_seeds_above_cam"] >= sr["required_x"])
    nd = bool(p_nd_adj < alpha)
    if c["floor"]["at_floor"]:
        v = "NOT ANSWERED (floor)"
    elif faster or slower:
        d = "FASTER" if faster else "SLOWER"
        v = f"{d} (within the equivalence margin)" if nd else d
    else:
        v = "NO DIFFERENT" if nd else "INCONCLUSIVE"
    return {"faster": faster, "slower": slower, "nd": nd, "verdict": v}


def verdict(c: dict, p_two_adj: float, p_nd_adj: float, alpha=PR.ALPHA) -> str:
    return decision(c, p_two_adj, p_nd_adj, alpha)["verdict"]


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
            n_boot: int = PR.BOOTSTRAP, m_star: float = PR.M_STAR_PROVISIONAL, competitors=PR.COMPETITORS,
            inference=None) -> dict:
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
            c = contrast_one(cam, x, st, n_boot, m_star, lam, inference=inference)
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


# ------------------------------------------------------------------------------------------------ cross-checks
CANONICAL_FIELDS = ("delta", "delta_ci95", "delta_ci90", "delta_k", "delta_k_ci95", "delta_k_ci90", "p_two", "p_tost",
                    "p_nd", "p_two_holm", "p_nd_holm", "verdict")


def canonical(contrast: dict) -> dict:
    """One contrast's numbers and verdict in the flat form compared with another implementation."""
    c = contrast
    out = {k: c[k] for k in CANONICAL_FIELDS if k in c}
    out["at_floor"] = c["floor"]["at_floor"]
    out["learns_detectably"] = {a: c["floor"]["arms"][a]["learns_detectably"] for a in ("cam", "x")}
    out["G_hat"] = {a: c["floor"]["arms"][a]["G_hat"] for a in ("cam", "x")}
    out["G_ci95_lo"] = {a: c["floor"]["arms"][a]["G_ci95_lo"] for a in ("cam", "x")}
    out["seeds_above"] = {"cam": c["seed_rule"]["cam_seeds_above_x"], "x": c["seed_rule"]["x_seeds_above_cam"]}
    return out


def run_fixture(fx: dict) -> dict:
    """Run the decision on a fixture: {"cases": {"<type>|<X>": {"cam": {"y": [K][S][W], "y0": [S][W],
    "yr": [S][W]}, "x": {...}, "stream": str}}, "m_star": float, "n_boot": int, "grid": [...] (optional),
    "lambda": [...] (optional: overrides the exact weights; recorded)}. Holm over the cases of each declared family
    present. Returns {"<type>|<X>": canonical(...)}."""
    from crucible6.evalx.l1a2 import holm
    grid = tuple(fx.get("grid", PR.CLAIM_GRID))
    lam = tuple(fx["lambda"]) if fx.get("lambda") is not None else PR.trapezoid_log_weights(grid)
    res = {}
    for key, case in fx["cases"].items():
        arms = {a: {"y": np.asarray(case[a]["y"], np.float64), "y0": np.asarray(case[a]["y0"], np.float64),
                    "yr": np.asarray(case[a].get("yr", case[a]["y0"]), np.float64)} for a in ("cam", "x")}
        res[key] = contrast_one(arms["cam"], arms["x"], case["stream"], int(fx["n_boot"]), float(fx["m_star"]), lam)
    for fam in PR.FAMILIES.values():
        keys = [k for k in res if k.split("|")[0] in fam["types"]]
        h2 = holm({k: res[k]["p_two"] for k in keys}, PR.ALPHA)
        hn = holm({k: res[k]["p_nd"] for k in keys}, PR.ALPHA)
        for k in keys:
            res[k]["p_two_holm"], res[k]["p_nd_holm"] = h2[k][0], hn[k][0]
            res[k]["verdict"] = verdict(res[k], res[k]["p_two_holm"], res[k]["p_nd_holm"])
    return {k: canonical(v) for k, v in res.items()}


# ------------------------------------------------------------------------------------------------ shared API
VERDICT_CODE = {"NOT ANSWERED (floor)": "NOT_ANSWERED", "FASTER": "FASTER", "SLOWER": "SLOWER",
                "NO DIFFERENT": "NO_DIFFERENT", "INCONCLUSIVE": "INCONCLUSIVE",
                "FASTER (within the equivalence margin)": "FASTER_WITHIN",
                "SLOWER (within the equivalence margin)": "SLOWER_WITHIN"}


def evaluate_family(y: dict, m_star, *, resamples: int = PR.BOOTSTRAP, suffix: str = "", alpha: float = PR.ALPHA,
                    experiment_id: str = PR.EXPERIMENT_ID, lam=None, inference=None) -> dict:
    """The cross-test API agreed through the lead (2026-12-09), on THIS transcription: y = {type: {arm: [S, W, 1 + K]
    caused rates (the initial weights, then the claim checkpoints ascending)}}, arm "cam" plus competitors; every
    (type, competitor) pair of y is ONE Holm family (the caller passes F1 or F2); m_star a float or {type: float}.
    Returns {"<type>/cam-vs-<X>": record} with the shared record fields (estimates, CIs, p-values, the floor, the
    conditions and the verdict code)."""
    from crucible6.evalx.l1a2 import holm
    lam = PR.LAMBDA if lam is None else tuple(lam)        # default: the exact trapezoid weights (this reading)
    raw = {}
    for t in sorted(y):
        def tab(a):
            arr = np.asarray(y[t][a], np.float64)
            return {"y": np.moveaxis(arr[..., 1:], -1, 0), "y0": arr[..., 0], "yr": arr[..., 0]}
        cam = tab("cam")
        ms = float(m_star[t] if isinstance(m_star, dict) else m_star)
        for X in sorted(a for a in y[t] if a != "cam"):
            raw[f"{t}/cam-vs-{X}"] = contrast_one(cam, tab(X), PR.contrast_stream(experiment_id, t, X) + suffix,
                                                  int(resamples), ms, lam, inference=inference)
    h2 = holm({k: c["p_two"] for k, c in raw.items()}, alpha)
    hn = holm({k: c["p_nd"] for k, c in raw.items()}, alpha)
    out = {}
    for k, c in raw.items():
        d = decision(c, h2[k][0], hn[k][0], alpha)
        r = {"auc:est": c["delta"], "auc:p_tost": c["p_tost"][0], "ci95_lo": c["delta_ci95"][0],
             "ci95_hi": c["delta_ci95"][1], "p_two": c["p_two"], "p_nd": c["p_nd"], "p_two_holm": h2[k][0],
             "p_nd_holm": hn[k][0], "floor": c["floor"]["at_floor"],
             "learns_cam": c["floor"]["arms"]["cam"]["learns_detectably"],
             "learns_x": c["floor"]["arms"]["x"]["learns_detectably"],
             "seeds_cam_above": c["seed_rule"]["cam_seeds_above_x"],
             "seeds_x_above": c["seed_rule"]["x_seeds_above_cam"],
             "directional_pass": d["faster"] or d["slower"], "nd_pass": d["nd"], "verdict": VERDICT_CODE[d["verdict"]]}
        for i in range(len(lam)):
            r.update({f"k{i + 1}:est": c["delta_k"][i], f"k{i + 1}:p_tost": c["p_tost"][i + 1],
                      f"k{i + 1}:cam_g": c["floor"]["arms"]["cam"]["G_hat"][i],
                      f"k{i + 1}:cam_lo": c["floor"]["arms"]["cam"]["G_ci95_lo"][i],
                      f"k{i + 1}:x_g": c["floor"]["arms"]["x"]["G_hat"][i],
                      f"k{i + 1}:x_lo": c["floor"]["arms"]["x"]["G_ci95_lo"][i]})
        out[k] = r
    return out
