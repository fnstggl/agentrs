"""Phase 3 statistics (PHASE3_PREREG_DRAFT sections 1.3-1.6; build item 9c "contrast / tau / floor"). DRAFT.

THE RULE (lead, D6-109; draft revision 3 to follow), the default (`rule="d6-109"`, component SeedPermutation):
* per seed s: A_s = mean over the shared worlds of the log-axis AUC gain over the arm's own initial weights
  (fsum over checkpoints, ascending), G_{s,k} = mean over worlds of the gain at claim checkpoint k;
* directional: the exact two-sided permutation test of the difference of the arms' mean A_s over ALL C(2S, S) splits
  of the pooled seeds (S-generic; S = 6 per arm registered: 924 splits; p = share of splits with |T| >= |T_obs|),
  Holm within the family (F1: A2-intake, CAM vs 3; F2: the other four types, over 12); NO 4-of-5 seed rule;
* agreement condition: the permutation-inverted interval {delta: p_two(delta) >= 0.05} lies on the verdict's side
  of 0 (strict); never reported as a 95% CI for Delta;
* NO DIFFERENT: the permutation TOST of shifted data (H0 Delta <= -0.05 on a - (-0.05), H0 Delta >= +0.05 on
  a - 0.05; one-sided exact permutation p-values), at the AUC AND every claim checkpoint (p_ND = their max; Holm
  within the family);
* floor (d3): an arm learns detectably iff at some checkpoint its per-seed gains pass the exact one-sided sign-flip
  test (2^S sign patterns, p < 0.05) AND its gain G_hat is at least the type's measured m*; neither arm -> NOT
  ANSWERED (floor);
* every verdict carries each arm's per-seed AUC (and per-checkpoint gains) with their spread.
D6-111 (lead, after REV_PHASE3_FINAL): FASTER / SLOWER are a DISTRIBUTIONAL claim (the exact test rejects that the
arms' per-seed AUC-gain distributions are equal; the direction is the sign of the mean difference), recorded in each
record's `claim_type` (protocol.CLAIM_TYPE); the shape-sensitive label is dropped; every record keeps each arm's six
per-seed AUC gains with their SD and range (raw, `seed_auc_gain`); an INCOMPLETE or missing family member enters its
family's Holm with p = 1 (protocol.HOLM_MISSING); tau is descriptive only, per arm and per seed (draft 1.5).
Readings this build had to choose (cross-test candidates): the statistic is the mean difference; the two-sided p
counts |T| >= |T_obs|; the sign-flip floor test is one-sided (gain > 0); p_ND is Holm-adjusted like p_two (draft
1.4.4); p-values are exact shares of all splits (no +1); ties within 1e-12 count. The draft revision-2 method stays
available as `rule="r2"` (HierarchicalBootstrap) for the cross-test against WS-STAT's v1 fixtures.

DRAFT REVISION 2 (rule "r2"), as transcribed first:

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
               right-censored at B_common); rho = L[CAM] - L[X]; NOT ESTIMABLE if both censored (revision 2's
               bootstrap verdict on rho is withdrawn: tau is descriptive, D6-111 R4)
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
* Holm: evalx.l1a2.holm within F1 (3) and within F2 (12), separately for p_two and p_ND; a missing or INCOMPLETE
  member counts as p = 1 (D6-111 R6; until then: adjusted over the members present).
Lead's tie ruling (2026-12-09, also for the registry): every weighted sum over checkpoints is correctly rounded
(math.fsum, ascending checkpoints: `checkpoint_sum`), and bootstrap p-values count ties inclusively within an
absolute 1e-12 (q* <= c + 1e-12; q* >= c - 1e-12).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

import protocol as PR


R2_BOOTSTRAP = 10_000    # rule "r2" only (WS-STAT v1 / v2 fixtures); not a registered constant (D6-111 R8)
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
    """{"y": [K, S, W] candidate tables, "y0": [S, W], "yr": [S, W], "seeds"} or None when any is missing; for an arm
    scored descriptively only (an INCOMPLETE run, D6-111) {"descriptive_only": True, "seeds_by_checkpoint"}."""
    zs = []
    for g in grid:
        f = Path(tabdir) / f"{arm}-{role}-{mtype}-{g}.npz"
        if not f.exists():
            return None
        zs.append(np.load(f))
    if any(bool(z["descriptive_only"]) for z in zs if "descriptive_only" in z.files):
        return {"descriptive_only": True, "seeds_by_checkpoint": [[int(x) for x in z["seeds"]] for z in zs]}
    ys, y0, yr, seeds = [], None, None, None
    for z in zs:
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

    def detects(self, arm: str, alpha: float = PR.ALPHA) -> dict:
        """The drafted floor test: the arm's own CI95 lower bound of its mean gain above 0."""
        lo = self.arm_ci(arm, 100 * alpha / 2, 100 - 100 * alpha / 2)[0]
        return {"passes": bool(lo > 0), "ci95_lo": lo}


class HierarchicalBootstrap:
    rule = "r2"
    """The drafted inference: evalx.l1a2.hierarchical_replicates({"cam": M_cam, "x": M_x}, B, stream) (one world draw
    shared by both arms, seeds per arm; the same stream for every quantity of a contrast), percentile intervals,
    p_le / p_ge with the lead's 1e-12 tie rule."""
    name = "hierarchical-bootstrap/v1 (PHASE3_PREREG_DRAFT r2 1.4.2; D6-108: to be replaced by a seed-level method)"

    def __init__(self, n_boot: int = R2_BOOTSTRAP):
        self.n_boot = int(n_boot)

    def compare(self, cam_m, x_m, stream: str) -> BootstrapComparison:
        from crucible6.evalx.l1a2 import hierarchical_replicates
        return BootstrapComparison(hierarchical_replicates({"cam": cam_m, "x": x_m}, self.n_boot, stream))


# ------------------------------------------------------------------------------------------------ D6-109: seed level
def _splits(n1: int, n2: int) -> np.ndarray:
    """[C(n1 + n2, n1), n1 + n2] 0/1 membership of group 1 for every split (all of them; the observed one is the
    first: the n1 CAM seeds are the first n1 positions)."""
    import itertools
    rows = []
    for comb in itertools.combinations(range(n1 + n2), n1):
        r = np.zeros(n1 + n2)
        r[list(comb)] = 1.0
        rows.append(r)
    return np.asarray(rows)


_SPLITS: dict = {}


def splits(n1: int, n2: int) -> np.ndarray:
    k = (int(n1), int(n2))
    if k not in _SPLITS:
        _SPLITS[k] = _splits(*k)
    return _SPLITS[k]


class SeedComparison:
    """Exact permutation inference on per-seed values (D6-109): a = CAM's per-seed means, b = X's (each the mean over
    the shared worlds). The statistic is the difference of the group means over every split of the pooled seeds."""

    def __init__(self, a, b, tol: float = TIE_TOL):
        self.a = np.asarray(a, np.float64)
        self.b = np.asarray(b, np.float64)
        self.n1, self.n2 = len(self.a), len(self.b)
        self.M = splits(self.n1, self.n2)
        self.tol = tol
        self.c1 = self.M[:, :self.n1].sum(1)                     # CAM seeds in group 1, per split
        self.k = self.c1 / self.n1 - (self.n1 - self.c1) / self.n2   # d T / d(-delta) per split

    def stats(self, delta: float = 0.0) -> tuple:
        """(T over every split, observed T) for CAM's values shifted by -delta (H0: Delta = delta)."""
        z = np.concatenate([self.a - delta, self.b])
        g1 = self.M @ z / self.n1
        g2 = (1 - self.M) @ z / self.n2
        T = g1 - g2
        return T, float(np.mean(self.a - delta) - np.mean(self.b))

    def p_two(self, delta: float = 0.0) -> float:
        """Exact two-sided p: the share of all splits with |T| >= |T_obs| (ties within 1e-12 counted)."""
        T, t = self.stats(delta)
        return float(np.mean(np.abs(T) >= abs(t) - self.tol))

    def p_le(self, c) -> float:
        """One-sided p of H0: Delta <= c (vs Delta > c), on the shifted data: share of splits with T >= T_obs."""
        T, t = self.stats(c)
        return float(np.mean(T >= t - self.tol))

    def p_ge(self, c) -> float:
        """One-sided p of H0: Delta >= c (vs Delta < c): share of splits with T <= T_obs."""
        T, t = self.stats(c)
        return float(np.mean(T <= t + self.tol))

    def ci(self, lo, hi) -> list:
        """The permutation-INVERTED interval {delta : p_two(delta) >= alpha}, alpha = 1 - (hi - lo) / 100 (its hull;
        +-inf when it is unbounded). D6-109: used ONLY as the agreement condition, never reported as a CI."""
        alpha = 1.0 - (hi - lo) / 100.0
        T0, t0 = self.stats(0.0)
        cand = []
        with np.errstate(divide="ignore", invalid="ignore"):
            for sgn in (1.0, -1.0):          # T_pi(d) = T0 - d k  vs  sgn * (t0 - d): d = (T0 - sgn t0) / (k - sgn)
                den = self.k - sgn
                d = np.where(np.abs(den) > 1e-12, (T0 - sgn * t0) / den, np.nan)
                cand.append(d[np.isfinite(d)])
        pts = np.unique(np.concatenate(cand + [np.asarray([t0])]))
        span = max(1.0, float(np.max(np.abs(pts)))) if pts.size else 1.0
        mids = (pts[1:] + pts[:-1]) / 2 if pts.size > 1 else np.zeros(0)
        probe = np.concatenate([pts, mids, [pts.min() - span, pts.max() + span] if pts.size else [0.0]])
        ok = np.asarray([self.p_two(float(d)) >= alpha for d in probe])
        acc = probe[ok]
        if acc.size == 0:
            return [float("nan"), float("nan")]
        lo_v = -np.inf if ok[-2] else float(acc.min())
        hi_v = np.inf if ok[-1] else float(acc.max())
        return [float(lo_v), float(hi_v)]

    def arm_ci(self, arm: str, lo, hi) -> list:
        raise NotImplementedError("the seed-level rule's floor uses detects() (sign-flip test), not an interval")

    def detects(self, arm: str, alpha: float = PR.ALPHA) -> dict:
        """D6-109 floor test: exact one-sided sign-flip test over the 2^S sign patterns of the arm's per-seed gains
        (H0: mean gain <= 0); passes iff p < alpha."""
        import itertools
        g = self.a if arm == "cam" else self.b
        S = len(g)
        signs = np.asarray(list(itertools.product((1.0, -1.0), repeat=S)))
        means = signs @ g / S
        p = float(np.mean(means >= float(np.mean(g)) - self.tol))
        return {"passes": bool(p < alpha), "sign_flip_p": p}


class SeedPermutation:
    """THE Phase 3 contrast inference (lead, D6-109): exact two-sided permutation test over all C(2S, S) splits of
    the per-seed values (S-generic; S = 6 per arm registered: 924 splits), a permutation TOST of shifted data, the
    permutation-inverted interval as the agreement condition only, and the sign-flip floor test."""
    rule = "d6-109"
    name = "seed-permutation/v1 (D6-109: exact permutation over seeds; sign-flip floor)"

    def compare(self, cam_m, x_m, stream: str | None = None) -> SeedComparison:
        a = np.nanmean(np.asarray(cam_m, np.float64), axis=1)
        b = np.nanmean(np.asarray(x_m, np.float64), axis=1)
        return SeedComparison(a, b)


DEFAULT_RULE = "d6-109"


def _spread(v) -> dict:
    v = np.asarray(v, np.float64)
    return {"per_seed": v.tolist(), "min": float(v.min()), "max": float(v.max()),
            "range": float(v.max() - v.min()), "sd": float(v.std(ddof=1)) if v.size > 1 else 0.0}


def contrast_one(cam: dict, x: dict, stream: str, n_boot: int, m_star: float, lam, margin=PR.MARGIN,
                 inference=None, rule: str | None = None) -> dict:
    """One (type, X) contrast. Rule "d6-109" (default; lead D6-109): seed-level permutation inference, no seed rule,
    agreement interval, sign-flip floor. Rule "r2": the draft revision-2 method (hierarchical bootstrap, CI95 side,
    4-of-5 seed rule, CI floor), kept for the cross-test with WS-STAT's v1 fixtures."""
    rule = rule or getattr(inference, "rule", None) or DEFAULT_RULE
    inf = inference or (SeedPermutation() if rule == "d6-109" else HierarchicalBootstrap(n_boot))
    qc, qx = arm_quantities(cam, lam), arm_quantities(x, lam)
    K = len(lam)
    iA = inf.compare(qc["A"], qx["A"], stream)
    ik = [inf.compare(qc["gain"][k], qx["gain"][k], stream) for k in range(K)]

    def tost(i):
        return max(i.p_le(-margin), i.p_ge(margin))
    out = {"rule": rule, "inference": getattr(inf, "name", type(inf).__name__),
           "delta": qc["A_hat"] - qx["A_hat"],
           "delta_k": [qc["G_hat"][k] - qx["G_hat"][k] for k in range(K)],
           "p_two": iA.p_two(), "p_tost": [tost(iA)] + [tost(i) for i in ik]}
    if rule == "r2":
        out.update(delta_ci95=iA.ci(2.5, 97.5), delta_ci90=iA.ci(5, 95),
                   delta_k_ci95=[i.ci(2.5, 97.5) for i in ik], delta_k_ci90=[i.ci(5, 95) for i in ik])
    else:
        out["agreement_interval"] = iA.ci(2.5, 97.5)
        out["agreement_note"] = ("permutation-inverted interval: the agreement condition only, never a 95% CI for "
                                 "delta (D6-109)")
    out["p_nd"] = max(out["p_tost"])
    learns = {}
    for name, q in (("cam", qc), ("x", qx)):
        tests = [i.detects(name) for i in ik]
        learns[name] = {"G_hat": q["G_hat"], "tests": tests,
                        "G_ci95_lo": [t.get("ci95_lo") for t in tests],
                        "learns_detectably": any(tests[k]["passes"] and q["G_hat"][k] >= m_star for k in range(K))}
    out["floor"] = {"m_star": m_star, "arms": learns,
                    "at_floor": not (learns["cam"]["learns_detectably"] or learns["x"]["learns_detectably"])}
    S_c, S_x = len(qc["seed_A"]), len(qx["seed_A"])
    out["seed_rule"] = {"applies": rule == "r2",
                        "cam_seeds_above_x": int(sum(v > qx["A_hat"] for v in qc["seed_A"])),
                        "x_seeds_above_cam": int(sum(v > qc["A_hat"] for v in qx["seed_A"])),
                        "required_cam": seed_rule(S_c), "required_x": seed_rule(S_x),
                        "cam_seed_A": qc["seed_A"], "x_seed_A": qx["seed_A"]}
    out["per_seed"] = {"cam": {"auc": _spread(qc["seed_A"]),
                               "gain_k": [_spread(np.nanmean(g, axis=1)) for g in qc["gain"]]},
                       "x": {"auc": _spread(qx["seed_A"]),
                             "gain_k": [_spread(np.nanmean(g, axis=1)) for g in qx["gain"]]}}
    sec = {"level_contrast": [float(np.nanmean(cam["y"][k]) - np.nanmean(x["y"][k])) for k in range(K)],
           "linear_axis_auc_delta": float(math.fsum(w * g for w, g in zip(linear_weights(), qc["G_hat"]))
                                          - math.fsum(w * g for w, g in zip(linear_weights(), qx["G_hat"])))
           if K == len(PR.CLAIM_GRID) else None}
    if rule == "r2":
        sec["level_contrast_ci95"] = [inf.compare(cam["y"][k], x["y"][k], stream).ci(2.5, 97.5) for k in range(K)]
    out["secondary"] = sec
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
    """Draft 1.4.4 row by row (D6-109: the agreement interval replaces the CI95 side and the seed rule is dropped). `faster` / `slower` / `nd` are the directional and equivalence conditions without the
    floor (the floor overrides them in the verdict). CI comparisons are strict (no tolerance)."""
    sr = c["seed_rule"]
    lo, hi = c["agreement_interval"] if "agreement_interval" in c else c["delta_ci95"]
    seeds_f = (not sr.get("applies", True)) or sr["cam_seeds_above_x"] >= sr["required_cam"]
    seeds_s = (not sr.get("applies", True)) or sr["x_seeds_above_cam"] >= sr["required_x"]
    faster = bool(p_two_adj < alpha and lo > 0 and seeds_f)
    slower = bool(p_two_adj < alpha and hi < 0 and seeds_s)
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


def seed_record(c: dict, verdict_text: str) -> dict:
    """What a verdict claims and the raw per-seed values to read it beside (lead D6-111 R1; replaces D6-110's shape
    label): `claim_type` (protocol.CLAIM_TYPE: FASTER / SLOWER are distributional, direction by the mean difference)
    and `seed_auc_gain` = each arm's per-seed AUC gains (S values, seed order) with their SD (ddof 1) and range
    (max - min, with min and max), raw. Computed after the verdict; never read by the decision."""
    rec = {"claim_type": PR.CLAIM_TYPE[verdict_text],
           "seed_auc_gain": {a: {k: c["per_seed"][a]["auc"][k] for k in ("per_seed", "sd", "range", "min", "max")}
                             for a in ("cam", "x")}}
    if verdict_text.startswith(("FASTER", "SLOWER")):
        rec["directional_claim"] = PR.DIRECTIONAL_CLAIM
    c.update(rec)
    return rec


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


def excess_over_random(t: dict) -> np.ndarray:
    """g'[s, k] = fsum_w (y[s, w, k] - y_random[s, w]) / W (draft 1.5): the arm's excess over random on the same worlds,
    random's seeds paired by position; worlds with a missing value are left out of that seed's mean."""
    y, yr = np.asarray(t["y"], np.float64), np.asarray(t["yr"], np.float64)        # [K, S, W], [S, W]
    K, S = y.shape[0], y.shape[1]
    out = np.full((S, K), np.nan)
    for s in range(S):
        for k in range(K):
            d = y[k, s] - yr[s]
            d = d[np.isfinite(d)]
            if d.size:
                out[s, k] = math.fsum(d.tolist()) / d.size
    return out


def tau_contrast(cam: dict, x: dict, m_star: float, grid, b_common) -> dict:
    """Draft 1.5 (key secondary, DESCRIPTIVE): tau per arm from e[a, k] = mean_s g'[a, s, k] and per seed from
    g'[a, s, .]; L = log10 min(tau, B_common); rho = L[CAM] - L[X] with both arms' per-seed tau; NOT ESTIMABLE when
    both arms are censored. No inferential verdict: revision 2's bootstrap verdict on rho is withdrawn (D6-108;
    D6-111 R4)."""
    if not np.array_equal(cam["yr"], x["yr"], equal_nan=True):
        raise ValueError("the random tables of the two arms differ (seeds or worlds differ)")
    arms = {}
    for name, t in (("cam", cam), ("x", x)):
        g = excess_over_random(t)                                          # [S, K]
        e = np.array([math.fsum(g[:, k].tolist()) / g.shape[0] for k in range(g.shape[1])])
        L, cens = tau_log10(e, grid, m_star, b_common)
        Ls, cs = tau_log10(g, grid, m_star, b_common)
        arms[name] = {"excess": e.tolist(), "L": float(L), "tau": float(10 ** L), "censored": bool(cens),
                      "per_seed": {"excess": g.tolist(), "L": Ls.tolist(), "tau": (10 ** Ls).tolist(),
                                   "censored": cs.tolist()}}
    both = arms["cam"]["censored"] and arms["x"]["censored"]
    return {"descriptive": True, "inference": "none (draft 1.5: no inferential verdict)", "m_star": float(m_star),
            "b_common": float(b_common), "cam": arms["cam"], "x": arms["x"],
            "rho": None if both else arms["cam"]["L"] - arms["x"]["L"],
            "status": "NOT ESTIMABLE" if both else "estimable"}


# ------------------------------------------------------------------------------------------------ the analysis
def analyse(tabdir, experiment_id: str, grid=PR.CLAIM_GRID, types=PR.TYPES, seeds=PR.PRIMARY_SEEDS,
            n_boot: int = R2_BOOTSTRAP, m_star=None, competitors=PR.COMPETITORS,
            inference=None, rule: str | None = None, label: bool = True) -> dict:
    """Every (type, X) contrast of the analysis scope (`types` x `competitors`), Holm within each family over its
    DECLARED members in scope: a member whose tables are missing or INCOMPLETE (draft 6.4: a contrast needs every
    declared seed of both arms) enters its family's Holm with p = protocol.HOLM_MISSING = 1 for both p_two and
    p_ND (D6-111 R6), so a missing member never shrinks the family. `label` adds `claim_type` and the raw per-seed
    AUC gains (seed_record; D6-111 R1) to each answered contrast."""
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
            why = None
            if cam.get("descriptive_only") or x.get("descriptive_only"):
                why = "an arm has an INCOMPLETE run: scored descriptively only (lead D6-111)"
            elif cam["seeds"] != list(seeds) or x["seeds"] != list(seeds):
                why = "a contrast needs every declared seed of both arms (draft 6.4)"
            if why:
                res[(t, X)] = {"status": "INCOMPLETE", "verdict": "INCOMPLETE",
                               "claim_type": PR.CLAIM_TYPE["INCOMPLETE"], "reason": why,
                               "seeds": {a: v.get("seeds", v.get("seeds_by_checkpoint")) for a, v in
                                         (("cam", cam), ("x", x))} | {"declared": list(seeds)}}
                continue
            st = PR.contrast_stream(experiment_id, t, X)
            ms = PR.m_star(t, m_star)
            c = contrast_one(cam, x, st, n_boot, ms, lam, inference=inference, rule=rule)
            c["tau"] = tau_contrast(cam, x, ms, grid, b_common)
            c["stream"] = st
            res[(t, X)] = c
    fams = {}
    for fname, fam in PR.FAMILIES.items():
        declared = [(t, X) for t in fam["types"] if t in types for X in fam["competitors"] if X in competitors]
        answered = [k for k in declared if k in res and "delta" in res[k]]
        absent = [k for k in declared if k not in answered]
        h2 = holm({f"{t}|{X}": (res[(t, X)]["p_two"] if (t, X) in answered else PR.HOLM_MISSING)
                   for t, X in declared}, PR.ALPHA) if declared else {}
        hn = holm({f"{t}|{X}": (res[(t, X)]["p_nd"] if (t, X) in answered else PR.HOLM_MISSING)
                   for t, X in declared}, PR.ALPHA) if declared else {}
        for t, X in declared:
            if (t, X) in res:
                res[(t, X)]["family"] = fname
                res[(t, X)]["confirmatory"] = fam["confirmatory"]
        for t, X in answered:
            c = res[(t, X)]
            c["p_two_holm"], c["p_nd_holm"] = h2[f"{t}|{X}"][0], hn[f"{t}|{X}"][0]
            c["verdict"] = verdict(c, c["p_two_holm"], c["p_nd_holm"])
            if label and c["rule"] != "r2":             # D6-111: claim type + raw per-seed values (final rule only)
                seed_record(c, c["verdict"])
            if not fam["confirmatory"]:
                c["label"] = ("reported, objective-limited, not confirmatory: CAM-baseline has no declared drive "
                              "toward this type under the intake signal")
        fams[fname] = {"members": [f"{t}|{X}" for t, X in declared],
                       "answered": [f"{t}|{X}" for t, X in answered],
                       "missing_or_incomplete": [f"{t}|{X}" for t, X in absent],
                       "holm_missing_member_p": PR.HOLM_MISSING, "holm_p_two": h2, "holm_p_nd": hn}
    out = {"schema": "crucible6/phase3-contrast/v2", "experiment_id": experiment_id, "lambda": list(lam),
           "grid": list(grid), "m_star": m_star, "families": fams, "rule": rule or getattr(inference, "rule", None)
           or DEFAULT_RULE, "holm_missing_member_p": PR.HOLM_MISSING, "tau": PR.TAU,
           "contrasts": {f"{t}|{X}": v for (t, X), v in res.items()}, "missing": missing}
    if out["rule"] == "r2":
        out["bootstrap"] = n_boot
    return out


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
CANONICAL_FIELDS = ("rule", "delta", "delta_ci95", "delta_ci90", "agreement_interval", "delta_k", "delta_k_ci95",
                    "delta_k_ci90", "p_two", "p_tost", "p_nd", "p_two_holm", "p_nd_holm", "verdict")


def canonical(contrast: dict) -> dict:
    """One contrast's numbers and verdict in the flat form compared with another implementation."""
    c = contrast
    out = {k: c[k] for k in CANONICAL_FIELDS if k in c}
    out["at_floor"] = c["floor"]["at_floor"]
    out["learns_detectably"] = {a: c["floor"]["arms"][a]["learns_detectably"] for a in ("cam", "x")}
    out["G_hat"] = {a: c["floor"]["arms"][a]["G_hat"] for a in ("cam", "x")}
    out["G_ci95_lo"] = {a: c["floor"]["arms"][a]["G_ci95_lo"] for a in ("cam", "x")}
    out["floor_tests"] = {a: c["floor"]["arms"][a]["tests"] for a in ("cam", "x")}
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
        res[key] = contrast_one(arms["cam"], arms["x"], case["stream"], int(fx["n_boot"]), float(fx["m_star"]), lam,
                                rule=fx.get("rule"))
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


def evaluate_family(y: dict, m_star, *, resamples: int = R2_BOOTSTRAP, suffix: str = "", alpha: float = PR.ALPHA,
                    experiment_id: str = PR.EXPERIMENT_ID, lam=None, inference=None, rule: str | None = None,
                    label: bool = True, declared=None) -> dict:
    """The cross-test API agreed through the lead (2026-12-09), on THIS transcription: y = {type: {arm: [S, W, 1 + K]
    caused rates (the initial weights, then the claim checkpoints ascending)}}, arm "cam" plus competitors; every
    (type, competitor) pair of y is ONE Holm family (the caller passes F1 or F2); m_star a float or {type: float}.
    Returns {"<type>/cam-vs-<X>": record} with the shared record fields (estimates, CIs, p-values, the floor, the
    conditions and the verdict code). `declared` (optional): the family's declared member keys; a declared member
    that y does not answer is INCOMPLETE and enters the Holm adjustment with p = 1 (protocol.HOLM_MISSING; D6-111
    R6). Without it the family is the pairs of y (WS-STAT's API)."""
    from crucible6.evalx.l1a2 import holm
    lam = PR.LAMBDA if lam is None else tuple(lam)        # default: the exact trapezoid weights (this reading)
    raw = {}
    for t in sorted(y):
        def tab(a):
            arr = np.asarray(y[t][a], np.float64)
            return {"y": np.moveaxis(arr[..., 1:], -1, 0), "y0": arr[..., 0], "yr": arr[..., 0]}
        cam = tab("cam")
        ms = PR.m_star(t, m_star)
        for X in sorted(a for a in y[t] if a != "cam"):
            raw[f"{t}/cam-vs-{X}"] = contrast_one(cam, tab(X), PR.contrast_stream(experiment_id, t, X) + suffix,
                                                  int(resamples), ms, lam, inference=inference, rule=rule)
    keys = list(raw) + [k for k in (declared or ()) if k not in raw]
    h2 = holm({k: raw[k]["p_two"] if k in raw else PR.HOLM_MISSING for k in keys}, alpha)
    hn = holm({k: raw[k]["p_nd"] if k in raw else PR.HOLM_MISSING for k in keys}, alpha)
    out = {k: {"verdict": "INCOMPLETE", "claim_type": PR.CLAIM_TYPE["INCOMPLETE"], "holm_input_p": PR.HOLM_MISSING}
           for k in keys if k not in raw}
    for k, c in raw.items():
        d = decision(c, h2[k][0], hn[k][0], alpha)
        side = c["agreement_interval"] if "agreement_interval" in c else c["delta_ci95"]
        r = {"auc:est": c["delta"], "auc:p_tost": c["p_tost"][0],
             **({"agreement_lo": side[0], "agreement_hi": side[1]} if "agreement_interval" in c else
                {"ci95_lo": side[0], "ci95_hi": side[1]}),
             "p_two": c["p_two"], "p_nd": c["p_nd"], "p_two_holm": h2[k][0],
             "p_nd_holm": hn[k][0], "floor": c["floor"]["at_floor"],
             "learns_cam": c["floor"]["arms"]["cam"]["learns_detectably"],
             "learns_x": c["floor"]["arms"]["x"]["learns_detectably"],
             "seeds_cam_above": c["seed_rule"]["cam_seeds_above_x"],
             "seeds_x_above": c["seed_rule"]["x_seeds_above_cam"],
             "directional_pass": d["faster"] or d["slower"], "nd_pass": d["nd"], "verdict": VERDICT_CODE[d["verdict"]]}
        for i in range(len(lam)):
            r.update({f"k{i + 1}:est": c["delta_k"][i], f"k{i + 1}:p_tost": c["p_tost"][i + 1],
                      f"k{i + 1}:cam_g": c["floor"]["arms"]["cam"]["G_hat"][i],
                      **({f"k{i + 1}:cam_lo": c["floor"]["arms"]["cam"]["G_ci95_lo"][i],
                          f"k{i + 1}:x_lo": c["floor"]["arms"]["x"]["G_ci95_lo"][i]} if c["rule"] == "r2" else
                         {f"k{i + 1}:cam_signflip_p": c["floor"]["arms"]["cam"]["tests"][i]["sign_flip_p"],
                          f"k{i + 1}:x_signflip_p": c["floor"]["arms"]["x"]["tests"][i]["sign_flip_p"]}),
                      f"k{i + 1}:x_g": c["floor"]["arms"]["x"]["G_hat"][i]})
        if c["rule"] != "r2":
            r["per_seed"] = c["per_seed"]
        if label and c["rule"] != "r2":             # D6-111 R1: the claim type and the raw per-seed AUC gains
            r.update(seed_record(c, d["verdict"]))
        out[k] = r
    return out
