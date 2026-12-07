"""Scoring and calibration of claims (INTERFACE_CONTRACTS_v4 6.4, 6.5; ruling N6 defaults).

* per case: hit = lo <= obs <= hi; the claim's probability p_c = clip(p / 1024, 1/1024, 1023/1024);
* log score S = mean(log2 p_c if hit else log2(1 - p_c));
* baseline b = hit frequency of the same event on unconditioned cases (pre dropped), clipped the same way; S_b = the
  log score of predicting b on the claim's own cases; skill = S - S_b (per-case differences d_i, so a bootstrap CI and
  a sign-flip p-value come from the same cases);
* calibration: exact two-sided binomial test of the hit count against p_c (alpha 0.01 by default);
* per learner: reliability table (claims binned by p in eighths), expected calibration error, Brier score; and
  Benjamini-Hochberg (q 0.05) over the sign-flip p-values of the SUPPORTED claims' skill.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

LOW, HIGH = 1.0 / 1024.0, 1023.0 / 1024.0


@dataclass(frozen=True)
class Thresholds:
    """Contract defaults (N6). An experiment may only tighten them (``tightened_from_defaults`` checks)."""
    n_min: int = 32
    N: int = 256
    invariant_b: float = 1.0 - 2.0 ** -10
    trivial_b: float = 1.0 - 2.0 ** -6
    alpha: float = 0.01
    q: float = 0.05
    ci_level: float = 0.95
    n_boot: int = 2000
    n_perm: int = 4000
    unfalsifiable_samples: int = 4096
    attempts_factor: int = 10
    n_min_natural: int = 64              # C6-SCI-2: minimum natural (and shifted) cases for a natural verdict
    natural_attempts: int | None = None  # None: the whole natural bank is searched (adaptive budget)
    filter_min: int = 16                 # collided (author-seen) cases needed before the filter audit is applied

    def tightened_from_defaults(self) -> list[str]:
        """Fields that LOOSEN the contract defaults (must be empty for a registration)."""
        d = Thresholds()
        bad = []
        if self.n_min < d.n_min:
            bad.append("n_min")
        if self.N < d.N:
            bad.append("N")
        if self.invariant_b < d.invariant_b:
            bad.append("invariant_b")
        if self.trivial_b < d.trivial_b:
            bad.append("trivial_b")
        if self.alpha > d.alpha:
            bad.append("alpha")
        if self.q > d.q:
            bad.append("q")
        if self.n_min_natural < d.n_min_natural:
            bad.append("n_min_natural")
        return bad


def clip_p(p: float) -> float:
    return min(max(float(p), LOW), HIGH)


def case_scores(hits: np.ndarray, p: float) -> np.ndarray:
    pc = clip_p(p)
    return np.where(np.asarray(hits, bool), math.log2(pc), math.log2(1.0 - pc))


def binom_two_sided(k: int, n: int, p: float) -> float:
    """Exact two-sided binomial p-value: P(X with pmf <= pmf(k)) under Binomial(n, p)."""
    if n == 0:
        return 1.0
    lp = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * math.log(p) +
          (n - i) * math.log1p(-p) for i in range(n + 1)]
    ref = lp[k]
    tot = sum(math.exp(v) for v in lp if v <= ref + 1e-9)
    return float(min(1.0, tot))


def sign_flip_p_greater(d: np.ndarray, n_perm: int, seed: int) -> float:
    """One-sided sign-flip p-value for mean(d) > 0 (exact for n <= 14)."""
    d = np.asarray(d, np.float64)
    n = len(d)
    if n == 0:
        return 1.0
    obs = d.mean()
    if n <= 14:
        signs = np.array([[1.0 if (k >> i) & 1 else -1.0 for i in range(n)] for k in range(2 ** n)])
        return float(((signs * d).mean(axis=1) >= obs - 1e-12).mean())
    g = np.random.default_rng(seed)
    s = g.choice([-1.0, 1.0], size=(n_perm, n))
    return float(((s * d).mean(axis=1) >= obs - 1e-12).sum() + 1) / (n_perm + 1)


def score_claim(hits, p: int, b: float, th: Thresholds, seed: int, b_per_case=None) -> dict:
    """Skill, its bootstrap CI and sign-flip p, and the calibration test, on one set of test cases.
    ``b_per_case`` (optional) gives each case its own source baseline (mixed sources)."""
    hits = np.asarray(hits, bool)
    n = int(len(hits))
    pc = clip_p(p / 1024.0)
    bb = np.full(n, clip_p(b)) if b_per_case is None else np.array([clip_p(x) for x in b_per_case])
    s = case_scores(hits, p / 1024.0)
    sb = np.where(hits, np.log2(bb), np.log2(1.0 - bb))
    d = s - sb
    g = np.random.default_rng(seed)
    if n:
        idx = g.integers(0, n, size=(th.n_boot, n))
        boots = d[idx].mean(axis=1)
        q = 100 * (1 - th.ci_level) / 2
        lo_ci, hi_ci = (float(v) for v in np.percentile(boots, [q, 100 - q]))
    else:
        lo_ci = hi_ci = float("nan")
    k = int(hits.sum())
    p_cal = binom_two_sided(k, n, pc)
    return {"n": n, "hits": k, "hit_rate": (k / n) if n else None, "p_claimed": pc, "S": float(s.mean()) if n else None,
            "S_b": float(sb.mean()) if n else None, "skill": float(d.mean()) if n else None,
            "skill_ci": [lo_ci, hi_ci], "skill_p_signflip": sign_flip_p_greater(d, th.n_perm, seed + 1),
            "calibration_p": p_cal, "calibration_rejects": bool(p_cal < th.alpha),
            "hits_below_p": bool(n and k < n * pc)}


def fisher_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher test of the 2x2 table [[a, b], [c, d]] (sum of tables no more probable)."""
    n1, n2, k = a + b, c + d, a + c
    lo, hi = max(0, k - n2), min(k, n1)

    def lp(x):
        return (math.lgamma(n1 + 1) - math.lgamma(x + 1) - math.lgamma(n1 - x + 1) + math.lgamma(n2 + 1) -
                math.lgamma(k - x + 1) - math.lgamma(n2 - k + x + 1) - math.lgamma(n1 + n2 + 1) +
                math.lgamma(k + 1) + math.lgamma(n1 + n2 - k + 1))
    ref = lp(a)
    return float(min(1.0, sum(math.exp(lp(x)) for x in range(lo, hi + 1) if lp(x) <= ref + 1e-9)))


def benjamini_hochberg(pvals: dict, q: float) -> dict:
    """{name: survives} for a family of p-values at FDR q (step-up)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    k_max = 0
    for i, (_, p) in enumerate(items, 1):
        if p <= q * i / m:
            k_max = i
    keep = {name for name, _ in items[:k_max]}
    return {name: name in keep for name in pvals}


def reliability(claims: list) -> dict:
    """Per learner: claims = [(p in 1/1024 units, hits array)]. Bins by p in eighths: mean p vs hit rate; ECE (weighted
    by cases); Brier score over all cases."""
    bins = [{"n_claims": 0, "n_cases": 0, "sum_p": 0.0, "hits": 0} for _ in range(8)]
    sq, n_all = 0.0, 0
    for p, hits in claims:
        pc = clip_p(p / 1024.0)
        h = np.asarray(hits, bool)
        b = min(7, int(pc * 8))
        bins[b]["n_claims"] += 1
        bins[b]["n_cases"] += len(h)
        bins[b]["sum_p"] += pc * len(h)
        bins[b]["hits"] += int(h.sum())
        sq += float(((pc - h.astype(float)) ** 2).sum())
        n_all += len(h)
    table, ece = [], 0.0
    for i, bn in enumerate(bins):
        if bn["n_cases"]:
            mp, hr = bn["sum_p"] / bn["n_cases"], bn["hits"] / bn["n_cases"]
            ece += bn["n_cases"] / max(1, n_all) * abs(mp - hr)
            table.append({"bin": [i / 8, (i + 1) / 8], "claims": bn["n_claims"], "cases": bn["n_cases"],
                          "mean_p": mp, "hit_rate": hr})
    return {"table": table, "ece": ece if n_all else None, "brier": sq / n_all if n_all else None, "cases": n_all}


__all__ = ["Thresholds", "clip_p", "case_scores", "binom_two_sided", "fisher_two_sided", "sign_flip_p_greater",
           "score_claim",
           "benjamini_hochberg", "reliability"]
