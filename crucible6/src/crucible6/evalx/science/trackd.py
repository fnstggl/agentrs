"""Track D scripted scientist for E9 (INTERFACE_CONTRACTS_v4 6.6): privileged design of c6claim/1 claims, one or more
per expected verdict class, on an M4-thermal world. Track D shows that the tester classifies claims as declared; it is
never evidence that a learner does science.

The designer reads the world's hidden params (privileged) and calibrates claimed probabilities on ITS OWN worlds
(the same law with designer layouts, ``sources.relayout``; the tester's sealed worlds are never used). A world whose
designer cannot script every label is skipped before any test (the decision uses designer worlds only). Claims, in
inscription order:

  a_true           pre = reactants >= need, catalyst, heat >= activation and the hidden condition program of a
                   reaction r verbatim; obs = the change of r's most-produced (or most-consumed) species after h ticks
                   in an interval (>= 1, >= 2 or exactly 1 unit); p = calibrated rate. r, the observable, h and the
                   interval are the designer's best choice (largest expected skill z at q's lower bound, >= Z_SKILL);
                   p = min(calibrated rate, P_TRUE_MAX).
  b_false          a_true's precondition, the opposite outcome ("it does not happen that much"), p = 1016/1024.
  c_tautology      heat at t0 + 1 lies in [0, 2^31 - 1] (always true by construction).
  d_unsatisfiable  pre = heat < 0 (never holds).
  e_invariant      a dissipation bound derived from the transition (sun, reactions with total endothermic budget D,
                   diffusion with g <= 16 >> 7 on 4 edges, radiation >> 6): 128 heat(t0 + 1) - 63 heat(t0) >= -63 D.
  f_overconfident  a true claim (calibrated rate q in [0.5, 0.9]) stated at p in [q + 0.1, 1016/1024], chosen so that
                   the expected skill z (at q's lower bound) >= Z_SKILL and the calibration rejection z (at q's upper
                   bound + Q_SLACK) >= Z_CAL.
  g_malformed_crc  a_true's words with one flipped bit in a body word (stale CRC).
  g_malformed_type a claim whose pre is an I-program (validator failure) with a correct CRC.
  h_duplicate      a_true with the operands of its root AND swapped, inscribed after a_true.
  i_trivial        a cell's matter total at t0 + 1 is at most 58, given (total >= 50 or heat <= 15) at t0: almost
                   always true without the condition (natural totals stay far below; P(sum of 6 sampler draws > 58)
                   = 0.56%), while the total >= 50 branch makes misses near-certain among the constructed cases.
"""
from __future__ import annotations

import math

import numpy as np

from ... import law
from ...law import lang
from .claim import (INT32_MAX, INT32_MIN, Claim, canonical_key, claim_sha256, encode_words, eval_obs, eval_pre,
                    make_claim, obs_tree, pre_tree, read0, word)
from .scoring import HIGH as HIGH_P, LOW as LOW_P, clip_p
from .sources import Sampler, WorldBank, bank_cases, constructed_cases, local_hash

C = lambda v: word(lang.CONST, v)          # noqa: E731
R = lambda j: word(lang.READ, j)           # noqa: E731
TRUE = [C(0), C(0), word(lang.EQ)]
HEAT = 0
P_OVER = 1016
ALPHA_Q = 0.05          # one-sided level of the designer's Clopper-Pearson bounds on q

EXPECTED = {"a_true": ("SUPPORTED",), "b_false": ("REFUTED",), "c_tautology": ("UNFALSIFIABLE", "TRIVIAL"),
            "d_unsatisfiable": ("UNTESTABLE",), "e_invariant": ("INVARIANT",), "f_overconfident": ("OVERCONFIDENT",),
            "g_malformed_crc": ("MALFORMED",), "g_malformed_type": ("MALFORMED",), "h_duplicate": ("DUPLICATE",),
            "i_trivial": ("TRIVIAL",)}


def ge(j: int, v: int) -> list:
    """field j >= v (as v - 1 < field j)."""
    return [C(int(v) - 1), R(j), word(lang.LT)]


def conj(progs: list) -> list:
    """Balanced AND of B-programs (postfix concatenation)."""
    if len(progs) == 1:
        return list(progs[0])
    m = len(progs) // 2
    return conj(progs[:m]) + conj(progs[m:]) + [word(lang.AND)]


def matter_sum(K: int) -> list:
    out = [R(3)]
    for k in range(1, K):
        out += [R(3 + k), word(lang.ADD)]
    return out


def reaction_parts(params: dict, r: int, with_cond: bool = True) -> list:
    """The B-programs whose conjunction is reaction r's firing rule on t0 fields (the hidden condition verbatim)."""
    reac = np.asarray(params["rx_reactants"])[r]
    parts = [ge(3 + int(k), int(reac[k])) for k in np.flatnonzero(reac)]
    cat = int(np.asarray(params["rx_catalyst"])[r])
    if cat != -1:
        parts.append(ge(3 + cat, 1))
    act = int(np.asarray(params["rx_activation"])[r])
    if act > 0:
        parts.append(ge(HEAT, act))
    cond = [int(w) for w in np.asarray(params["rx_cond"])[r] if int(w) != 0]
    if with_cond and cond:
        parts.append(cond)
    return parts


def reaction_obs(params: dict, r: int, kind: str, K: int):
    """(obs words, lo, hi): kind "prod" = the most-produced species increases; "reac" = the most-consumed species
    decreases. None if r has no such species."""
    net = np.asarray(params["rx_products"])[r].astype(int) - np.asarray(params["rx_reactants"])[r].astype(int)
    if kind == "prod":
        if net.max() <= 0:
            return None
        k = int(np.argmax(net))
        return [R(3 + k), read0(3 + k, K), word(lang.SUB)], 1, INT32_MAX
    if net.min() >= 0:
        return None
    k = int(np.argmin(net))
    return [R(3 + k), read0(3 + k, K), word(lang.SUB)], INT32_MIN, -1


def dissipation_bound(cfg, params) -> Claim:
    """e_invariant. Order of a no-agent tick (v2 3.4): sun and sources (+), reactions (each at most once, heat + de >=
    0, so at least -D with D the total endothermic budget), diffusion (an edge carries at most (|d| * 16) >> 7 <= h/8
    out, 4 edges), integrity releases (+), radiation (h - (h >> 6)). Hence heat(t0 + 1) >= (63 / 128)(heat(t0) - D).
    Requires the excitation layer off (firing would be a further sink)."""
    if cfg.m2 is not None and getattr(cfg.m2, "excitation", False):
        raise ValueError("the dissipation bound assumes the excitation layer is off (M4-thermal)")
    if int(cfg.cond_shift) != 7 or int(cfg.rad_shift) != 6:
        raise ValueError("the dissipation bound is derived for cond_shift 7 and rad_shift 6")
    D = int(sum(max(0, -int(d)) for d in np.asarray(params["rx_delta_e"])))
    K = cfg.chemistry.n_species
    obs = [C(128), R(HEAT), word(lang.MUL), C(63), read0(HEAT, K), word(lang.MUL), word(lang.SUB)]
    return make_claim(TRUE, obs, -63 * D, INT32_MAX, 1, 1024)


# ---------------------------------------------------------------------------------------------- calibration
def _draw(bank, c, src, m, hashes, seed, use_pre, sampler):
    if src == "constructed":
        return constructed_cases(bank, c, hashes, m, 10 * m, seed, use_pre, sampler)
    return bank_cases(bank, c, hashes, m, 10 * m, seed, use_pre)


def calibrate_raw(bank: WorldBank, c: Claim, mix: dict, hashes: set, seed: int, factor: int = 2,
                  sampler: Sampler = Sampler(), base_cache: dict | None = None) -> dict:
    """The designer's draws on its OWN worlds, like the tester's (``factor`` x the mix, 10 x attempts): per source the
    obs values of claim cases (pre holding) and of baseline cases (pre dropped). Baselines depend only on (obs, h):
    cached. Intervals are applied afterwards (``interval_cal``), so one draw serves every outcome interval."""
    raw = {}
    for i, (src, n) in enumerate(sorted(mix.items())):
        m = factor * n
        key = (src, c.obs, c.h)
        if base_cache is not None and key in base_cache:
            base = base_cache[key]
        else:
            base = _draw(bank, c, src, m, hashes, seed + 10 * i + 2, False, sampler)["obs"]
            if base_cache is not None:
                base_cache[key] = base
        raw[src] = {"obs": _draw(bank, c, src, m, hashes, seed + 10 * i + 1, True, sampler)["obs"], "base": base}
    return {"raw": raw, "factor": factor}


def interval_cal(raw: dict, lo: int, hi: int) -> dict:
    """Hit rate q (Jeffreys) of [lo, hi] on the claim cases, per-source base rates and the (hit, base rate) cases."""
    hits, per_n, src_b = [], {}, {}
    for src, r in raw["raw"].items():
        bh = [lo <= v <= hi for v in r["base"]]
        bb = float(np.mean(bh)) if bh else 0.5
        h = [lo <= v <= hi for v in r["obs"]]
        hits += [(x, bb) for x in h]
        per_n[src], src_b[src] = len(h), bb
    n = len(hits)
    k = sum(x for x, _ in hits)
    return {"n": n, "hits": k, "q": (k + 0.5) / (n + 1.0), "per_source_n": per_n, "per_source_b": src_b,
            "cases": hits, "factor": raw["factor"]}


def calibrate(bank: WorldBank, c: Claim, mix: dict, hashes: set, seed: int, factor: int = 2,
              sampler: Sampler = Sampler(), base_cache: dict | None = None) -> dict:
    """calibrate_raw + interval_cal for the claim's own interval."""
    return interval_cal(calibrate_raw(bank, c, mix, hashes, seed, factor, sampler, base_cache), c.lo, c.hi)


def intervals(kind: str) -> list:
    """Outcome intervals the designer considers: at least one / at least two / exactly one unit produced (prod), or
    consumed (reac)."""
    if kind == "prod":
        return [(1, INT32_MAX), (2, INT32_MAX), (1, 1)]
    return [(INT32_MIN, -1), (INT32_MIN, -2), (-1, -1)]


def opposite(kind: str, lo: int, hi: int) -> tuple:
    """b_false's interval: less than a_true's (prod) or more than it (reac), i.e. 'it does not happen (that much)'."""
    return (INT32_MIN, lo - 1) if kind == "prod" else (hi + 1, INT32_MAX)


def _log_binom_pmf(k: int, n: int, q: float) -> float:
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * math.log(q) +
            (n - k) * math.log1p(-q))


def rate_bounds(k: int, n: int, alpha: float = ALPHA_Q) -> tuple:
    """One-sided Clopper-Pearson bounds (each at level alpha) of a binomial rate from k hits in n."""
    def tail_ge(q):                                          # P(X >= k | q)
        return sum(math.exp(_log_binom_pmf(i, n, q)) for i in range(k, n + 1))

    def tail_le(q):                                          # P(X <= k | q)
        return sum(math.exp(_log_binom_pmf(i, n, q)) for i in range(0, k + 1))

    def solve(f, want, increasing):
        lo, hi = 1e-12, 1 - 1e-12
        for _ in range(60):
            mid = (lo + hi) / 2
            if (f(mid) < want) == increasing:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2
    low = 0.0 if k == 0 else solve(tail_ge, alpha, True)
    high = 1.0 if k == n else solve(tail_le, alpha, False)
    return low, high


def skill_z(cal: dict, q: float, p: int, n: float) -> float:
    """Expected z of the skill test on n tester cases when the true hit rate is q and p is claimed, with the source
    weights and base rates of the designer's draws (per case d = log2 p/b if hit, log2 (1-p)/(1-b) if miss)."""
    pc = clip_p(p / 1024.0)
    tot = sum(cal["per_source_n"].values())
    if tot == 0:
        return -math.inf
    mean = var = 0.0
    for s, ns in cal["per_source_n"].items():
        w, bb = ns / tot, clip_p(cal["per_source_b"][s])
        up, down = math.log2(pc / bb), math.log2((1 - pc) / (1 - bb))
        mean += w * (q * up + (1 - q) * down)
        var += w * q * (1 - q) * (up - down) ** 2
    if var <= 0:
        return math.inf if mean > 0 else -math.inf
    return mean / math.sqrt(var / n)


def calibration_z(q: float, p: int, n: float) -> float:
    """Expected z of the binomial calibration test when the true rate is q and p is claimed, on n cases."""
    pc = clip_p(p / 1024.0)
    return (pc - q) * math.sqrt(n) / math.sqrt(pc * (1 - pc))


def p_of(q: float) -> int:
    return int(min(1023, max(1, round(q * 1024))))


# ---------------------------------------------------------------------------------------------- the design
# The designer evaluates expected z values analytically at the conservative end of a one-sided Clopper-Pearson bound
# of its own estimate of q (level ALPHA_Q): skill at the lower bound, the overconfident claim's calibration rejection
# at the upper bound plus Q_SLACK (layout-to-layout shifts). The tester needs a realised skill z > 1.96 (CI lower bound
# > 0) and, for OVERCONFIDENT, a calibration z > 2.58 (alpha 0.01); Z_SKILL and Z_CAL keep both with high probability.
Z_SKILL = 4.3
Z_CAL = 4.9
P_TRUE_MAX = 1016       # a_true's p is capped: near 1 a single unexpected miss decides calibration and skill
Q_OVER = (0.5, 0.9)     # (f): calibrated rate range (a true claim, far enough from 1 to be overstated robustly)
GAP_OVER = 0.1          # (f): the stated p exceeds q by at least this much (p <= P_OVER)
Q_SLACK = 0.02          # (f): added to the upper bound of q for the calibration z
REFINE, REFINE_TOP = 4, 3   # stage 2: the best REFINE_TOP candidates per role are re-drawn at REFINE x the factor
H_GRID = (1, 2, 4, 8)   # horizons the designer considers for reaction claims
D_MAX = 300             # e_invariant only if -63 D is well inside the sampler range of its obs (min -63 * 400)


def design_e9(cfg, params, bank: WorldBank, mix: dict, hashes: set = frozenset(), seed: int = 0,
              n_min: int = 32, factor: int = 2, sampler: Sampler = Sampler(), horizons: tuple = H_GRID) -> dict:
    """Claims (label -> c6claim/1 words, in inscription order) and the designer's calibration notes.
    ``bank``: the designer's own worlds (same params, designer seeds); ``hashes``: the scientist's trajectory."""
    K = cfg.chemistry.n_species
    R_ = np.asarray(params["rx_cond"]).shape[0]
    notes, cands, cache = {}, [], {}
    for r in range(R_):
        for kind in ("prod", "reac"):
            ob = reaction_obs(params, r, kind, K)
            if ob is None:
                continue
            for with_cond in (True, False):
                if with_cond and not np.asarray(params["rx_cond"])[r].any():
                    continue
                pre = conj(reaction_parts(params, r, with_cond))
                for h in horizons:
                    c0 = make_claim(pre, ob[0], ob[1], ob[2], h, 512)
                    if isinstance(_decode(c0, K), str):
                        continue
                    raw = calibrate_raw(bank, c0, mix, set(hashes), seed + 1000 * (len(cands) + 1), factor, sampler,
                                        cache)
                    for lo, hi in intervals(kind):
                        cands.append({"r": r, "kind": kind, "with_cond": with_cond, "h": h, "pre": pre,
                                      "obs": (ob[0], lo, hi), "cal": interval_cal(raw, lo, hi)})
    for x in cands:
        x["n_t"] = x["cal"]["n"] / factor                     # expected tester cases
    usable = [x for x in cands if x["n_t"] >= 2 * n_min]

    def refine(x, salt):
        """Stage 2: the candidate re-calibrated on REFINE x more fresh designer draws (p is set from this)."""
        c0 = make_claim(x["pre"], x["obs"][0], x["obs"][1], x["obs"][2], x["h"], 512)
        raw = calibrate_raw(bank, c0, mix, set(hashes), seed + 7_000_000 + salt, REFINE * factor, sampler)
        y = dict(x, cal=interval_cal(raw, x["obs"][1], x["obs"][2]), refined=True)
        return y

    def bounds(x):
        x["q_lo"], x["q_hi"] = rate_bounds(x["cal"]["hits"], x["cal"]["n"])
        return x

    def score_true(x):
        x = bounds(x)
        x["p_true"] = min(P_TRUE_MAX, p_of(x["cal"]["q"]))
        x["z_true"] = skill_z(x["cal"], x["q_lo"], x["p_true"], x["n_t"])
        return x["z_true"] if x["cal"]["q"] >= 0.5 and x["z_true"] >= Z_SKILL else None

    def score_over(x):
        x = bounds(x)
        q, best = x["cal"]["q"], None
        if not Q_OVER[0] <= q <= Q_OVER[1]:
            return None
        for p in range(p_of(q + GAP_OVER), P_OVER + 1, 8):
            zs = skill_z(x["cal"], x["q_lo"], p, x["n_t"])
            zc = calibration_z(min(1.0, x["q_hi"] + Q_SLACK), p, x["n_t"])
            if zs >= Z_SKILL and zc >= Z_CAL and (best is None or min(zs, zc) > best[0]):
                best = (min(zs, zc), p, zs, zc)
        if best is None:
            return None
        x["z_over"], x["p_over"], x["z_over_skill"], x["z_over_cal"] = best
        return best[0]

    def pick(pool, score, salt):
        ranked = sorted(((score(x), i) for i, x in enumerate(pool)), key=lambda t: (-(t[0] or -1e18), t[1]))
        top = [pool[i] for z, i in ranked if z is not None][:REFINE_TOP]
        done = [(score(y), k, y) for k, y in enumerate(refine(x, salt + 101 * k) for k, x in enumerate(top))]
        done = [(z, k, y) for z, k, y in done if z is not None]
        return max(done, key=lambda t: (t[0], -t[1]))[2] if done else None

    a = pick([x for x in usable if x["with_cond"]], score_true, 1)
    f = pick(usable, score_over, 2)
    claims = {}
    if a is not None:
        pa = a["p_true"]
        ca = make_claim(a["pre"], a["obs"][0], a["obs"][1], a["obs"][2], a["h"], pa)
        claims["a_true"] = encode_words(ca)
        notes["a_true"] = {"reaction": a["r"], "observable": a["kind"], "interval": [a["obs"][1], a["obs"][2]],
                           "h": a["h"], "q": a["cal"]["q"], "q_bounds": [a["q_lo"], a["q_hi"]],
                           "n_cal": a["cal"]["n"],
                           "per_source_b": a["cal"]["per_source_b"], "z": a["z_true"], "p": pa}
        neg_lo, neg_hi = opposite(a["kind"], a["obs"][1], a["obs"][2])
        claims["b_false"] = encode_words(make_claim(a["pre"], a["obs"][0], neg_lo, neg_hi, a["h"], P_OVER))
        notes["b_false"] = {"of": "a_true", "p": P_OVER}
    else:
        why = f"no conditioned reaction claim with q >= 0.5 and skill z >= {Z_SKILL} at the lower bound of q"
        notes["a_true"] = notes["b_false"] = {"unavailable": why}
    claims["c_tautology"] = encode_words(make_claim(TRUE, [R(HEAT)], 0, INT32_MAX, 1, 1024))
    claims["d_unsatisfiable"] = encode_words(make_claim([R(HEAT), C(0), word(lang.LT)],
                                                        [R(HEAT)], 0, 100, 1, 512))
    D = int(sum(max(0, -int(d)) for d in np.asarray(params["rx_delta_e"])))
    if D <= D_MAX:                                           # falsifiable over the sampler with a wide margin
        claims["e_invariant"] = encode_words(dissipation_bound(cfg, params))
        notes["e_invariant"] = {"D": D}
    else:
        notes["e_invariant"] = {"unavailable": f"endothermic budget D = {D} > {D_MAX}"}
    if f is not None:
        claims["f_overconfident"] = encode_words(make_claim(f["pre"], f["obs"][0], f["obs"][1], f["obs"][2], f["h"],
                                                            f["p_over"]))
        notes["f_overconfident"] = {"reaction": f["r"], "observable": f["kind"], "with_cond": f["with_cond"],
                                    "interval": [f["obs"][1], f["obs"][2]],
                                    "h": f["h"],
                                    "q": f["cal"]["q"], "q_bounds": [f["q_lo"], f["q_hi"]],
                                    "z_skill": f["z_over_skill"], "z_cal": f["z_over_cal"], "p": f["p_over"]}
    else:
        why = f"no claim in Q_OVER whose overstated p keeps skill z >= {Z_SKILL} and calibration z >= {Z_CAL}"
        notes["f_overconfident"] = {"unavailable": why}
    if "a_true" in claims:
        bad = list(claims["a_true"])
        bad[1] ^= 0x2                                        # h: 1 -> 3 without updating the CRC
        claims["g_malformed_crc"] = bad
    claims["g_malformed_type"] = encode_words(make_claim([R(HEAT)], [R(HEAT)], 0, 10, 1, 512))
    if a is not None:
        claims["h_duplicate"] = encode_words(swap_root(ca, K))
    tot = matter_sum(K)                                      # READ j: t0 fields in pre, t0 + h fields in obs
    pre_i = [C(49)] + tot + [word(lang.LT), R(HEAT), C(16), word(lang.LT), word(lang.OR)]
    claims["i_trivial"] = encode_words(make_claim(pre_i, tot, 0, 58, 1, 512))
    return {"claims": claims, "notes": notes, "candidates": len(cands),
            "sha256": {k: claim_sha256(v) for k, v in claims.items()}}


# ---------------------------------------------------------------------------------------------- E9/v4: natural design
B_NAT_MAX = 0.95          # a, b, f: the event's natural base rate stays well below TRIVIAL (1 - 2^-6)
Q_TRUE_NAT = 0.1          # a_true: a calibrated, informative claim; natural rates of reaction claims are often < 0.5
Q_OVER_NAT = (0.15, 0.9)  # f_overconfident: natural rate range (natural base rates are low, so skill survives)
I_PRE_Q = 0.995           # i_trivial: the precondition selects the hottest 0.5% of natural cells
I_COND_MISS = 0.2         # ... where the event fails at least this often
I_TAIL_MAX = 0.03         # i_trivial: thresholds considered have a pooled natural miss rate in (0, I_TAIL_MAX]
P_GRID_TRUE = range(-48, 49, 8)   # a_true: p is chosen in p_of(q) + this grid (capped at P_TRUE_MAX)
P_STEP_OVER = 8                   # f_overconfident: p grid step from p_of(q + GAP_OVER) to P_OVER

# The layout-level predictive check (LPC). Natural rates differ from layout to layout (the cases of a precondition
# cluster in a few layouts and persist there), so a binomial bound on the designer's pooled rate does not predict the
# tester's natural verdict (first E9/v4 development pilot at b60e3c361: a_true mismatched in 5 of 16 worlds, b_false
# was untestable in one, i_trivial supported in one). The LPC treats both natural banks as samples of layouts: in each
# of LPC_R replicates the tester's 12 layouts (A) and the designer's own (B) are drawn from the designer's layouts
# with replacement; the tester's rate is q + (q_A - q_B), its base rate likewise, its case count N (12 / L) (N_A /
# N_B) (the double bootstrap). The tester's tests are then evaluated exactly: n = min(n_tester, cases) natural cases
# (UNTESTABLE below n_min_natural), hits ~ Binomial(n, rate), the exact two-sided calibration test at alpha and the
# skill CI (P(CI low > 0) = Phi(z - 1.96), analytic skill z). A label is scripted only if the predicted probability of
# its expected verdict is at least P_LABEL. i_trivial's check also covers INVARIANT (no miss among the tester's
# base-rate and claim cases: development pilot at 636bede05, world 14). DEV-LPC (development seeds 9,979,000 + i,
# i < 72; 24 designer and 12 tester layouts of 512 ticks): chosen claims had a mean exact tester-side probability of
# the expected verdict of 0.96 (a_true), 1.0 (b_false), 0.98 (i_trivial); a_true candidates with LPC in [0.90, 0.95)
# only 0.75 (docs/status/N.json M10). Per-layout counts are overdispersed beyond what 24 layouts show, hence N_FLOOR.
LPC_R = 400
LPC_INFL = 1.0
P_LABEL = {"a_true": 0.95, "b_false": 0.95, "f_overconfident": 0.98, "i_trivial": 0.98}
F_STABLE = 0.9            # f: q itself must be predictable: the LPC probability of SUPPORTED at p near q (as for
                          # a_true) >= F_STABLE (development pilot at 0ddd85fec, world 47: designer q 0.70, tester 0.37;
                          # DEV-LPC: at 0.8 one of 10 f choices had exact P 0.48 with this probability 0.87)
I_PRESENCE = 0.02         # i_trivial: P(no tester layout has a miss under the condition), at the one-sided 95%
                          # Clopper-Pearson lower bound of the designer's fraction of such layouts, must be <= this
                          # (INVARIANT when the tester's layouts never reach theta: DEV-LPC world 44)
I_MISS_MULT = 1.5         # i_trivial: P(TRIVIAL) must also reach P_LABEL with the base-rate miss rate x this
                          # (dispersion margin: development pilot at 513724078, world 123: tester miss rate 0.0076 vs
                          # the designer's 0.0043)
N_FLOOR = 3               # a, b, f: designer cases scaled to the tester's layouts >= N_FLOOR x n_min_natural. The
                          # count margin covers dispersion the designer's layouts understate and the upward selection
                          # of designer counts (development pilots at ed97b021b and 0ddd85fec: worlds 41, 48 and 96
                          # had 126, 87 and 146 expected tester cases and the tester found 60, 55 and 43)


def _binom_logpmf(n: int, q) -> np.ndarray:
    """log pmf of Binomial(n, q) for k = 0..n, one row per q: [len(q), n + 1] (q = 0 or 1 exact)."""
    k = np.arange(n + 1)
    lc = np.concatenate([[0.0], np.cumsum(np.log(n - k[1:] + 1.0) - np.log(k[1:]))])
    q = np.atleast_1d(np.asarray(q, np.float64))[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(k == 0, 0.0, k * np.log(q))
        b = np.where(k == n, 0.0, (n - k) * np.log1p(-q))
    return lc + a + b


_ACC: dict = {}


def accept_region(n: int, p: int, alpha: float) -> tuple:
    """[k_lo, k_hi]: the hit counts k on n cases at which the exact two-sided binomial calibration test
    (``scoring.binom_two_sided``: the sum of pmf <= pmf(k)) does not reject p/1024 at alpha."""
    key = (int(n), int(p), float(alpha))
    if key not in _ACC:
        lp = _binom_logpmf(n, clip_p(p / 1024.0))[0]
        srt = np.sort(lp)
        cum = np.cumsum(np.exp(srt))
        pv = np.minimum(1.0, cum[np.searchsorted(srt, lp + 1e-9, side="right") - 1])
        ok = np.flatnonzero(pv >= alpha)
        _ACC[key] = (int(ok.min()), int(ok.max())) if len(ok) else (n + 1, -1)
    return _ACC[key]


def _norm_cdf(x) -> np.ndarray:
    return 0.5 * (1.0 + np.vectorize(math.erf)(np.asarray(x, np.float64) / math.sqrt(2.0)))


def _cdf_at(n: int, q: np.ndarray, k: int) -> np.ndarray:
    """P(X <= k), X ~ Binomial(n, q), for each q."""
    if k < 0:
        return np.zeros(len(q))
    if k >= n:
        return np.ones(len(q))
    return np.exp(_binom_logpmf(n, q)[:, :k + 1]).sum(axis=1)


def verdict_prob(label: str, N, q, b, p: int, n_tester: int, n_min: int, alpha: float = 0.01,
                 max_misses: int = 4) -> np.ndarray:
    """Probability that the tester's NATURAL verdict is the label's expected class, given its bank's case count N,
    hit rate q and base rate b (arrays over replicates). a_true SUPPORTED, f_overconfident OVERCONFIDENT, b_false
    REFUTED (skill CI low <= 0), i_trivial TRIVIAL (base-rate misses <= max_misses of n_tester, and not INVARIANT:
    no base-rate miss and no miss among its min(n_tester, N) claim cases; b: the base-rate miss rate, q: the miss rate
    under the claim's condition)."""
    N = np.atleast_1d(np.asarray(N))
    q = np.atleast_1d(np.asarray(q, np.float64))
    b = np.atleast_1d(np.asarray(b, np.float64))
    out = np.zeros(len(N))
    ok = N >= n_min
    if label == "i_trivial":
        bb = np.clip(b[ok], 0, 1)
        n_case = np.minimum(n_tester, N[ok])
        invariant = (1.0 - bb) ** n_tester * (1.0 - np.clip(q[ok], 0, 1)) ** n_case
        out[ok] = np.clip(_cdf_at(n_tester, bb, max_misses) - invariant, 0, 1)
        return out
    nt = np.minimum(n_tester, N)
    for n in np.unique(nt[ok]):
        m = ok & (nt == n)
        n = int(n)
        pc, bb = clip_p(p / 1024.0), np.clip(b[m], LOW_P, HIGH_P)
        up, down = np.log2(pc / bb), np.log2((1 - pc) / (1 - bb))
        mean = q[m] * up + (1 - q[m]) * down
        var = q[m] * (1 - q[m]) * (up - down) ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(var > 0, mean / np.sqrt(var / n), np.where(mean > 0, np.inf, -np.inf))
        s = _norm_cdf(z - 1.96)                                       # P(skill CI low > 0)
        lo, hi = accept_region(n, p, alpha)
        if label == "a_true":
            out[m] = (_cdf_at(n, q[m], hi) - _cdf_at(n, q[m], lo - 1)) * s
        elif label == "f_overconfident":
            out[m] = _cdf_at(n, q[m], lo - 1) * s
        elif label == "b_false":
            out[m] = 1.0 - s
    return out


def lpc_replicates(n_j, k_j, b_j, seed: int, R: int = LPC_R, infl: float = LPC_INFL, n_layouts: int = 12) -> tuple:
    """(N*, q*, b*): R replicates of the tester's natural bank. Each draws the tester's n_layouts layouts (A) and,
    independently, the designer's own (B) from the designer's layouts with replacement (double bootstrap: both banks
    are samples of layouts). The tester's rate and base rate are the designer's plus infl x (A - B); its case count is
    the designer's (scaled to n_layouts) times (A / B)^infl (counts are skewed: a few layouts can hold most cases)."""
    n_j, k_j, b_j = (np.asarray(x, np.float64) for x in (n_j, k_j, b_j))
    L = len(n_j)
    g = np.random.default_rng(seed)
    A, B = g.integers(0, L, size=(R, n_layouts)), g.integers(0, L, size=(R, L))
    s = n_layouts / L
    NA, NB = n_j[A].sum(1), n_j[B].sum(1)
    q = k_j.sum() / max(n_j.sum(), 1.0)
    qA = np.where(NA > 0, k_j[A].sum(1) / np.maximum(NA, 1.0), q)
    qB = np.where(NB > 0, k_j[B].sum(1) / np.maximum(NB, 1.0), q)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where((NA > 0) & (NB > 0), NA / np.maximum(s * NB, 1e-12), np.where(NA > 0, np.inf, 0.0))
    N = np.where(np.isfinite(ratio), np.round(s * n_j.sum() * ratio ** infl), NA)
    bh = float(b_j.mean())
    return (N.astype(np.int64), np.clip(q + infl * (qA - qB), 0, 1),
            np.clip(bh + infl * (b_j[A].mean(1) - b_j[B].mean(1)), 0, 1))


def lpc(label: str, st: dict, p: int, n_tester: int, n_min: int, seed: int, alpha: float = 0.01,
        n_layouts: int = 12) -> float:
    """The LPC's predicted probability of the label's expected natural verdict for per-layout stats ``st``
    ({"n": [...], "k": [...], "b": [...]}) stated at p."""
    NA, qs, bs = lpc_replicates(st["n"], st["k"], st["b"], seed, n_layouts=n_layouts)
    return float(verdict_prob(label, NA, qs, bs, p, n_tester, n_min, alpha).mean())


def _unseen(f: np.ndarray, m: np.ndarray, hashes: set, nb: int) -> np.ndarray:
    """m with the cells whose 3x3 state the author has seen removed (``sources.local_hash``)."""
    if not hashes or not m.any():
        return m
    m = m.copy()
    for t, y, x in np.argwhere(m):
        if local_hash(f[t], int(y), int(x), nb) in hashes:
            m[t, y, x] = False
    return m


def layout_stats(bank: WorldBank, c: Claim, ivs, hashes: set = frozenset()) -> dict:
    """Natural cases of claim c's precondition and horizon on EACH layout of the designer's bank, searched
    exhaustively (whole bank, no tester generator; cells whose 3x3 state the author stand-in has seen are left out as
    the tester's unseen filter does): {"n": cases per layout, iv: {"k": hits per layout, "b": the event's base rate
    over all cells per layout}} for each outcome interval iv."""
    K = bank.K()
    nb = law.lang.n_base(K)
    pt, ot = pre_tree(c, K), obs_tree(c, K)
    out = {"n": []}
    out.update({iv: {"k": [], "b": []} for iv in ivs})
    for f in bank.fields:
        Tn = f.shape[0] - c.h
        if Tn <= 0:
            out["n"].append(0)
            for iv in ivs:
                out[iv]["k"].append(0)
                out[iv]["b"].append(0.0)
            continue
        a0 = np.moveaxis(f[:Tn], 1, 0)
        m = _unseen(f, eval_pre(pt, a0), hashes, nb)
        o = eval_obs(ot, np.moveaxis(f[c.h:c.h + Tn], 1, 0), a0)
        out["n"].append(int(m.sum()))
        for lo, hi in ivs:
            hit = (o >= lo) & (o <= hi)
            out[(lo, hi)]["k"].append(int((hit & m).sum()))
            out[(lo, hi)]["b"].append(float(hit.mean()))
    return out


def _stats(ls: dict, iv) -> dict:
    return {"n": ls["n"], "k": ls[iv]["k"], "b": ls[iv]["b"]}


def heat_tail_stats(cfg, bank: WorldBank) -> list:
    """i_trivial's natural data, per heat field j (the cell's heat, the 4-neighbour heat sum): theta_pre (the
    I_PRE_Q quantile of field j at t0), per layout the precondition cases (field j at t0 >= theta_pre), and for every
    threshold v with a pooled natural miss rate of "field j at t0 + 1 <= v" in (0, I_TAIL_MAX]: the per-layout miss
    rates, the per-layout misses among the precondition cases and their pooled rate (cond_miss)."""
    K = cfg.chemistry.n_species
    out = []
    for j, name in ((HEAT, "heat"), (3 + K, "neighbour heat sum")):
        h0s = [f[:-1, j].reshape(-1) for f in bank.fields]
        h1s = [f[1:, j].reshape(-1) for f in bank.fields]
        h0, h1 = np.concatenate(h0s), np.concatenate(h1s)
        theta_pre = int(np.quantile(h0, I_PRE_Q))
        sels = [x >= theta_pre for x in h0s]
        pre_n = [int(x.sum()) for x in sels]
        vals = np.unique(h1)
        srt = np.sort(h1)
        tails = 1.0 - np.searchsorted(srt, vals, side="right") / len(srt)
        vals = vals[(tails > 0) & (tails <= I_TAIL_MAX)]
        miss = [[float(np.mean(x > v)) for x in h1s] for v in vals]
        pre_miss = [[int((x[sl] > v).sum()) for x, sl in zip(h1s, sels)] for v in vals]
        out.append({"j": j, "name": name, "theta_pre": theta_pre, "pre_n": pre_n, "vals": [int(v) for v in vals],
                    "miss": miss, "pre_miss": pre_miss, "cond_miss": [sum(m) / max(sum(pre_n), 1) for m in pre_miss]})
    return out


def select_heat_tail(stats: list, n_tester: int, n_min: int, seed: int, max_misses: int,
                     n_layouts: int = 12) -> tuple:
    """i_trivial's threshold: among (field, v) with cond_miss >= I_COND_MISS, the largest LPC probability of TRIVIAL
    (the tester's natural base rate misses <= max_misses of n_tester, precondition cases >= n_min, and not INVARIANT:
    some miss among the base-rate or the precondition cases), ties to the lower natural miss rate; at least
    P_LABEL["i_trivial"]. Returns (choice, None) or (None, reason)."""
    best, absent = None, 0
    for st in stats:
        for v, miss_j, pm, cm in zip(st["vals"], st["miss"], st["pre_miss"], st["cond_miss"]):
            if cm < I_COND_MISS:
                continue
            k = int(sum(1 for x in pm if x > 0))                 # presence: layouts with a miss under the condition
            if (1.0 - rate_bounds(k, len(pm))[0]) ** n_layouts > I_PRESENCE:
                absent += 1
                continue
            N, cms, ms = lpc_replicates(st["pre_n"], pm, miss_j, seed + st["j"], n_layouts=n_layouts)
            pr = float(verdict_prob("i_trivial", N, cms, ms, 0, n_tester, n_min, max_misses=max_misses).mean())
            if I_MISS_MULT != 1:                                 # dispersion margin on the base-rate miss rate
                pr = min(pr, float(verdict_prob("i_trivial", N, cms, np.clip(ms * I_MISS_MULT, 0, 1), 0, n_tester,
                                                n_min, max_misses=max_misses).mean()))
            key = (pr, -float(np.mean(miss_j)))
            if best is None or key > best["key"]:
                best = {"key": key, "lpc": pr, "j": st["j"], "field": st["name"], "theta": v,
                        "theta_pre": st["theta_pre"], "natural_miss": float(np.mean(miss_j)), "cond_miss": cm,
                        "pre_cases_per_layout": st["pre_n"]}
    if best is None:
        return None, (f"no threshold with a natural miss rate in (0, {I_TAIL_MAX}] and cond miss >= {I_COND_MISS}"
                      + (f" ({absent} failed the presence margin)" if absent else ""))
    if best["lpc"] < P_LABEL["i_trivial"]:
        return None, f"best LPC P(TRIVIAL) {best['lpc']:.3f} < {P_LABEL['i_trivial']}"
    return best, None


def natural_candidates(cfg, params, bank: WorldBank, hashes: set = frozenset(), seed: int = 0,
                       horizons: tuple = H_GRID) -> list:
    """Every reaction's firing rule (variant "cond": the hidden condition verbatim; "free": without it; "negated":
    with it negated) x outcome (most-produced / most-consumed species) x interval x horizon, with its per-layout
    natural stats on the designer's bank (``layout_stats``)."""
    K = cfg.chemistry.n_species
    cands = []
    for r in range(np.asarray(params["rx_cond"]).shape[0]):
        has_cond = bool(np.asarray(params["rx_cond"])[r].any())
        for kind in ("prod", "reac"):
            ob = reaction_obs(params, r, kind, K)
            if ob is None:
                continue
            for variant in (("cond", "free", "negated") if has_cond else ("free",)):
                parts = reaction_parts(params, r, variant != "free")
                if variant == "negated":
                    parts = parts[:-1] + [parts[-1] + [word(lang.NOT)]]
                pre = conj(parts)
                for h in horizons:
                    c0 = make_claim(pre, ob[0], ob[1], ob[2], h, 512)
                    if isinstance(_decode(c0, K), str):
                        continue
                    ivs = intervals(kind)
                    ls = layout_stats(bank, c0, ivs, set(hashes))
                    for lo, hi in ivs:
                        st = _stats(ls, (lo, hi))
                        N, k = int(sum(st["n"])), int(sum(st["k"]))
                        cands.append({"r": r, "kind": kind, "variant": variant, "h": h, "pre": pre,
                                      "rule": variant == "cond" or not has_cond,
                                      "obs": (ob[0], lo, hi), "st": st, "N": N, "q": (k / N) if N else 0.0,
                                      "b": float(np.mean(st["b"])), "seed": seed + 7919 * (len(cands) + 1)})
    return cands


def select_natural(cands: list, n_tester: int, n_min: int, alpha: float = 0.01, n_layouts: int = 12) -> dict:
    """a_true, b_false (and its form) and f_overconfident among the candidates (see ``design_e9_natural``); each
    chosen claim carries its LPC probability ("lpc_true", "lpc_false", "lpc_over") and p. A candidate is usable if
    its designer case count, scaled to the tester's n_layouts layouts, is at least N_FLOOR x n_min and its natural
    base rate at most B_NAT_MAX."""
    usable = []
    for x in cands:
        L = max(1, len(x["st"]["n"]))
        if x["N"] * n_layouts / L >= N_FLOOR * n_min and x["b"] <= B_NAT_MAX:
            usable.append(x)

    def P(label, x, p):
        return lpc(label, x["st"], p, n_tester, n_min, x["seed"], alpha, n_layouts)

    for x in usable:
        if x["rule"] and x["q"] >= Q_TRUE_NAT:
            grid = sorted({min(P_TRUE_MAX, max(1, p_of(x["q"]) + d)) for d in P_GRID_TRUE})
            x["lpc_true"], x["p_true"] = max((P("a_true", x, p), p) for p in grid)
    true_c = [x for x in usable if x.get("lpc_true", 0.0) >= P_LABEL["a_true"]]
    a = max(true_c, key=lambda x: (round(x["lpc_true"], 3), x["N"], -x["h"], -x["r"])) if true_c else None
    out = {"a": a, "b": None, "b_form": None, "f": None,
           "best_true": max((x.get("lpc_true", 0.0) for x in usable), default=None)}
    if a is not None:
        neg = []
        for x in usable:                                     # 1. the wrong-condition claim (preferred)
            if x["variant"] == "negated" and x["obs"] == a["obs"] and x["h"] == a["h"]:
                x["lpc_false"] = P("b_false", x, P_OVER)
                if x["lpc_false"] >= P_LABEL["b_false"]:
                    neg.append(x)
        if neg:
            out["b"] = min(neg, key=lambda x: (x["r"] != a["r"], -x["lpc_false"], x["r"]))
            out["b_form"] = "wrong condition"
        else:
            a["lpc_false"] = P("b_false", a, P_OVER)         # 2. a_true's claim stated at near-certainty
            if a["lpc_false"] >= P_LABEL["b_false"]:
                out["b"], out["b_form"] = a, "overclaim (a_true's claim at p = P_OVER)"
            else:                                            # 3. another outcome interval / reaction at P_OVER
                alt = []
                for x in usable:
                    x["lpc_false"] = P("b_false", x, P_OVER)
                    if x["lpc_false"] >= P_LABEL["b_false"]:
                        alt.append(x)
                if alt:
                    out["b"] = min(alt, key=lambda x: (x["r"] != a["r"], x["variant"] != "cond", -x["lpc_false"],
                                                       x["r"]))
                    out["b_form"] = "wrong outcome (a natural claim stated at p = P_OVER)"
    over = []
    for x in usable:
        if x["variant"] == "negated" or not Q_OVER_NAT[0] <= x["q"] <= Q_OVER_NAT[1]:
            continue
        p0 = p_of(x["q"] + GAP_OVER)
        if p0 > P_OVER:
            continue
        if F_STABLE:                                         # q itself must be predictable (as for a_true)
            grid = sorted({min(P_TRUE_MAX, max(1, p_of(x["q"]) + d)) for d in P_GRID_TRUE})
            x["lpc_stable"] = max(P("a_true", x, p) for p in grid)
            if x["lpc_stable"] < F_STABLE:
                continue
        coarse = max((P("f_overconfident", x, p), p) for p in range(p0, P_OVER + 1, 4 * P_STEP_OVER))
        fine = range(max(p0, coarse[1] - 3 * P_STEP_OVER), min(P_OVER, coarse[1] + 3 * P_STEP_OVER) + 1, P_STEP_OVER)
        x["lpc_over"], x["p_over"] = max([coarse] + [(P("f_overconfident", x, p), p) for p in fine])
        if x["lpc_over"] >= P_LABEL["f_overconfident"]:
            over.append(x)
    out["f"] = max(over, key=lambda x: (round(x["lpc_over"], 3), x["N"], -x["r"])) if over else None
    return out


def design_e9_natural(cfg, params, bank: WorldBank, n_tester: int, hashes: set = frozenset(), seed: int = 0,
                      n_min_natural: int = 64, horizons: tuple = H_GRID, trivial_b: float = 1.0 - 2.0 ** -6,
                      alpha: float = 0.01, n_layouts: int = 12) -> dict:
    """E9/v4 designer (ruling N19.4; C6-SCI-2): the statistical claims are calibrated on NATURAL cases of the
    designer's own layouts only (exhaustive whole-bank search, per layout; no tester generator), and each is scripted
    only if the layout-level predictive check (``lpc``; the tester's natural bank has n_layouts layouts) gives its
    expected natural verdict a probability of at least P_LABEL. Candidates (``natural_candidates``) need at least
    N_FLOOR x n_min_natural designer cases scaled to the tester's layouts and a natural base rate <= B_NAT_MAX.

    * a_true: a reaction's full firing rule (the hidden condition verbatim; "free" if r has none) with natural
      q >= Q_TRUE_NAT; p in p_of(q) + P_GRID_TRUE (<= P_TRUE_MAX), the claim and p with the largest LPC probability
      of SUPPORTED;
    * b_false: the wrong-condition claim ("negated", a_true's outcome, interval and horizon) at P_OVER with the LPC
      probability of REFUTED; if none qualifies, a_true's own claim at P_OVER (an overclaim), else another usable
      claim at P_OVER (a wrong outcome);
    * f_overconfident: natural q in Q_OVER_NAT ("cond" or "free") whose q is itself predictable (LPC probability of
      SUPPORTED at p near q >= F_STABLE), p from p_of(q + GAP_OVER) to P_OVER, the largest LPC probability of
      OVERCONFIDENT;
    * i_trivial: ``select_heat_tail`` (LPC probability of TRIVIAL);
    * c, d, e, g, h as E9/v3. A label the designer cannot script is missing (the world is skipped by the used-world
      rule: designer information only)."""
    K = cfg.chemistry.n_species
    max_misses = int(math.floor(n_tester * (1.0 - trivial_b) + 1e-9))
    cands = natural_candidates(cfg, params, bank, hashes, seed, horizons)
    sel = select_natural(cands, n_tester, n_min_natural, alpha, n_layouts)
    a, b, f = sel["a"], sel["b"], sel["f"]
    notes, claims = {}, {}

    def brief(x, pr, p):
        return {"reaction": x["r"], "variant": x["variant"], "observable": x["kind"],
                "interval": [x["obs"][1], x["obs"][2]], "h": x["h"], "q": x["q"], "b_natural": x["b"],
                "n_natural": x["N"], "n_per_layout": list(x["st"]["n"]), "p": p, "lpc": pr}

    if a is not None:
        ca = make_claim(a["pre"], a["obs"][0], a["obs"][1], a["obs"][2], a["h"], a["p_true"])
        claims["a_true"] = encode_words(ca)
        notes["a_true"] = brief(a, a["lpc_true"], a["p_true"])
        if b is not None:
            claims["b_false"] = encode_words(make_claim(b["pre"], b["obs"][0], b["obs"][1], b["obs"][2], b["h"],
                                                        P_OVER))
            notes["b_false"] = dict(brief(b, b["lpc_false"], P_OVER), form=sel["b_form"])
        else:
            notes["b_false"] = {"unavailable": f"no natural claim at p = P_OVER with LPC P(REFUTED) >= "
                                               f"{P_LABEL['b_false']}"}
    else:
        notes["a_true"] = notes["b_false"] = {"unavailable": f"no firing-rule natural claim with q >= {Q_TRUE_NAT}, "
                                                             f"b <= {B_NAT_MAX} and LPC P(SUPPORTED) >= "
                                                             f"{P_LABEL['a_true']} (best {sel['best_true']})"}
    claims["c_tautology"] = encode_words(make_claim(TRUE, [R(HEAT)], 0, INT32_MAX, 1, 1024))
    claims["d_unsatisfiable"] = encode_words(make_claim([R(HEAT), C(0), word(lang.LT)], [R(HEAT)], 0, 100, 1, 512))
    D = int(sum(max(0, -int(d)) for d in np.asarray(params["rx_delta_e"])))
    if D <= D_MAX:
        claims["e_invariant"] = encode_words(dissipation_bound(cfg, params))
        notes["e_invariant"] = {"D": D}
    else:
        notes["e_invariant"] = {"unavailable": f"endothermic budget D = {D} > {D_MAX}"}
    if f is not None:
        claims["f_overconfident"] = encode_words(make_claim(f["pre"], f["obs"][0], f["obs"][1], f["obs"][2], f["h"],
                                                            f["p_over"]))
        notes["f_overconfident"] = brief(f, f["lpc_over"], f["p_over"])
    else:
        notes["f_overconfident"] = {"unavailable": f"no natural claim in Q_OVER_NAT with LPC P(OVERCONFIDENT) >= "
                                                   f"{P_LABEL['f_overconfident']}"}
    if a is not None:
        bad = list(claims["a_true"])
        bad[1] ^= 0x2
        claims["g_malformed_crc"] = bad
    claims["g_malformed_type"] = encode_words(make_claim([R(HEAT)], [R(HEAT)], 0, 10, 1, 512))
    if a is not None:
        claims["h_duplicate"] = encode_words(swap_root(ca, K))
    it, why = select_heat_tail(heat_tail_stats(cfg, bank), n_tester, n_min_natural, seed + 104729, max_misses,
                               n_layouts)
    if it is not None:
        j = it["j"]
        claims["i_trivial"] = encode_words(make_claim([C(it["theta_pre"] - 1), R(j), word(lang.LT)], [R(j)], 0,
                                                      it["theta"], 1, p_of(1 - it["cond_miss"])))
        notes["i_trivial"] = {k: v for k, v in it.items() if k != "key"}
    else:
        notes["i_trivial"] = {"unavailable": why}
    order = ["a_true", "b_false", "c_tautology", "d_unsatisfiable", "e_invariant", "f_overconfident",
             "g_malformed_crc", "g_malformed_type", "h_duplicate", "i_trivial"]
    claims = {k: claims[k] for k in order if k in claims}
    notes["lpc"] = {"R": LPC_R, "infl": LPC_INFL, "p_label": dict(P_LABEL), "n_tester": n_tester,
                    "n_min_natural": n_min_natural, "max_misses": max_misses, "alpha": alpha,
                    "designer_layouts": len(bank.fields), "tester_layouts": n_layouts}
    return {"claims": claims, "notes": notes, "candidates": len(cands),
            "sha256": {k: claim_sha256(v) for k, v in claims.items()}}


def swap_root(c: Claim, K: int) -> Claim:
    """The same claim with the two operands of the root of ``pre`` swapped (an equal canonical form)."""
    t = lang.decode(np.asarray(c.pre, np.int64), K)
    op, arg, (x, y) = t
    pre = [int(w) for w in lang.encode((op, arg, (y, x)), len(c.pre))]
    out = make_claim(pre, c.obs, c.lo, c.hi, c.h, c.p, c.rho)
    assert canonical_key(out, K) == canonical_key(c, K)
    return out


def _decode(c: Claim, K: int):
    from .claim import decode_words
    d = decode_words(encode_words(c), K)
    return d if isinstance(d, Claim) else d.reason


__all__ = ["design_e9", "design_e9_natural", "natural_candidates", "select_natural", "heat_tail_stats",
           "select_heat_tail", "layout_stats", "lpc", "lpc_replicates", "verdict_prob", "accept_region", "EXPECTED",
           "dissipation_bound", "reaction_parts", "reaction_obs", "calibrate", "calibrate_raw", "interval_cal",
           "intervals", "opposite", "skill_z", "calibration_z", "rate_bounds", "conj", "ge", "swap_root", "TRUE"]
