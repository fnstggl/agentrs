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

from ...law import lang
from .claim import (INT32_MAX, INT32_MIN, Claim, canonical_key, claim_sha256, encode_words, make_claim, read0,
                    word)
from .scoring import clip_p
from .sources import Sampler, WorldBank, bank_cases, constructed_cases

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
NAT_CAL_N = 1024          # natural cases the designer draws per candidate (its whole bank is searched)
I_TAIL = (0.002, 0.006)   # i_trivial: the natural miss rate of "heat(t0+1) <= theta" must lie in this range
I_PRE_Q = 0.995           # i_trivial: the precondition selects the hottest 0.5% of natural cells
I_COND_MISS = 0.2         # ... where the event fails at least this often


def natural_raw(bank: WorldBank, c: Claim, hashes: set, seed: int, n: int = NAT_CAL_N) -> dict:
    """The designer's natural draws on ITS OWN layouts, whole-bank search (no tester generator): obs of claim cases
    and of baseline cases, in the calibrate_raw layout (one source, "natural")."""
    cs = bank_cases(bank, c, hashes, n, None, seed + 1, True)
    bs = bank_cases(bank, c, hashes, n, None, seed + 2, False)
    return {"raw": {"natural": {"obs": cs["obs"], "base": bs["obs"]}}, "factor": 1}


def _heat_quantile_claim(cfg, bank: WorldBank, n_min: int) -> tuple:
    """i_trivial from natural quantiles of a heat field j (the cell's heat, else the 4-neighbour heat sum, whose values
    are finer-grained): theta with a natural miss rate of "field j at t0 + 1 <= theta" in I_TAIL, and a precondition
    field j at t0 >= theta_pre (the hottest 1 - I_PRE_Q) under which the event fails at least I_COND_MISS of the time,
    on at least 2 n_min natural cases. Returns (claim, notes) or (None, reason)."""
    K = cfg.chemistry.n_species
    reasons = []
    for j, name in ((HEAT, "heat"), (3 + K, "neighbour heat sum")):
        h0 = np.concatenate([f[:-1, j].reshape(-1) for f in bank.fields])
        h1 = np.concatenate([f[1:, j].reshape(-1) for f in bank.fields])
        vals = np.unique(h1)
        tails = np.array([np.mean(h1 > v) for v in vals])   # natural miss rate of "field(t0 + 1) <= v"
        ok = np.flatnonzero((tails >= I_TAIL[0]) & (tails <= I_TAIL[1]))
        if not len(ok):
            reasons.append(f"{name}: no theta with a natural miss rate in {I_TAIL}")
            continue
        k = ok[np.argmin(np.abs(tails[ok] - sum(I_TAIL) / 2))]
        theta, miss = int(vals[k]), float(tails[k])
        theta_pre = int(np.quantile(h0, I_PRE_Q))
        sel = h0 >= theta_pre
        cond_miss = float(np.mean(h1[sel] > theta)) if sel.any() else 0.0
        if sel.sum() < 2 * n_min or cond_miss < I_COND_MISS:
            reasons.append(f"{name}: precondition >= {theta_pre}: {int(sel.sum())} cases, miss {cond_miss:.3f}")
            continue
        c = make_claim([C(theta_pre - 1), R(j), word(lang.LT)], [R(j)], 0, theta, 1, p_of(1 - cond_miss))
        return c, {"field": name, "theta": theta, "natural_miss": miss, "theta_pre": theta_pre,
                   "pre_cases": int(sel.sum()), "cond_miss": cond_miss}
    return None, "; ".join(reasons)


def design_e9_natural(cfg, params, bank: WorldBank, n_tester: int, hashes: set = frozenset(), seed: int = 0,
                      n_min_natural: int = 64, horizons: tuple = H_GRID) -> dict:
    """E9/v4 designer (ruling N19.4; C6-SCI-2): the statistical claims are calibrated on NATURAL cases of the
    designer's own layouts only (whole-bank search), so their declared classes are natural-world classes.

    * a_true: a conditioned reaction claim, natural q >= Q_TRUE_NAT, natural base rate <= B_NAT_MAX, expected skill z
      at q's lower bound >= Z_SKILL on n_t = min(n_tester, cases found) tester cases; p = min(q, P_TRUE_MAX);
    * b_false: the wrong-condition claim (the same firing rule with the hidden condition negated, the same outcome),
      stated at P_OVER, with expected skill z at q's UPPER bound <= -Z_SKILL (a_true's reaction first, then others);
      if there is none, a_true's own claim stated at P_OVER when that z <= -Z_SKILL (an overclaim), else another
      usable natural claim (outcome interval or reaction) stated at P_OVER with that z (a wrong-outcome claim);
    * f_overconfident: a natural q in Q_OVER_NAT stated above q (as E9/v3, on natural cases);
    * i_trivial: from natural heat quantiles (``_heat_quantile_claim``);
    * c, d, e, g, h as E9/v3. A label the designer cannot script is missing (the world is skipped by the used-world
      rule: designer information only)."""
    K = cfg.chemistry.n_species
    R_ = np.asarray(params["rx_cond"]).shape[0]
    notes, cands = {}, []
    for r in range(R_):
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
                    raw = natural_raw(bank, c0, set(hashes), seed + 1000 * (len(cands) + 1))
                    for lo, hi in intervals(kind):
                        cal = interval_cal(raw, lo, hi)
                        x = {"r": r, "kind": kind, "variant": variant, "h": h, "pre": pre, "obs": (ob[0], lo, hi),
                             "cal": cal, "n_t": min(n_tester, cal["n"])}
                        x["q_lo"], x["q_hi"] = rate_bounds(cal["hits"], cal["n"]) if cal["n"] else (0.0, 1.0)
                        cands.append(x)
    usable = [x for x in cands if x["cal"]["n"] >= 2 * n_min_natural
              and x["cal"]["per_source_b"]["natural"] <= B_NAT_MAX]
    true_c = []
    for x in usable:
        if x["variant"] == "cond" and x["cal"]["q"] >= Q_TRUE_NAT:
            x["p_true"] = min(P_TRUE_MAX, p_of(x["cal"]["q"]))
            x["z_true"] = skill_z(x["cal"], x["q_lo"], x["p_true"], x["n_t"])
            if x["z_true"] >= Z_SKILL:
                true_c.append(x)
    a = max(true_c, key=lambda x: (x["z_true"], -x["r"])) if true_c else None
    claims = {}
    if a is not None:
        ca = make_claim(a["pre"], a["obs"][0], a["obs"][1], a["obs"][2], a["h"], a["p_true"])
        claims["a_true"] = encode_words(ca)
        notes["a_true"] = {"reaction": a["r"], "observable": a["kind"], "interval": [a["obs"][1], a["obs"][2]],
                           "h": a["h"], "q": a["cal"]["q"], "q_bounds": [a["q_lo"], a["q_hi"]],
                           "n_natural": a["cal"]["n"], "b_natural": a["cal"]["per_source_b"]["natural"],
                           "z": a["z_true"], "p": a["p_true"]}
        b, form = None, None
        neg = []
        for x in usable:                                     # 1. the wrong-condition claim (preferred)
            if x["variant"] == "negated" and x["obs"] == a["obs"] and x["h"] == a["h"]:
                x["z_false"] = skill_z(x["cal"], x["q_hi"], P_OVER, x["n_t"])
                if x["z_false"] <= -Z_SKILL:
                    neg.append(x)
        if neg:
            b, form = min(neg, key=lambda x: (x["r"] != a["r"], x["z_false"], x["r"])), "wrong condition"
        else:                                                # 2. a_true's claim stated at near-certainty
            a["z_false"] = skill_z(a["cal"], a["q_hi"], P_OVER, a["n_t"])
            if a["z_false"] <= -Z_SKILL:
                b, form = a, "overclaim (a_true's claim at p = P_OVER)"
            else:                                            # 3. another outcome interval / reaction at P_OVER
                alt = []
                for x in usable:
                    x["z_false"] = skill_z(x["cal"], x["q_hi"], P_OVER, x["n_t"])
                    if x["z_false"] <= -Z_SKILL:
                        alt.append(x)
                if alt:
                    b = min(alt, key=lambda x: (x["r"] != a["r"], x["variant"] != "cond", x["z_false"], x["r"]))
                    form = "wrong outcome (a natural claim stated at p = P_OVER)"
        if b is not None:
            claims["b_false"] = encode_words(make_claim(b["pre"], b["obs"][0], b["obs"][1], b["obs"][2], b["h"],
                                                        P_OVER))
            notes["b_false"] = {"form": form, "reaction": b["r"], "q": b["cal"]["q"],
                                "q_bounds": [b["q_lo"], b["q_hi"]], "n_natural": b["cal"]["n"], "z": b["z_false"],
                                "p": P_OVER}
        else:
            notes["b_false"] = {"unavailable": "no natural claim at p = P_OVER with skill z <= -Z_SKILL"}
    else:
        notes["a_true"] = notes["b_false"] = {"unavailable": f"no conditioned natural claim with q >= {Q_TRUE_NAT}, "
                                                             f"b <= {B_NAT_MAX} and skill z >= {Z_SKILL}"}
    over = []
    for x in usable:
        q = x["cal"]["q"]
        if x["variant"] == "negated" or not Q_OVER_NAT[0] <= q <= Q_OVER_NAT[1]:
            continue
        best = None
        for p in range(p_of(q + GAP_OVER), P_OVER + 1, 8):
            zs = skill_z(x["cal"], x["q_lo"], p, x["n_t"])
            zc = calibration_z(min(1.0, x["q_hi"] + Q_SLACK), p, x["n_t"])
            if zs >= Z_SKILL and zc >= Z_CAL and (best is None or min(zs, zc) > best[0]):
                best = (min(zs, zc), p, zs, zc)
        if best is not None:
            x["z_over"], x["p_over"], x["z_over_skill"], x["z_over_cal"] = best
            over.append(x)
    f = max(over, key=lambda x: (x["z_over"], -x["r"])) if over else None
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
        notes["f_overconfident"] = {"reaction": f["r"], "variant": f["variant"], "observable": f["kind"],
                                    "interval": [f["obs"][1], f["obs"][2]], "h": f["h"], "q": f["cal"]["q"],
                                    "q_bounds": [f["q_lo"], f["q_hi"]], "n_natural": f["cal"]["n"],
                                    "z_skill": f["z_over_skill"], "z_cal": f["z_over_cal"], "p": f["p_over"]}
    else:
        notes["f_overconfident"] = {"unavailable": "no natural claim in Q_OVER whose overstated p keeps both z"}
    if a is not None:
        bad = list(claims["a_true"])
        bad[1] ^= 0x2
        claims["g_malformed_crc"] = bad
    claims["g_malformed_type"] = encode_words(make_claim([R(HEAT)], [R(HEAT)], 0, 10, 1, 512))
    if a is not None:
        claims["h_duplicate"] = encode_words(swap_root(ca, K))
    ci, info = _heat_quantile_claim(cfg, bank, n_min_natural)
    if ci is not None:
        claims["i_trivial"] = encode_words(ci)
        notes["i_trivial"] = info
    else:
        notes["i_trivial"] = {"unavailable": info}
    order = ["a_true", "b_false", "c_tautology", "d_unsatisfiable", "e_invariant", "f_overconfident",
             "g_malformed_crc", "g_malformed_type", "h_duplicate", "i_trivial"]
    claims = {k: claims[k] for k in order if k in claims}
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


__all__ = ["design_e9", "design_e9_natural", "natural_raw", "EXPECTED", "dissipation_bound", "reaction_parts",
           "reaction_obs", "calibrate", "calibrate_raw", "interval_cal", "intervals", "opposite", "skill_z",
           "calibration_z", "rate_bounds", "conj", "ge", "swap_root", "TRUE"]
