"""Track D scripted scientist for E9 (INTERFACE_CONTRACTS_v4 6.6): privileged design of c6claim/1 claims, one or more
per expected verdict class, on an M4-thermal world. Track D shows that the tester classifies claims as declared; it is
never evidence that a learner does science.

The designer reads the world's hidden params (privileged) and calibrates claimed probabilities on ITS OWN worlds
(the same law with designer layouts, ``sources.relayout``; the tester's sealed worlds are never used). A world whose
designer cannot script every label is skipped before any test (the decision uses designer worlds only). Claims, in
inscription order:

  a_true           pre = reactants >= need, catalyst, heat >= activation and the hidden condition program of a
                   reaction r verbatim; obs = the change of r's product (or reactant) at h = 1; p = calibrated rate.
                   r and the observable are the designer's best calibrated choice (largest skill effect size).
  b_false          a_true's precondition, the opposite outcome ("the reaction does not happen"), p = 1016/1024.
  c_tautology      heat at t0 + 1 lies in [0, 2^31 - 1] (always true by construction).
  d_unsatisfiable  pre = heat < 0 (never holds).
  e_invariant      a dissipation bound derived from the transition (sun, reactions with total endothermic budget D,
                   diffusion with g <= 16 >> 7 on 4 edges, radiation >> 6): 128 heat(t0 + 1) - 63 heat(t0) >= -63 D.
  f_overconfident  a true claim (calibrated rate q in [0.5, 0.9]) stated at p in [q + 0.1, 1016/1024], chosen so that
                   the skill test and the calibration rejection (at q + 0.03) have expected z >= Z_OVER.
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


def calibrate(bank: WorldBank, c: Claim, mix: dict, hashes: set, seed: int, factor: int = 2,
              sampler: Sampler = Sampler(), base_cache: dict | None = None) -> dict:
    """The designer's estimate of a claim's hit rate q (Jeffreys) and per-source base rates on its OWN worlds, drawn
    like the tester (``factor`` x the mix, 10 x attempts). Base rates depend only on (obs, lo, hi, h): cached."""
    hits, per_n, src_b = [], {}, {}
    for i, (src, n) in enumerate(sorted(mix.items())):
        m = factor * n
        key = (src, c.obs, c.lo, c.hi, c.h)
        if base_cache is not None and key in base_cache:
            bb = base_cache[key]
        else:
            bs = _draw(bank, c, src, m, hashes, seed + 10 * i + 2, False, sampler)
            bh = [c.lo <= v <= c.hi for v in bs["obs"]]
            bb = float(np.mean(bh)) if bh else 0.5
            if base_cache is not None:
                base_cache[key] = bb
        cs = _draw(bank, c, src, m, hashes, seed + 10 * i + 1, True, sampler)
        h = [c.lo <= v <= c.hi for v in cs["obs"]]
        hits += [(x, bb) for x in h]
        per_n[src], src_b[src] = len(h), bb
    n = len(hits)
    k = sum(x for x, _ in hits)
    return {"n": n, "hits": k, "q": (k + 0.5) / (n + 1.0), "per_source_n": per_n, "per_source_b": src_b,
            "cases": hits, "factor": factor}


def effect(cal: dict, p: int) -> float:
    """Mean / sd of the per-case skill difference at claimed p: the expected skill z is effect * sqrt(n)."""
    if cal["n"] < 2:
        return -math.inf
    pc = clip_p(p / 1024.0)
    d = np.array([(math.log2(pc) - math.log2(clip_p(b))) if x else (math.log2(1 - pc) - math.log2(1 - clip_p(b)))
                  for x, b in cal["cases"]])
    sd = float(d.std())
    return float(d.mean()) / sd if sd > 0 else (math.inf if d.mean() > 0 else -math.inf)


def calibration_z(q: float, p: int, n: float) -> float:
    """Expected z of the binomial calibration test when the true rate is q and p is claimed, on n cases."""
    pc = clip_p(p / 1024.0)
    return (pc - q) * math.sqrt(n) / math.sqrt(pc * (1 - pc))


def p_of(q: float) -> int:
    return int(min(1023, max(1, round(q * 1024))))


# ---------------------------------------------------------------------------------------------- the design
# designer margins (expected z on the tester's case count). The tester needs a realised skill z > 1.96 (CI lower bound
# > 0) and, for OVERCONFIDENT, a calibration z > 2.58 (alpha 0.01); the designer's own estimate of q adds variance
# (factor 2: sd ~1.22), so the margins keep each realised test above its threshold with probability ~0.99.
Z_TRUE = 4.5
Z_OVER = 5.5
Q_OVER = (0.5, 0.9)     # (f): calibrated rate range; near 1 the calibration z is fragile to layout differences
GAP_OVER = 0.1          # (f): the stated p exceeds q by at least this much (p <= P_OVER)
Q_SLACK = 0.03          # (f): calibration z computed as if the true rate were q + Q_SLACK (layout-to-layout shifts)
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
                    cal = calibrate(bank, c0, mix, set(hashes), seed + 1000 * (len(cands) + 1), factor, sampler,
                                    cache)
                    cands.append({"r": r, "kind": kind, "with_cond": with_cond, "h": h, "pre": pre, "obs": ob,
                                  "cal": cal})
    for x in cands:
        x["n_t"] = x["cal"]["n"] / factor                     # expected tester cases
    usable = [x for x in cands if x["n_t"] >= 2 * n_min]
    true_c = []
    for x in usable:
        if x["with_cond"] and x["cal"]["q"] >= 0.5:
            x["z_true"] = effect(x["cal"], p_of(x["cal"]["q"])) * math.sqrt(x["n_t"])
            if x["z_true"] >= Z_TRUE:
                true_c.append(x)
    over_c = []
    for x in usable:
        q = x["cal"]["q"]
        if not Q_OVER[0] <= q <= Q_OVER[1]:                  # (f) is a TRUE claim (its event usually happens) whose
            continue                                         # rate is far enough from 1 to be overstated robustly
        best = None
        for p in range(p_of(q + GAP_OVER), P_OVER + 1, 8):
            z = min(effect(x["cal"], p) * math.sqrt(x["n_t"]),
                    calibration_z(min(1.0, q + Q_SLACK), p, x["n_t"]))
            if best is None or z > best[0]:
                best = (z, p)
        if best is not None and best[0] >= Z_OVER:
            x["z_over"], x["p_over"] = best
            over_c.append(x)
    claims = {}
    if true_c:
        a = max(true_c, key=lambda x: (x["z_true"], -x["r"]))
        pa = p_of(a["cal"]["q"])
        ca = make_claim(a["pre"], a["obs"][0], a["obs"][1], a["obs"][2], a["h"], pa)
        claims["a_true"] = encode_words(ca)
        notes["a_true"] = {"reaction": a["r"], "observable": a["kind"], "h": a["h"], "q": a["cal"]["q"],
                           "n_cal": a["cal"]["n"],
                           "per_source_b": a["cal"]["per_source_b"], "z": a["z_true"], "p": pa}
        neg_lo, neg_hi = (INT32_MIN, 0) if a["kind"] == "prod" else (0, INT32_MAX)
        claims["b_false"] = encode_words(make_claim(a["pre"], a["obs"][0], neg_lo, neg_hi, a["h"], P_OVER))
        notes["b_false"] = {"of": "a_true", "p": P_OVER}
    else:
        why = f"no conditioned reaction claim with q >= 0.5 and z >= {Z_TRUE}"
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
    if over_c:
        f = max(over_c, key=lambda x: (x["z_over"], -x["r"]))
        claims["f_overconfident"] = encode_words(make_claim(f["pre"], f["obs"][0], f["obs"][1], f["obs"][2], f["h"],
                                                            f["p_over"]))
        notes["f_overconfident"] = {"reaction": f["r"], "observable": f["kind"], "with_cond": f["with_cond"],
                                    "h": f["h"],
                                    "q": f["cal"]["q"], "z": f["z_over"], "p": f["p_over"]}
    else:
        why = f"no claim whose overstated p keeps skill and calibration z >= {Z_OVER}"
        notes["f_overconfident"] = {"unavailable": why}
    if "a_true" in claims:
        bad = list(claims["a_true"])
        bad[1] ^= 0x2                                        # h: 1 -> 3 without updating the CRC
        claims["g_malformed_crc"] = bad
    claims["g_malformed_type"] = encode_words(make_claim([R(HEAT)], [R(HEAT)], 0, 10, 1, 512))
    if "a_true" in claims:
        claims["h_duplicate"] = encode_words(swap_root(ca, K))
    tot = matter_sum(K)                                      # READ j: t0 fields in pre, t0 + h fields in obs
    pre_i = [C(49)] + tot + [word(lang.LT), R(HEAT), C(16), word(lang.LT), word(lang.OR)]
    claims["i_trivial"] = encode_words(make_claim(pre_i, tot, 0, 58, 1, 512))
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


__all__ = ["design_e9", "EXPECTED", "dissipation_bound", "reaction_parts", "reaction_obs", "calibrate", "effect",
           "conj", "ge", "swap_root", "TRUE"]
