"""Reviewer: end-to-end Tester verdicts (c6/n10 code) on REAL natural banks for claims calibrated at the CASE level.
Law 9_993_500 (M4-thermal). For each claim, p := its exhaustive case-level hit rate on bank A (layouts 9_993_000 + j,
24 layouts) - what a learner calibrated on other layouts of the same law would state. Tested in mode natural on bank B
(layouts 9_993_100 + j, 24 layouts; mix natural 256) and in mode learning with natural = bank B and shifted = bank C
(layouts 9_993_200 + j: a plain relayout stand-in without a declared shift, so the claim is equally true there).
Per claim: bank A/B case rate, episode first-case rate, share of episodes starting at t0 = 0, the unconditioned base
rate, the verdicts, T5c's numbers and (for comparison) the case-level score on the tester's 256 sampled cases.
Usage: python real_bank_tester.py T out.json"""
import json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_bank_episodes as RB                                              # noqa: E402
from crucible6.evalx.science import ClaimLedger, Tester, Thresholds, encode_words, make_claim  # noqa: E402
from crucible6.evalx.science.claim import read0                             # noqa: E402

C, R, W, L, K = RB.C, RB.Rd, RB.W, RB.L, RB.K
HEAT, M0 = RB.HEAT, RB.M0
NSUM_HEAT = RB.NB + HEAT
TRUE = [C(0), C(0), W(L.EQ)]


def ge(j, v):
    return [C(int(v) - 1), R(j), W(L.LT)]


SHAPES = {
    "heat >= 59 -> heat(t0+1) >= 59": (ge(HEAT, 59), [R(HEAT)], 59, 1 << 30, 1),
    "heat >= 59 -> heat(t0+4) >= 59": (ge(HEAT, 59), [R(HEAT)], 59, 1 << 30, 4),
    "heat >= 1 -> heat(t0+2) >= 1": (ge(HEAT, 1), [R(HEAT)], 1, 1 << 30, 2),
    "nsum heat >= 200 -> heat(t0+1) >= 30": (ge(NSUM_HEAT, 200), [R(HEAT)], 30, 1 << 30, 1),
    "nsum heat >= 100 -> heat rises in 1": (ge(NSUM_HEAT, 100), [R(HEAT), read0(HEAT, K), W(L.SUB)], 1, 1 << 30, 1),
    "matter0 >= 1 -> heat(t0+1) >= 59": (ge(M0, 1), [R(HEAT)], 59, 1 << 30, 1),
    "TRUE -> heat(t0+1) <= 1": (TRUE, [R(HEAT)], -1, 1, 1),
}


def base_rate(b, c):
    """Exhaustive unconditioned rate of the event (pre dropped), every t0 and cell."""
    hits = n = 0
    ot = RB.obs_tree(c, K)
    for f in b.fields:
        Tn = f.shape[0] - c.h
        o = np.asarray(RB.eval_obs(ot, np.moveaxis(f[c.h:c.h + Tn], 1, 0), np.moveaxis(f[:Tn], 1, 0)))
        hits += int(((o >= c.lo) & (o <= c.hi)).sum()); n += o.size
    return hits / n


def main():
    T, outp = int(sys.argv[1]), sys.argv[2]
    bA = RB.bank([9_993_000 + j for j in range(24)], T)
    bB = RB.bank([9_993_100 + j for j in range(24)], T)
    bC = RB.bank([9_993_200 + j for j in range(24)], T)
    bC.name = "shifted"
    claims, info = {}, {}
    for name, (pre, obs, lo, hi, h) in SHAPES.items():
        c0 = make_claim(pre, obs, lo, hi, h, 512)
        ra, rb = RB.case_rates(bA, c0), RB.case_rates(bB, c0)
        if not ra["cases"] or not rb["cases"]:
            continue
        p = min(max(round(ra["case_rate"] * 1024), 1), 1023)
        claims[name] = make_claim(pre, obs, lo, hi, h, p)
        info[name] = {"p": p / 1024, "bank_A": ra, "bank_B": rb, "base_rate_B": base_rate(bB, c0)}
        if name.startswith("TRUE"):                                         # the t0 = 0 rate as p
            pe = min(max(round(rb["episode_rate"] * 1024), 1), 1023)
            claims[name + " [p = episode rate]"] = make_claim(pre, obs, lo, hi, h, pe)
            info[name + " [p = episode rate]"] = dict(info[name], p=pe / 1024)
    led = ClaimLedger(K)
    names = list(claims)
    for i, n in enumerate(names):
        led.add("learner", i + 1, words=encode_words(claims[n]))
    led.freeze()
    out = {"T": T, "claims": info}
    for mode, kw in (("natural", dict(banks={"natural": bB}, mix={"natural": 256})),
                     ("learning", dict(banks={"natural": bB, "shifted": bC}, mix={"natural": 128, "shifted": 128}))):
        t = Tester(K, kw["banks"], mix=kw["mix"], mode=mode, thresholds=Thresholds(N=256), seed=4242)
        rep = t.test(led, {})
        rows = {}
        for n, r in zip(names, rep["claims"]):
            t5 = r.get("t5c") or (r.get("t5c_by_source") or {}).get("natural") or {}
            sc = r.get("score") or (r.get("score_by_source") or {}).get("natural") or {}
            rows[n] = {"verdict": r["verdict"], "detail": r.get("detail"), "baseline_b": r.get("baseline_b"),
                       "t5c_natural": {k: t5.get(k) for k in ("status", "reason", "episodes", "g_eff", "tau_hat", "q",
                                                               "p", "z", "critical", "calibration_rejects",
                                                               "hits_below_p", "informative", "skill", "skill_lo")},
                       "t5c_shifted": {k: ((r.get("t5c_by_source") or {}).get("shifted") or {}).get(k)
                                       for k in ("status", "q", "z", "calibration_rejects", "informative")},
                       "case_level_score_on_sampled_cases": {k: sc.get(k) for k in (
                           "n", "hit_rate", "p_claimed", "calibration_p", "calibration_rejects", "skill_ci")}}
            print(f"{mode:8s} | {n:55s} -> {r['verdict']}/{r.get('detail')} | p {info[n]['p']:.3f} case(B) "
                  f"{info[n]['bank_B']['case_rate']:.3f} episode(B) {info[n]['bank_B']['episode_rate']:.3f} "
                  f"start0 {info[n]['bank_B']['share_episodes_starting_at_t0_0']:.2f} b {info[n]['base_rate_B']:.3f}"
                  f" | T5c z {t5.get('z')} crit {t5.get('critical')} | sampled-case hit rate {sc.get('hit_rate')}",
                  flush=True)
        out[mode] = {"rows": rows, "learner": rep["learners"]["learner"], "natural_test_status":
                     rep["natural_test_status"]}
    json.dump(out, open(outp, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
