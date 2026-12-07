"""Reviewer: T5c's episodes on REAL natural banks (M4-thermal, sources.relayout + WorldBank, no agents) against the
simulation's episode model. Two banks of one law (reviewer seeds: law 9_993_500, layouts 9_993_000 + j and
9_993_100 + j; outside every registered range), 24 layouts each, T ticks.

Per claim (hand-written, typical local-dynamics shapes; thresholds from bank A's own quantiles):
* case-level hit rate over every valid case (the contract's "for a cell at time t0 where pre holds") vs the episode
  first-case rate T5c tests; share of episodes that start at t0 = 0 (the bank's initial state); mean run length;
* T5c (the implementation) on bank B with p := bank A's case-level rate (a claim calibrated, at case level, on other
  layouts of the same law) and with p := bank B's own case-level rate (exactly calibrated at case level);
* the reviewer's independent episode scan (t5c_indep.episodes_ref) equals t5c.episodes on bank B, with and without
  an author-hash filter; the filter's effect on episode counts (runs split by seen ticks).
Usage: python real_bank_episodes.py T out.json"""
import json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t5c_indep as R                                                       # noqa: E402
from crucible6 import gen                                                   # noqa: E402
from crucible6.evalx.science import claim as cl                             # noqa: E402
from crucible6.evalx.science import t5c as T5                               # noqa: E402
from crucible6.evalx.science.claim import eval_obs, eval_pre, make_claim, obs_tree, pre_tree, read0  # noqa: E402
from crucible6.evalx.science.sources import WorldBank, field_hashes, relayout  # noqa: E402
from crucible6.gen.families4 import family_config                          # noqa: E402
from crucible6.law import lang as L                                         # noqa: E402

CFG = family_config("M4-thermal")
K = CFG.chemistry.n_species
W, C, Rd = cl.word, (lambda v: cl.word(L.CONST, v)), (lambda j: cl.word(L.READ, j))
HEAT, EXC, M0, M1 = 0, 1, 3, 4
NB = L.n_base(K)


def bank(seeds, T):
    law = gen.generate(CFG, 9_993_500)
    return WorldBank([(CFG,) + relayout(CFG, law, s) for s in seeds], T=T).run()


def case_rates(b, c):
    """Exhaustive case-level and episode-level quantities (no filter, no agents in these banks)."""
    pt, ot = pre_tree(c, K), obs_tree(c, K)
    n = hits = e = k = start0 = 0
    lens = []
    for f in b.fields:
        Tn = f.shape[0] - c.h
        pre = np.asarray(eval_pre(pt, np.moveaxis(f[:Tn], 1, 0)), bool)
        o = np.asarray(eval_obs(ot, np.moveaxis(f[c.h:c.h + Tn], 1, 0), np.moveaxis(f[:Tn], 1, 0)))
        hit = (o >= c.lo) & (o <= c.hi)
        st = pre.copy()
        st[1:] &= ~pre[:-1]
        n += int(pre.sum()); hits += int((pre & hit).sum())
        e += int(st.sum()); k += int((st & hit).sum()); start0 += int(st[0].sum())
        # run lengths
        for y in range(pre.shape[1]):
            for x in range(pre.shape[2]):
                v = pre[:, y, x].astype(np.int8)
                d = np.diff(np.r_[0, v, 0])
                lens += (np.flatnonzero(d == -1) - np.flatnonzero(d == 1)).tolist()
    return {"cases": n, "case_rate": hits / n if n else None, "episodes": e, "episode_rate": k / e if e else None,
            "share_episodes_starting_at_t0_0": start0 / e if e else None,
            "mean_run": float(np.mean(lens)) if lens else None, "max_run": int(max(lens)) if lens else None}


def claims(bA):
    heat = np.concatenate([f[:, HEAT].ravel() for f in bA.fields])
    med, q75, q25 = (int(np.quantile(heat, x)) for x in (0.5, 0.75, 0.25))
    TRUE = [C(0), C(0), W(L.EQ)]
    return {
        "TRUE -> heat(t0+1) <= median": make_claim(TRUE, [Rd(HEAT)], -1, med, 1, 512),
        "TRUE -> heat(t0+4) <= median": make_claim(TRUE, [Rd(HEAT)], -1, med, 4, 512),
        "matter0 >= 1 -> heat(t0+1) >= q75": make_claim([C(0), Rd(M0), W(L.LT)], [Rd(HEAT)], q75, 1 << 30, 1, 512),
        "heat > q75 -> heat does not rise in 1": make_claim([C(q75), Rd(HEAT), W(L.LT)],
                                                            [Rd(HEAT), read0(HEAT, K), W(L.SUB)], -(1 << 30), 0, 1, 512),
        "heat < q25 -> heat rises in 2": make_claim([Rd(HEAT), C(q25), W(L.LT)],
                                                    [Rd(HEAT), read0(HEAT, K), W(L.SUB)], 1, 1 << 30, 2, 512),
        "matter1 >= 1 -> matter1 unchanged in 4": make_claim([C(0), Rd(M1), W(L.LT)],
                                                             [Rd(M1), read0(M1, K), W(L.SUB)], 0, 0, 4, 512),
        "excite >= 1 -> excite 0 after 1": make_claim([C(0), Rd(EXC), W(L.LT)], [Rd(EXC)], 0, 0, 1, 512),
    }, {"heat_median": med, "heat_q25": q25, "heat_q75": q75}


def main():
    T, outp = int(sys.argv[1]), sys.argv[2]
    t0 = time.time()
    bA = bank([9_993_000 + j for j in range(24)], T)
    bB = bank([9_993_100 + j for j in range(24)], T)
    out = {"T": T, "layouts": 24, "build_s": round(time.time() - t0, 1), "claims": {}}
    cs, out["thresholds"] = claims(bA)
    for name, c in cs.items():
        ra, rb = case_rates(bA, c), case_rates(bB, c)
        row = {"bank_A": ra, "bank_B": rb}
        ep = T5.episodes(bB, c)
        for tag, pr in (("p_from_A_case_rate", ra["case_rate"]), ("p_from_B_case_rate", rb["case_rate"]),
                        ("p_from_B_episode_rate", rb["episode_rate"])):
            if pr is None:
                continue
            pq = min(max(round(pr * 1024), 1), 1023) / 1024          # as a claim can state it (1/1024 units)
            r = T5.t5c(ep["e"], ep["k"], pq, 0.5)
            row[tag] = {"p": pq, **{x: r.get(x) for x in ("status", "reason", "episodes", "g_eff", "tau_hat", "q",
                                                          "se", "z", "critical", "calibration_rejects")}}
        out["claims"][name] = row
        print(name, json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items()
                                                                     if kk in ("case_rate", "episode_rate", "status",
                                                                               "reason", "calibration_rejects",
                                                                               "share_episodes_starting_at_t0_0",
                                                                               "mean_run", "p", "z")})
                                for k, v in row.items()}), flush=True)
    # independent episode scan vs the implementation, without and with an author-hash filter
    seen = field_hashes(CFG, [f for f in bA.fields[0][:16]])                # an author who saw 16 ticks of A's layout 0
    seen |= field_hashes(CFG, [f for f in bB.fields[3][::5]])               # and every 5th tick of B's layout 3
    eq = {}
    for name in list(cs)[:4]:
        c = cs[name]
        for tag, hs in (("no_filter", frozenset()), ("hash_filter", seen)):
            a = T5.episodes(bB, c, set(hs))
            b = R.episodes_ref(bB, c, hs)
            eq[f"{name} | {tag}"] = {"equal": a == {"e": b["e"], "k": b["k"], "cases": b["cases"]},
                                     "episodes": sum(a["e"]), "cases": sum(a["cases"])}
    out["episodes_equal_independent_scan"] = eq
    # runs split by the filter: episodes with the filter minus maximal runs of pre alone, on B's layout 3
    out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, open(outp, "w"), indent=1, default=float)
    print(json.dumps(eq, indent=0))


if __name__ == "__main__":
    main()
