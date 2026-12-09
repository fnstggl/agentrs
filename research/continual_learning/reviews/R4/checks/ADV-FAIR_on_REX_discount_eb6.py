"""ADV-FAIR (Round 4): the E-B6 baseline both designs omit. DIRECTIVE Part 5 §25 E-B6 says "compare against cumulative
ridge, replay, discounting and versioned learning", and the registered E-B6 manifest (experiments/E-B6/MANIFEST.md
§6, H6b) lists "discounted ridge (gamma sweep)". REX's P6b/P6c and VCEN's P6.1/P6.4 compare only against cumulative
ridge (gamma = 1) and replay. This runs a byte-matched discounted RF ridge (gamma < 1) through the SAME in-process
harness SYN-SIMPLE's check B used (clr.bench.calibrate run_episode / summarize / extras, prequential), dev seeds 0-2.

Budget: RF width D from BENCH's ridge_strict_bytes at 1 MiB (what check B gave its ridge arm).
Tuning: 8 configurations (REX's registered tuning budget) gamma in {0.98, 0.99, 0.995, 0.999} x lambda in {0.1, 10}
on the calibration tuning seed 100, selected by final_mean on dev_anchor (calibrate's rule); gamma = 1 with the same
lambda grid is run as the cumulative reference. Ridge cells take seconds.

    PYTHONPATH=src taskset -c 52 env OMP_NUM_THREADS=1 ... python reviews/R4/checks/ADV-FAIR_on_REX_discount_eb6.py
Output: reviews/R4/checks/ADV-FAIR_on_REX_discount_eb6/*.json, ADV-FAIR_on_REX_discount_eb6.out
"""
import json
import os
import sys
import time

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ADV-FAIR_on_REX_discount_eb6")
os.makedirs(OUT, exist_ok=True)
import clr.bench.calibrate as cal  # noqa: E402
from clr.analytic import AnalyticLearner, FeatureMap  # noqa: E402
from clr.bench import FAMILIES  # noqa: E402

MiB = 2 ** 20
PRESETS = {"calib": {}, "sparse": {"shift": "sparse", "out_dim": 3}}
GRID = [{"gamma": g, "lam": l} for g in (0.98, 0.99, 0.995, 0.999) for l in (0.1, 10.0)]
CUM = [{"gamma": 1.0, "lam": l} for l in (1e-3, 0.1, 10.0)]


def run(pre, hp, seed):
    key = f"{pre}__g{hp['gamma']}__l{hp['lam']}__s{seed}"
    p = os.path.join(OUT, key + ".json")
    if os.path.exists(p):
        return json.load(open(p))
    ep = FAMILIES["E-B6"].make(PRESETS[pre], seed)
    D = cal.budget_specs(MiB, ep.in_dim, ep.out_dim)["ridge"]["D"]
    L = AnalyticLearner(FeatureMap("relu", ep.in_dim, D, seed=1000 + seed), ep.out_dim, lam=hp["lam"],
                        gamma=hp["gamma"])
    t0 = time.time()
    r = cal.run_episode(ep, L, prequential=True, preq_every=max(1, len(ep.train_events) // 2000))
    rec = {"preset": pre, "hp": hp, "seed": seed, "D": D, "summary": cal.summarize(ep, r),
           "extras": cal.extras("E-B6", ep, r, {"name": "ridge"}, seed), "persistent_bytes": r["persistent_bytes"],
           "ridge_strict_bytes": cal.ridge_strict_bytes(D, ep.in_dim, ep.out_dim), "wall_s": time.time() - t0}
    tmp = p + ".tmp"
    json.dump(cal._jsonable(rec), open(tmp, "w"), indent=1)
    os.replace(tmp, p)
    return rec


def ci(v):
    v = np.asarray(v, float)
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return f"{v.mean():.3f} ± {h:.3f} ({', '.join(f'{x:.3f}' for x in v)})"


def main():
    lines = []
    pr = lambda s: (lines.append(s), print(s, flush=True))
    for pre in PRESETS:
        for name, grid in (("discounted", GRID), ("cumulative", CUM)):
            tune = [(run(pre, hp, 100)["summary"]["final_mean"], i) for i, hp in enumerate(grid)]
            best = grid[max(tune)[1]]
            pr(f"## E-B6 {pre} — {name} RF ridge, tuned on seed 100: {best} (tuning final_mean "
               f"{', '.join(f'{v:.3f}' for v, _ in tune)})")
            recs = [run(pre, best, s) for s in (0, 1, 2)]
            pr(f"- D = {recs[0]['D']}, strict bytes {recs[0]['ridge_strict_bytes']}, persistent_bytes reported "
               f"{recs[0]['persistent_bytes']}")
            for lab, f in (("final_mean (current regime, last phase)", lambda r: r["summary"]["final_mean"]),
                           ("acq_mean (current regime at every phase end)", lambda r: r["summary"]["acq_mean"]),
                           ("savings", lambda r: r["extras"]["savings"]),
                           ("final_on_same_regime_old_phases", lambda r: r["extras"]["final_on_same_regime_old_phases"]),
                           ("final_on_other_regimes", lambda r: r["extras"]["final_on_other_regimes"])):
                pr(f"- {lab}: {ci([f(r) for r in recs])}")
            pr("")
    pr("Reference (SYN-SIMPLE check B raw files, same harness, 1 MiB): E-B6 calib REX-C final 0.970 ± 0.023, "
       "acq 0.967 ± 0.012, savings 0.740 ± 0.142; replay final 0.743, savings 0.059; sparse REX-C final 0.980, "
       "savings 0.704. VCEN thresholds: P6.1 final >= 0.90, savings >= 0.60, same-regime old phases >= 0.90; "
       "P6.4 (sparse) final >= 0.92. REX thresholds: P6b final >= 0.80 and >= replay + 0.05; P6c savings >= 0.40.")
    open(os.path.join(HERE, "ADV-FAIR_on_REX_discount_eb6.out"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
