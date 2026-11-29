"""G4-learn probe: type-I error of the round-2 promotion gate (reward/validity.py ProspectiveValidity with
n_placebo controls, intersection-union test) under several nulls, by Monte Carlo on synthetic units.

Each decision i is its own independent group in one segment; features x_i ~ N(0, I_d); verified progress
y_i = beta * x_i[0] + noise (beta = 0: exact null). Rewards are fixed functions of x (a 'random reward' is a random
one-hidden-layer tanh net, the same distribution for R_psi and for every control). Cases:

  exact_null     beta = 0, R_psi and controls random functions (nothing agrees with y in expectation)
  exchangeable   beta > 0, R_psi drawn from the same distribution as the controls (an unlearned / drifting reward
                 that is exchangeable with them): promotion = R_psi beats the mixture and all 2n controls
  frozen         R_psi is control 0 (its own initialisation): must never be promoted
  tie_best       R_psi = the population-best control + independent tiny noise (the IUT null holds with equality
                 for that control): measures the alpha/2 component the documented bound '<= 1/(2n+1)' leaves out
  bootstrap: 'tied' (constant, RW's lab) or 'random' (independent random function)

The decision is read with decide(mix=1.0) after every resolved unit (continuous monitoring); 'promoted' = the
first decision 'lower' at any time within N decisions.
Usage: python -I probe_rw_gate_type1.py --src <copy>/cam_live/src --reps 300 --decisions 600 2000 --out out.json
"""
import argparse, json, math, sys, time

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--decisions", type=int, nargs="+", default=[600, 2000])
    ap.add_argument("--n-placebo", type=int, default=20)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--d", type=int, default=6)
    ap.add_argument("--cases", nargs="+", default=["exact_null", "exchangeable", "frozen", "tie_best"])
    ap.add_argument("--bootstrap", nargs="+", default=["tied", "random"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.src)
    import numpy as np
    from cam_live.reward.validity import ProspectiveValidity

    def rand_fn(rng, d, h=16):
        W = rng.normal(size=(h, d)) / math.sqrt(d)
        b = rng.normal(size=h) * 0.5
        v = rng.normal(size=h) * 0.02          # like R_psi's N(0, 0.02) output layer (sign scores are scale-free)
        return lambda X: np.tanh(X @ W.T + b) @ v

    res = {"args": vars(a), "results": []}
    t0 = time.time()
    for case in a.cases:
        for boot in a.bootstrap:
            for N in a.decisions:
                prom, prom_time, beat_mix, pop_best = 0, [], 0, 0
                for rep in range(a.reps):
                    rng = np.random.default_rng(1_000_000 + 7919 * rep + (a.cases.index(case) * 10007 + a.bootstrap.index(boot) * 101 + N) % 100_000)
                    beta = 0.0 if case == "exact_null" else a.beta
                    ctr = [rand_fn(rng, a.d) for _ in range(a.n_placebo)]
                    X = rng.normal(size=(N, a.d))
                    y = beta * X[:, 0] + rng.normal(size=N)
                    P = np.stack([f(X) for f in ctr], 1)             # N x n
                    # population concordance of each function (large independent sample), for diagnostics
                    Xp = rng.normal(size=(4000, a.d)); yp = beta * Xp[:, 0] + rng.normal(size=4000)
                    def popc(fv):
                        i = np.arange(0, 4000, 2)
                        return float(np.mean(np.sign(fv[i] - fv[i + 1]) * np.sign(yp[i] - yp[i + 1])))
                    pc = [popc(f(Xp)) for f in ctr]
                    if case == "frozen":
                        rl = P[:, 0].copy(); pr = pc[0]
                    elif case == "tie_best":
                        j = int(np.argmax(np.abs(pc)))
                        sgn = 1.0 if pc[j] >= 0 else -1.0
                        rl = sgn * P[:, j] + rng.normal(size=N) * 1e-9 * np.std(P[:, j]); pr = abs(pc[j])
                    else:
                        fR = rand_fn(rng, a.d); rl = fR(X); pr = popc(fR(Xp))
                    pop_best += int(pr > max(abs(c) for c in pc))
                    rb = np.zeros(N) if boot == "tied" else rand_fn(rng, a.d)(X)
                    v = ProspectiveValidity(step=0.25, alpha=0.05, n_placebo=a.n_placebo)
                    done = False
                    for i in range(N):
                        v.note(f"e{i}", segment=0, group=f"g{i}", r_bootstrap=float(rb[i]), r_learned=float(rl[i]),
                               ts=float(i), version="v0", r_placebo=[float(x) for x in P[i]])
                        v.resolve(f"e{i}", float(y[i]))
                        if i % 2 == 1:
                            d = v.decide(1.0)
                            if d.action == "lower" and not done:
                                prom += 1; prom_time.append(i + 1); done = True
                                break
                    beat_mix += int(v.up[0].rejected)
                n = a.reps
                p = prom / n
                se = math.sqrt(max(p * (1 - p), 1e-12) / n)
                r = {"case": case, "bootstrap": boot, "decisions": N, "reps": n, "promoted": prom, "rate": p,
                     "rate_95ci": [max(0.0, p - 1.96 * se), p + 1.96 * se],
                     "upper_95_exact_if_zero": (1 - 0.05 ** (1 / n)) if prom == 0 else None,
                     "R_psi_beats_mixture_test": beat_mix, "R_psi_population_best_of_controls": pop_best,
                     "median_decision_of_promotion": (sorted(prom_time)[len(prom_time) // 2] if prom_time else None)}
                res["results"].append(r)
                print(json.dumps(r), flush=True)
    res["seconds"] = time.time() - t0
    json.dump(res, open(a.out, "w"), indent=1)

if __name__ == "__main__":
    main()
