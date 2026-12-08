"""R2-CAUSAL check on X3 (VFML): causal mechanism or predictive association?  And does a STATIONARY hidden confounder
get mistaken for mechanism change (spurious versions)?

X3 calls its modules causal mechanisms and plans through them under the planner's own interventions (actions chosen
by CEM, states it drives into new combinations).  Its guarantees assume A1 (factored Markov transitions with all
variables observed) and its test world uses exogenous OU actions; the 'hidden' stress test hid a PARENT, not a common
cause.  This check uses the independently written IMPL-W causal world (src/clr/worlds.py, not designed by X3 or by
this reviewer) with one hidden AR(1) confounder h that drives two observed children, configured so that every true
observed parent set has size <= 2 (X3's in-degree bound): n_par_state=1 + one action parent, smooth mechanism types
only (linear / saturating / gated) to limit misspecification.  Mechanisms are STATIONARY (one variant, no shifts):
the true number of mechanism versions is exactly 1 per variable.

Data regimes (2,000 sequential transitions, observed state reset to U(-1,1) every 25 steps, h keeps evolving):
  explore        : X3's own OU exploration actions, no state interventions (X3's data regime)
  observational  : IMPL-W's fixed state-feedback behaviour policy (actions confounded with states)
  interventional : uniform actions and do(s_j = U(-2,2)) on each observed variable w.p. 0.5 (IMPL-W regime)
Control world: same family seed with n_hidden=0 (no confounder), explore regime.
Learners: X3's FML (MechLibrary, v2 rule, all X3 defaults) and JointRidge (spawn=False), unchanged code.
Metrics: modules per variable (truth 1); MAP parent set of the active version vs truth (spurious state parents);
finite-difference sensitivity of the prediction to each non-parent state variable (share of total sensitivity);
R^2 of next-state prediction on (a) held-out same-regime transitions, (b) 'do_marginal': each observed column of
held-out same-regime states permuted independently (in-support marginals, correlations broken, h independent),
(c) 'do_uniform': s ~ U(-1.5,1.5)^n, a ~ U(-1,1)^2 (IMPL-W's do() evaluation law).  Seeds 0,1.
Output: R2-CAUSAL_on_X3_confounder.json/.out
"""
import sys
sys.dont_write_bytecode = True
import json, os, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "proposals", "X3", "proto"))
sys.path.insert(0, os.path.join(ROOT, "src"))
from fml import MechLibrary                       # noqa: E402  (X3 code)
from mechworld import OUExplorer                  # noqa: E402
from clr.worlds import WorldSpec, WorldFamily, behaviour_policy   # noqa: E402  (IMPL-W code)

torch.set_num_threads(1)
N_TRAIN, N_TEST = 2000, 1500
SMOOTH = ("linear", "saturating", "gated", "saturating", "linear", "gated", "saturating", "linear")


def family(seed, hidden):
    return WorldFamily(WorldSpec(n_state=6, n_action=2, n_hidden=1 if hidden else 0, hidden_fanout=2, n_par_state=1,
                                 p_action_parent=1.0, seed=seed, mech_types=SMOOTH))


def stream(fam, mech, regime, n, rng):
    nobs = fam.n
    S = fam.sample_init(1, rng, "init")
    pol = OUExplorer(rng) if regime == "explore" else None
    beh = behaviour_policy(fam, seed=int(rng.integers(2 ** 31))) if regime == "observational" else None
    Xs, As, Ys, H = [], [], [], []
    for t in range(n):
        if t % 25 == 0:
            S[:, :nobs] = rng.uniform(-1, 1, (1, nobs))
        if regime == "explore":
            A = pol()[None]
        elif regime == "observational":
            A = beh(S[:, :nobs], rng)
        else:
            A = rng.uniform(-1, 1, (1, fam.m))
            m = rng.random(nobs) < 0.5
            S[0, :nobs] = np.where(m, rng.uniform(-2, 2, nobs), S[0, :nobs])
        Sn = fam.step(mech, S, A, rng)
        Xs.append(S[0, :nobs].copy()); As.append(A[0].copy()); Ys.append(Sn[0, :nobs].copy())
        H.append(S[0, nobs:].copy())
        S = Sn
    return np.array(Xs), np.array(As), np.array(Ys), np.array(H)


def r2(P, Y):
    return [float(1 - ((P[:, j] - Y[:, j]) ** 2).mean() / Y[:, j].var()) for j in range(Y.shape[1])]


def evaluate(lib, fam, mech, test, rng):
    X, A, Y, _ = test
    nobs = fam.n
    out = {"obs": r2(lib.predict(X, A), Y)}
    # do_marginal: permute columns independently; h from its stationary law; next state from the true dynamics
    Xp = np.stack([rng.permutation(X[:, j]) for j in range(nobs)], 1)
    Ap = np.stack([rng.permutation(A[:, j]) for j in range(A.shape[1])], 1)
    Sf = fam.sample_init(len(X), rng, "init"); Sf[:, :nobs] = Xp
    out["do_marginal"] = r2(lib.predict(Xp, Ap), fam.step(mech, Sf, Ap, rng)[:, :nobs])
    Su = fam.sample_init(len(X), rng, "in"); Au = rng.uniform(-1, 1, (len(X), fam.m))
    out["do_uniform"] = r2(lib.predict(Su[:, :nobs], Au), fam.step(mech, Su, Au, rng)[:, :nobs])
    # finite-difference sensitivity on do_uniform states
    eps = 0.05
    base = lib.predict(Su[:, :nobs], Au)
    sens = np.zeros((nobs, nobs))
    for k in range(nobs):
        Sk = Su[:, :nobs].copy(); Sk[:, k] += eps
        sens[k] = np.abs(lib.predict(Sk, Au) - base).mean(0) / eps
    truth = fam.parent_sets(include_self=True)
    nonpar = np.array([[k not in truth[j] for j in range(nobs)] for k in range(nobs)])
    out["sensitivity"] = sens.tolist()
    out["nonparent_sensitivity_share"] = float(sens[nonpar].sum() / sens.sum())
    out["max_nonparent_sensitivity"] = float(sens[nonpar].max())
    return out


def run(seed, hidden, regime, learner):
    fam = family(seed, hidden)
    rng = np.random.default_rng(1000 * seed + 7)
    mech = fam.random_variant(rng)
    tr = stream(fam, mech, regime, N_TRAIN, np.random.default_rng(seed * 100 + 1))
    te = stream(fam, mech, regime, N_TEST, np.random.default_rng(seed * 100 + 2))
    lib = MechLibrary(J=6, A=2, cp_decide=True, name="FML") if learner == "FML" else \
        MechLibrary(J=6, A=2, spawn=False, name="JointRidge")
    t0 = time.time()
    for x, a, y in zip(tr[0], tr[1], tr[2]):
        lib.observe(x, a, y)
    ev = evaluate(lib, fam, mech, te, np.random.default_rng(seed * 100 + 3))
    truth = fam.parent_sets(include_self=True)
    maps = []
    for gi in range(6):
        c = lib._post(gi, lib.active[gi])
        maps.append(list(lib.sets[int(np.argmax(c["logw"][:, 0]))]))
    spurious = [sorted(set(maps[j]) - set(truth[j])) for j in range(6)]
    hc = fam.hidden_children[0] if hidden else []
    corr = np.corrcoef(tr[0].T)
    res = dict(seed=seed, hidden=hidden, regime=regime, learner=learner, time_s=time.time() - t0,
               modules_per_var=lib.modules_per_group(),
               events={k: sum(1 for e in lib.events if e[2] == k) for k in ("spawn", "switch", "merge")},
               true_parents_state=[[p for p in truth[j] if p < 6] for j in range(6)], map_parents=maps,
               spurious_parents=spurious, n_vars_with_spurious_parent=int(sum(1 for s in spurious if s)),
               hidden_children=hc, train_state_abs_corr_mean=float(np.abs(corr[np.triu_indices(6, 1)]).mean()),
               **{f"r2_{k}": v for k, v in ev.items() if k in ("obs", "do_marginal", "do_uniform")},
               nonparent_sensitivity_share=ev["nonparent_sensitivity_share"],
               max_nonparent_sensitivity=ev["max_nonparent_sensitivity"], sensitivity=ev["sensitivity"])
    for k in ("obs", "do_marginal", "do_uniform"):
        v = res[f"r2_{k}"]
        res[f"r2_{k}_mean"] = float(np.mean(v))
        if hc:
            res[f"r2_{k}_hidden_children"] = float(np.mean([v[j] for j in hc]))
            res[f"r2_{k}_others"] = float(np.mean([v[j] for j in range(6) if j not in hc]))
    return res


def main():
    jobs = [(True, "explore"), (True, "observational"), (True, "interventional"), (False, "explore")]
    out = dict(config=dict(N_TRAIN=N_TRAIN, N_TEST=N_TEST, mech_types=SMOOTH), runs=[])
    for seed in (0, 1):
        for hidden, regime in jobs:
            for learner in ("FML", "JointRidge"):
                r = run(seed, hidden, regime, learner)
                out["runs"].append(r)
                show = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
                        if k not in ("sensitivity", "r2_obs", "r2_do_marginal", "r2_do_uniform")}
                print(json.dumps(show), flush=True)
    summ = {}
    for hidden, regime in jobs:
        for learner in ("FML", "JointRidge"):
            rs = [r for r in out["runs"] if r["hidden"] == hidden and r["regime"] == regime and r["learner"] == learner]
            key = f"{'hidden' if hidden else 'nohidden'}|{regime}|{learner}"
            s = dict(modules=[sum(r["modules_per_var"]) for r in rs],
                     vars_with_spurious_parent=[r["n_vars_with_spurious_parent"] for r in rs],
                     nonparent_sens_share=[round(r["nonparent_sensitivity_share"], 3) for r in rs])
            for k in ("obs", "do_marginal", "do_uniform"):
                s[f"r2_{k}"] = [round(r[f"r2_{k}_mean"], 3) for r in rs]
                if hidden:
                    s[f"r2_{k}_hidden_children"] = [round(r[f"r2_{k}_hidden_children"], 3) for r in rs]
            summ[key] = s
    out["summary"] = summ
    print(json.dumps(summ, indent=1))
    p = os.path.join(HERE, "R2-CAUSAL_on_X3_confounder.json")
    json.dump(out, open(p + ".tmp", "w"), indent=1)
    os.replace(p + ".tmp", p)


if __name__ == "__main__":
    main()
