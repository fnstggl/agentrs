"""R2-CAUSAL check on X2 (LACE): is the evidence-selected 'mechanism' (MAP parent group) causal or associational?

X2 says (PROPOSAL §3 'not guaranteed', F7) that structure posteriors are predictive, that confounded parent sets
cannot be distinguished, and that the structure 'will be corrected retroactively (exactly) once de-correlating data
arrives'.  X2's own worlds decorrelate inputs by design.  This check measures the size of the effect and tests the
correction claim, for plain LACE and for ForkLACE (does decorrelating data -- an intervention on the INPUT
distribution, mechanism unchanged -- trigger a fork, i.e. get mistaken for a mechanism change?).

World: X2 FactoredWorld d=6 (2 parents + action, 10% noise, 2-of-3 task regions), unchanged mechanisms.  For every
output j whose parents include p (= first parent of output 0) and not q (a non-parent proxy), the training inputs
are confounded: x_q := x_p with prob rho (else drawn from q's region).  Phase 1: 30 tasks x 100 samples confounded.
Phase 2: 10 tasks x 100 samples with x_q independent (decorrelated / 'interventional' inputs).
Tests (clean labels, 3000 samples each): 'obs' = confounded input law; 'do' = x_q drawn independently (do(x_q)).
rho in {0.8, 0.95, 1.0}; seeds 0,1,2.  Output: R2-CAUSAL_on_X2_confound.json/.out
"""
import sys
sys.dont_write_bytecode = True
import json, os, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "proposals", "X2", "proto"))
from world import FactoredWorld   # noqa: E402
from lace import LACE             # noqa: E402
from lace_fork import ForkLACE    # noqa: E402

D = 6


def setup(seed):
    w = FactoredWorld(d=D, K=3, A=3, n_parents=2, noise=0.1, seed=seed)
    p = int(w.parents[0][0])
    q = [v for v in range(D) if v not in set(w.parents[0].tolist())][0]
    affected = [j for j in range(D) if p in w.parents[j] and q not in w.parents[j]]
    return w, p, q, affected


def sample(w, task, n, rng, p, q, rho):
    V, Va = task
    X = np.empty((n, D + 1), dtype=np.int64)
    for i in range(D):
        X[:, i] = rng.choice(V[i], size=n)
    X[:, D] = rng.choice(Va, size=n)
    if rho > 0:
        cp = rng.random(n) < rho
        X[cp, q] = X[cp, p]
    Yc = w.clean_next(X)
    flip = rng.random(Yc.shape) < w.noise
    Y = np.where(flip, rng.integers(0, 3, size=Yc.shape), Yc)
    return X, Y, Yc


def evaluate(m, w, tests, affected, q, p):
    out = {}
    for name, (X, Yc) in tests.items():
        P = m.predict(X) if hasattr(m, "C") else np.stack([m.predict_proba(x).argmax(-1) for x in X])
        out[name] = float((P[:, affected] == Yc[:, affected]).mean())
    if hasattr(m, "map_groups"):
        mg = m.map_groups()
        out["map_uses_proxy_not_parent"] = float(np.mean([(q in mg[j]) and (p not in mg[j]) for j in affected]))
        out["map_is_true"] = float(np.mean([tuple(sorted(mg[j])) == tuple(sorted(list(w.parents[j]) + [D]))
                                            for j in affected]))
    return out


def run(seed, rho):
    w, p, q, affected = setup(seed)
    rng = np.random.default_rng(seed + 777)
    tasks1 = [w.sample_task(rng) for _ in range(30)]
    tasks2 = [w.sample_task(rng) for _ in range(10)]
    ph1 = [sample(w, t, 100, rng, p, q, rho) for t in tasks1]
    ph2 = [sample(w, t, 100, rng, p, q, 0.0) for t in tasks2]
    tt = [w.sample_task(rng) for _ in range(30)]
    obs = [sample(w, t, 100, rng, p, q, rho) for t in tt]
    do = [sample(w, t, 100, rng, p, q, 0.0) for t in tt]
    tests = {"obs": (np.vstack([x for x, _, _ in obs]), np.vstack([c for _, _, c in obs])),
             "do": (np.vstack([x for x, _, _ in do]), np.vstack([c for _, _, c in do]))}
    r = dict(seed=seed, rho=rho, p=p, q=q, affected=affected)
    lace = LACE(w.card, D, w.K, order=3)
    for X, Y, _ in ph1:
        lace.update(X, Y)
    r["lace_after_phase1"] = evaluate(lace, w, tests, affected, q, p)
    for X, Y, _ in ph2:
        lace.update(X, Y)
    r["lace_after_phase2"] = evaluate(lace, w, tests, affected, q, p)
    # ForkLACE: does decorrelation fork?  (subsample of the do-test for speed)
    t0 = time.time()
    fk = ForkLACE(w.card, D, w.K, mode="fork")
    for X, Y, _ in ph1:
        for x, y in zip(X, Y):
            fk.observe(x, y)
    nc1 = fk.n_contexts()
    for X, Y, _ in ph2:
        for x, y in zip(X, Y):
            fk.observe(x, y)
    nc2 = fk.n_contexts()
    sub = {k: (v[0][:600], v[1][:600]) for k, v in tests.items()}
    r["fork_contexts_after_phase1"] = nc1
    r["fork_contexts_after_phase2"] = nc2
    r["fork_after_phase2"] = evaluate(fk, w, sub, affected, q, p)
    r["fork_time_s"] = time.time() - t0
    return r


def main():
    out = dict(config=dict(D=D, phase1="30x100 confounded", phase2="10x100 decorrelated"), runs=[])
    for rho in (0.8, 0.95, 1.0):
        for seed in (0, 1, 2):
            r = run(seed, rho)
            out["runs"].append(r)
            print(json.dumps(r), flush=True)
    summ = {}
    for rho in (0.8, 0.95, 1.0):
        rs = [r for r in out["runs"] if r["rho"] == rho]
        g = lambda a, b: round(float(np.mean([r[a][b] for r in rs])), 3)
        summ[str(rho)] = dict(
            n_affected_outputs=[len(r["affected"]) for r in rs],
            phase1_acc_obs=g("lace_after_phase1", "obs"), phase1_acc_do=g("lace_after_phase1", "do"),
            phase1_map_proxy=g("lace_after_phase1", "map_uses_proxy_not_parent"),
            phase1_map_true=g("lace_after_phase1", "map_is_true"),
            phase2_acc_obs=g("lace_after_phase2", "obs"), phase2_acc_do=g("lace_after_phase2", "do"),
            phase2_map_true=g("lace_after_phase2", "map_is_true"),
            fork_ctx_phase1=[r["fork_contexts_after_phase1"] for r in rs],
            fork_ctx_phase2=[r["fork_contexts_after_phase2"] for r in rs],
            fork_phase2_acc_do=g("fork_after_phase2", "do"))
    out["summary"] = summ
    print(json.dumps(summ, indent=1))
    pth = os.path.join(HERE, "R2-CAUSAL_on_X2_confound.json")
    json.dump(out, open(pth + ".tmp", "w"), indent=1)
    os.replace(pth + ".tmp", pth)


if __name__ == "__main__":
    main()
