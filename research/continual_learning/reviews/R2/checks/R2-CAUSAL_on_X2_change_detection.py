"""R2-CAUSAL check on X2 (LACE ForkLACE): what triggers a fork, and is a fork a MECHANISM change?

X2 claims (PROPOSAL §2.3 rule 3, Prop. 5, Exp B): novelty does not fork, contradiction forks after ~log(n/alpha)/KL
samples, a recurring regime is recalled within one block, and there were only 4 spurious single-block assignments in
14,400 decisions.  Exp B used only ABRUPT, TOTAL (every cell differs), BLOCK-ALIGNED switches at constant noise 0.1.
Here the assumptions are broken one at a time, mechanisms otherwise unchanged:

  noise_jump      : mechanisms stationary; label noise 0.02 for tasks 0-19, then 0.35 (observation reliability changes,
                    NO mechanism change; DIRECTIVE §15 step 1 says reliability must be checked before versioning)
  noise_bursts    : mechanisms stationary, noise 0.05; every 4th task starts with one block (W=10) of uniformly random
                    labels (sensor glitch)
  partial_f       : at task 20 var-0's mechanism changes on a fraction f of its 27 cells only (f = 0.15, 0.4)
  gradual         : from task 10, one not-yet-changed cell of var-0's table changes per task (27 tasks): slow drift

Methods: X2's ForkLACE modes fork / static / decay (gamma=0.95), X2 hyper-parameters, d=4, 40 tasks x 50 samples,
each task a new input region (X2 Exp B design).  Metrics: contexts per output (true mechanism count = 1 per output
except var-0 in partial/gradual), prequential accuracy against the CURRENT noise-free mechanism, split for var-0 into
changed vs unchanged cells after the change.  Seeds 0,1,2.  Output: R2-CAUSAL_on_X2_change_detection.json/.out
"""
import sys
sys.dont_write_bytecode = True
import json, os, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "proposals", "X2", "proto"))
from world import FactoredWorld          # noqa: E402
from lace_fork import ForkLACE           # noqa: E402

D, T, L = 4, 40, 50


def build_stream(scn, seed, f=None):
    world = FactoredWorld(d=D, K=3, A=3, n_parents=2, noise=0.1, seed=seed)
    rng = np.random.default_rng(seed + 9000)
    base = [t.copy() for t in world.tables]
    ncell = world.n_cells
    order = rng.permutation(ncell)
    changed_cells = set()
    Xs, Ys, Ycs, chg = [], [], [], []
    tabs = [t.copy() for t in base]
    for t in range(T):
        noise = 0.05
        if scn == "noise_jump":
            noise = 0.02 if t < 20 else 0.35
        if scn == "partial" and t == 20:
            k = max(1, int(round(f * ncell)))
            for c in order[:k]:
                tabs[0][c] = (tabs[0][c] + 1 + rng.integers(0, 2)) % 3
                changed_cells.add(int(c))
        if scn == "gradual" and 10 <= t < 10 + ncell:
            c = order[t - 10]
            tabs[0][c] = (tabs[0][c] + 1 + rng.integers(0, 2)) % 3
            changed_cells.add(int(c))
        task = world.sample_task(rng)
        X, _, Yc = world.sample(task, L, rng, tables=tabs)
        flip = rng.random(Yc.shape) < noise
        Y = np.where(flip, rng.integers(0, 3, size=Yc.shape), Yc)
        if scn == "noise_bursts" and t % 4 == 3:
            Y[:10] = rng.integers(0, 3, size=(10, D))
        cell0 = world.cell(X, 0)
        Xs.append(X); Ys.append(Y); Ycs.append(Yc)
        chg.append(np.array([int(c) in changed_cells for c in cell0]))
    return world, np.concatenate(Xs), np.concatenate(Ys), np.concatenate(Ycs), np.concatenate(chg)


def run(scn, seed, mode, f=None):
    world, X, Y, Yc, chg = build_stream(scn, seed, f)
    m = ForkLACE(world.card, D, world.K, mode=mode)
    n = len(X)
    corr = np.zeros((n, D), bool)
    t0 = time.time()
    for i in range(n):
        corr[i] = m.predict_proba(X[i]).argmax(-1) == Yc[i]
        m.observe(X[i], Y[i])
    A = np.array(m.assign_log)
    after = slice(20 * L, n) if scn in ("noise_jump", "partial") else slice(10 * L, n)
    r = dict(scn=scn, f=f, seed=seed, mode=mode, time_s=time.time() - t0, n_contexts=m.n_contexts(),
             acc_all_before=float(corr[: (20 if scn in ("noise_jump", "partial") else 10) * L].mean()),
             acc_all_after=float(corr[after].mean()),
             acc_var0_after=float(corr[after, 0].mean()),
             acc_unaffected_after=float(corr[after, 1:].mean()))
    if scn in ("partial", "gradual"):
        cm = chg[after]
        r["acc_var0_changed_cells_after"] = float(corr[after, 0][cm].mean()) if cm.any() else None
        r["acc_var0_unchanged_cells_after"] = float(corr[after, 0][~cm].mean()) if (~cm).any() else None
        # first block (after the change) that output 0 committed to a context other than context 0
        b0 = (20 if scn == "partial" else 10) * L // 10
        nz = np.flatnonzero(A[b0:, 0] != 0)
        r["fork_delay_blocks_var0"] = int(nz[0]) if len(nz) else None
    # number of context switches per output (churn)
    r["assign_switches"] = [int((np.diff(A[:, j]) != 0).sum()) for j in range(D)]
    return r


def main():
    jobs = [("noise_jump", None), ("noise_bursts", None), ("partial", 0.15), ("partial", 0.4), ("gradual", None)]
    out = dict(config=dict(D=D, T=T, L=L, W=10, beta=0.5, alpha=1.0, gamma=0.95), runs=[])
    for scn, f in jobs:
        for seed in (0, 1, 2):
            for mode in ("fork", "static", "decay"):
                r = run(scn, seed, mode, f)
                out["runs"].append(r)
                print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    summ = {}
    for scn, f in jobs:
        for mode in ("fork", "static", "decay"):
            rs = [r for r in out["runs"] if r["scn"] == scn and r["f"] == f and r["mode"] == mode]
            key = f"{scn}{'' if f is None else '_' + str(f)}|{mode}"
            s = dict(n_contexts=[r["n_contexts"] for r in rs])
            for k in ("acc_all_before", "acc_all_after", "acc_var0_after", "acc_unaffected_after",
                      "acc_var0_changed_cells_after", "acc_var0_unchanged_cells_after"):
                vals = [r[k] for r in rs if r.get(k) is not None]
                if vals:
                    s[k] = [round(float(np.mean(vals)), 3), round(float(np.std(vals)), 3)]
            if scn in ("partial", "gradual"):
                s["fork_delay_blocks_var0"] = [r.get("fork_delay_blocks_var0") for r in rs]
            s["assign_switches"] = [r["assign_switches"] for r in rs]
            summ[key] = s
    out["summary"] = summ
    print(json.dumps(summ, indent=1))
    p = os.path.join(HERE, "R2-CAUSAL_on_X2_change_detection.json")
    json.dump(out, open(p + ".tmp", "w"), indent=1)
    os.replace(p + ".tmp", p)


if __name__ == "__main__":
    main()
