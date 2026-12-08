"""R2-CAUSAL check on X2 (LACE ForkLACE): hidden recurring mechanisms (DIRECTIVE Part 5 §25 E-B4 style).

Question: when a finite library of mechanism versions recurs WITHOUT identities or boundaries, does LACE's
per-output context forking (a) allocate one context per true version (learned count vs true count), (b) keep
contexts pure, (c) reuse a context when a version recurs (fast recovery) instead of forking a duplicate, and (d) how
sensitive is this to block mis-alignment of switches and to label noise?

World: X2's own FactoredWorld (proto/world.py), d=4 ternary variables + ternary action, 2 parents, unchanged code.
Variables 0 and 1 each have M=3 hidden versions (v0 = base tables, v1/v2 = X2's own new_regime redraws); at the start
of every task each affected variable independently switches to a uniformly drawn OTHER version with prob p_switch.
Variables 2, 3 never change (true count 1). Each task is also a new input region (X2's 2-of-3 subsets), as in X2 Exp B.
Learner: X2's ForkLACE (proto/lace_fork.py) with X2's hyper-parameters (beta=0.5, alpha=1, W=10, top=8), unchanged.

Configs: aligned (task length 50 = 5 blocks of W=10) vs misaligned (task length 55: switches fall inside blocks),
label noise 0.1 (X2's value) vs 0.3.  Seeds 0,1,2.  Output: R2-CAUSAL_on_X2_recurring.json (+ .out = stdout).
Run: cd research/continual_learning && taskset -c 50 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
     /workspace/venvs/clr/bin/python reviews/R2/checks/R2-CAUSAL_on_X2_recurring.py
"""
import sys
sys.dont_write_bytecode = True          # never write __pycache__ into another team's directory
import json, os, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "proposals", "X2", "proto"))
from world import FactoredWorld          # noqa: E402  (X2 code, read-only)
from lace_fork import ForkLACE           # noqa: E402

M = 3
AFF = (0, 1)


def make_versions(world, seed):
    vers = [world.tables]
    for k in range(1, M):
        vers.append(world.new_regime(list(AFF), seed=seed + 777 * k))
    dis = {}
    for j in AFF:
        for a in range(M):
            for b in range(a + 1, M):
                dis[f"var{j}_v{a}v{b}"] = float((vers[a][j] != vers[b][j]).mean())
    return vers, dis


def run(seed, L, noise, T, p_switch, d=4):
    world = FactoredWorld(d=d, K=3, A=3, n_parents=2, noise=noise, seed=seed)
    vers, dis = make_versions(world, seed)
    rng = np.random.default_rng(seed + 5000)
    cur = {j: 0 for j in AFF}
    X_all, Y_all, Yc_all, V_all, starts = [], [], [], [], []
    for t in range(T):
        if t > 0:
            for j in AFF:
                if rng.random() < p_switch:
                    cur[j] = int((cur[j] + rng.integers(1, M)) % M)
        tabs = [vers[0][i].copy() for i in range(d)]
        for j in AFF:
            tabs[j] = vers[cur[j]][j]
        task = world.sample_task(rng)
        X, Y, Yc = world.sample(task, L, rng, tables=tabs)
        X_all.append(X); Y_all.append(Y); Yc_all.append(Yc)
        V_all.append(np.tile([cur[j] for j in AFF], (L, 1)))
        starts.append(t * L)
    X = np.concatenate(X_all); Y = np.concatenate(Y_all); Yc = np.concatenate(Yc_all); V = np.concatenate(V_all)
    n = len(X)
    m = ForkLACE(world.card, d, world.K, mode="fork")
    corr = np.zeros((n, d), bool)
    t0 = time.time()
    for i in range(n):
        corr[i] = m.predict_proba(X[i]).argmax(-1) == Yc[i]
        m.observe(X[i], Y[i])
    el = time.time() - t0
    A = np.array(m.assign_log)                      # (n_blocks, d) context per output per committed block
    nb = len(A)
    res = dict(seed=seed, L=L, noise=noise, T=T, n=n, time_s=el, version_disagreement=dis,
               n_contexts=m.n_contexts(), true_versions_visited=[int(len(set(V[:, k]))) for k in range(len(AFF))])
    per = {}
    for k, j in enumerate(AFF):
        # block -> majority true version (blocks may straddle a switch when misaligned)
        bv = np.array([np.bincount(V[b * 10:(b + 1) * 10, k], minlength=M).argmax() for b in range(nb)])
        straddle = np.array([len(set(V[b * 10:(b + 1) * 10, k])) > 1 for b in range(nb)])
        ctxs = A[:, j]
        C = np.zeros((int(ctxs.max()) + 1, M), int)
        for c, v in zip(ctxs, bv):
            C[c, v] += 1
        purity = float(C.max(1).sum() / C.sum())
        small = int((C.sum(1) <= 2).sum())           # contexts holding <= 2 blocks (spurious / junk)
        covered = int(len(set(C.argmax(1)[C.sum(1) > 2])))
        dup = int((C.sum(1) > 2).sum() - covered)    # extra non-junk contexts for an already-covered version
        # switch events at task starts
        ev_first, ev_rec = [], []
        seen = {int(V[0, k])}
        for s in starts[1:]:
            if V[s, k] != V[s - 1, k]:
                acc20 = float(corr[s:s + 20, j].mean())
                (ev_rec if int(V[s, k]) in seen else ev_first).append(acc20)
                seen.add(int(V[s, k]))
        per[f"var{j}"] = dict(contingency_ctx_x_version=C.tolist(), purity=purity, n_ctx=int(C.shape[0]),
                              junk_ctx_le2_blocks=small, versions_covered=covered, duplicate_ctx=dup,
                              straddling_blocks=int(straddle.sum()),
                              first20_after_first_exposure=float(np.mean(ev_first)) if ev_first else None,
                              first20_after_recurrence=float(np.mean(ev_rec)) if ev_rec else None,
                              n_first=len(ev_first), n_recur=len(ev_rec))
    res["affected"] = per
    res["unaffected_n_contexts"] = [m.n_contexts()[j] for j in range(d) if j not in AFF]
    res["preq_acc_affected"] = float(corr[:, list(AFF)].mean())
    res["preq_acc_unaffected"] = float(corr[:, [j for j in range(d) if j not in AFF]].mean())
    return res


def main():
    T = int(os.environ.get("R2C_T", 60))
    cfgs = [("aligned_n0.1", 50, 0.1), ("misaligned_n0.1", 55, 0.1), ("aligned_n0.3", 50, 0.3)]
    out = dict(config=dict(T=T, p_switch=0.5, d=4, M=M, W=10, beta=0.5, alpha=1.0), runs=[])
    for name, L, noise in cfgs:
        for seed in (0, 1, 2):
            r = run(seed, L, noise, T, 0.5)
            r["cfg"] = name
            out["runs"].append(r)
            a = r["affected"]
            print(name, seed, "ctx/output", r["n_contexts"], "visited", r["true_versions_visited"],
                  {k: (v["n_ctx"], round(v["purity"], 3), v["junk_ctx_le2_blocks"], v["duplicate_ctx"],
                       None if v["first20_after_recurrence"] is None else round(v["first20_after_recurrence"], 3),
                       None if v["first20_after_first_exposure"] is None else round(v["first20_after_first_exposure"], 3))
                   for k, v in a.items()},
                  f"preq aff {r['preq_acc_affected']:.3f} unaff {r['preq_acc_unaffected']:.3f} {r['time_s']:.0f}s",
                  flush=True)
    # summary per config
    summ = {}
    for name, _, _ in cfgs:
        rs = [r for r in out["runs"] if r["cfg"] == name]
        vals = lambda key: [r["affected"][v][key] for r in rs for v in r["affected"]]
        summ[name] = dict(
            ctx_per_affected_output_mean=float(np.mean(vals("n_ctx"))),
            true_versions_per_affected_output=float(np.mean([x for r in rs for x in r["true_versions_visited"]])),
            purity_mean=float(np.mean(vals("purity"))),
            junk_ctx_mean=float(np.mean(vals("junk_ctx_le2_blocks"))),
            duplicate_ctx_mean=float(np.mean(vals("duplicate_ctx"))),
            first20_after_recurrence=float(np.nanmean([x if x is not None else np.nan for x in vals("first20_after_recurrence")])),
            unaffected_ctx=[x for r in rs for x in r["unaffected_n_contexts"]],
            preq_aff=float(np.mean([r["preq_acc_affected"] for r in rs])))
    out["summary"] = summ
    print(json.dumps(summ, indent=1))
    p = os.path.join(HERE, "R2-CAUSAL_on_X2_recurring.json")
    tmp = p + ".tmp"
    json.dump(out, open(tmp, "w"), indent=1)
    os.replace(tmp, p)


if __name__ == "__main__":
    main()
