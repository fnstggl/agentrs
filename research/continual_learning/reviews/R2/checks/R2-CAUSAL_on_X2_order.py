"""R2-CAUSAL check on X2: does the order invariance / joint-training equivalence of T1 survive context forking?

X2 T1 (verified bitwise for plain LACE in check_exact.py): an additive state is invariant to the order of the stream.
X2 also states (§2.3 rule 3) that a mis-assigned block 'can be moved exactly' because statistics form a group, and
(§0, Q7) that every model state is reproducible from the log.  ForkLACE's block->context assignment, however, is a
greedy online MAP decision that depends on the state built so far; no re-assignment procedure exists in the prototype.
So the PARTITION of the evidence into contexts -- i.e. what the learner believes the mechanisms are -- may depend on
the order in which the same blocks arrive.  This check feeds the SAME multiset of blocks (an A/B regime stream as in
X2 Exp B, d=4, 40 tasks x 50 samples, 10% noise, block size W=10) to ForkLACE and to plain LACE in three task orders
(forward, reversed, a fixed shuffle of tasks) and compares: contexts per output; the context-conditional predictions
on a probe set (for every context, the prediction of each context of the other run that agrees most with it); and the
summed statistics (which must be identical: the multiset is the same).  Seeds 0,1,2.
Output: R2-CAUSAL_on_X2_order.json/.out
"""
import sys
sys.dont_write_bytecode = True
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "proposals", "X2", "proto"))
from world import FactoredWorld   # noqa: E402
from lace_fork import ForkLACE    # noqa: E402
from lace import LACE             # noqa: E402

D, L, T = 4, 50, 40
PH = [(0, 15, "A"), (15, 25, "B"), (25, 35, "A"), (35, 40, "B")]


def ctx_pred(m, j, c, Xp):
    C = m.ctx[j][c]; S = m.S[j][c]
    from scipy.special import logsumexp
    logw = S - logsumexp(S)
    gs = np.argsort(-logw)[: m.top]
    w = np.exp(logw[gs]); w /= w.sum()
    F = m.D.all_cells(Xp)
    P = np.zeros((len(Xp), m.K))
    for wk, g in zip(w, gs):
        cnt = C[F[:, g]]
        P += wk * (cnt + m.beta) / (cnt.sum(-1, keepdims=True) + m.K * m.beta)
    return P.argmax(-1)


def main():
    out = dict(config=dict(D=D, L=L, T=T, phases=PH), runs=[])
    for seed in (0, 1, 2):
        w = FactoredWorld(d=D, K=3, A=3, n_parents=2, noise=0.1, seed=seed)
        tabs = {"A": w.tables, "B": w.new_regime([0, 1], seed=seed + 777)}
        rng = np.random.default_rng(seed + 2000)
        tasks = []
        for a, b, reg in PH:
            for t in range(a, b):
                X, Y, _ = w.sample(w.sample_task(rng), L, rng, tables=tabs[reg])
                tasks.append((X, Y, reg))
        Xp = np.stack([rng.integers(0, 3, size=600) for _ in range(D)] + [rng.integers(0, 3, size=600)], 1)
        truthA = w.clean_next(Xp, tabs["A"]); truthB = w.clean_next(Xp, tabs["B"])
        orders = {"forward": list(range(T)), "reversed": list(range(T))[::-1],
                  "shuffled": list(np.random.default_rng(seed + 31).permutation(T))}
        runs = {}
        for name, od in orders.items():
            fk = ForkLACE(w.card, D, w.K, mode="fork")
            pl = LACE(w.card, D, w.K, order=3)
            for i in od:
                X, Y, _ = tasks[i]
                pl.update(X, Y)
                for x, y in zip(X, Y):
                    fk.observe(x, y)
            # per output: context-conditional predictions and their match to the true regimes
            per = []
            for j in range(D):
                preds = [ctx_pred(fk, j, c, Xp) for c in range(len(fk.ctx[j]))]
                per.append(dict(n_ctx=len(preds), blocks=[int(b) for b in fk.nblk[j]],
                                accA=[float((p == truthA[:, j]).mean()) for p in preds],
                                accB=[float((p == truthB[:, j]).mean()) for p in preds], preds=preds))
            tot = sum(c for c in fk.ctx[0])   # summed statistics of output 0 over contexts
            runs[name] = dict(per=per, plain_pred=pl.predict(Xp), sum_ctx0=tot, plainC=pl.C)
        base = runs["forward"]
        rec = dict(seed=seed)
        for name, r in runs.items():
            rec[name] = dict(n_ctx=[p["n_ctx"] for p in r["per"]], blocks=[p["blocks"] for p in r["per"]],
                             best_accA=[max(p["accA"]) for p in r["per"]],
                             best_accB=[max(p["accB"]) for p in r["per"]],
                             plain_identical_to_forward=bool(np.array_equal(r["plainC"], base["plainC"])),
                             summed_fork_stats_equal_forward=bool(np.array_equal(r["sum_ctx0"], base["sum_ctx0"])))
            # for each output: fraction of probe predictions that differ between the best-matching contexts
            diffs = []
            for j in range(D):
                dj = []
                for pa in r["per"][j]["preds"]:
                    dj.append(min(float((pa != pb).mean()) for pb in base["per"][j]["preds"]))
                diffs.append(max(dj))
            rec[name]["max_ctx_pred_mismatch_vs_forward"] = diffs
        out["runs"].append(rec)
        print(json.dumps(rec), flush=True)
    p = os.path.join(HERE, "R2-CAUSAL_on_X2_order.json")
    json.dump(out, open(p + ".tmp", "w"), indent=1)
    os.replace(p + ".tmp", p)


if __name__ == "__main__":
    main()
