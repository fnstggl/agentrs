"""R2-CAP check on X2: does T1 (order invariance / joint equivalence of an additive fold) extend to the forking
variant used for contradiction (lace_fork.py, Exp B)?

T1 covers sigma = sum_t s(z_t).  With forking, each block is added to a context chosen by a sequential MAP decision
that depends on the statistics accumulated so far, so the persistent state is sum over blocks of s(block) placed in a
history-dependent slot.  Test: X2's ForkLACE (read-only import), d = 6, 40 tasks x 100 samples, mechanisms of vars 0,1
switch A -> B at task 20 (as Exp B); feed the SAME blocks (W = 10) forward and in reversed order.  Compare the multiset
of per-output context count tables (matched greedily by L1 distance, so context labels do not matter), the number of
contexts, and the number of samples whose context assignment differs from the ground-truth regime.  Control: plain
additive LACE (mode='static') forward vs reversed must be identical.  3 seeds.  Run: taskset -c 49, ~1 CPU-min.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "../../../proposals/X2/proto")))
from world import FactoredWorld  # noqa: E402
from lace_fork import ForkLACE  # noqa: E402


def feed(mode, X, Y, card, d):
    m = ForkLACE(card, d, 3, mode=mode)
    for x, y in zip(X, Y):
        m.observe(x, y)
    return m


def match_l1(ctx_a, ctx_b):
    """Greedy matching of context tables; returns total L1 distance (unmatched tables count fully)."""
    a, b = [c.copy() for c in ctx_a if c.sum() > 0], [c.copy() for c in ctx_b if c.sum() > 0]
    tot = 0.0
    while a and b:
        best = min(((np.abs(x - y).sum(), i, j) for i, x in enumerate(a) for j, y in enumerate(b)))
        tot += best[0]
        a.pop(best[1]); b.pop(best[2])
    return tot + sum(c.sum() for c in a) + sum(c.sum() for c in b)


def main():
    out = {"check": "R2-CAP_on_X2_fork_order", "runs": []}
    for seed in (0, 1, 2):
        w = FactoredWorld(d=6, K=3, A=3, n_parents=2, noise=0.1, seed=seed)
        tabs = {"A": w.tables, "B": w.new_regime([0, 1], seed=seed + 777)}
        rng = np.random.default_rng(seed + 2000)
        Xs, Ys, R = [], [], []
        for t in range(40):
            reg = "A" if t < 20 else "B"
            X, Y, _ = w.sample(w.sample_task(rng), 100, rng, tables=tabs[reg])
            Xs.append(X); Ys.append(Y); R += [reg] * 100
        X, Y = np.vstack(Xs), np.vstack(Ys)
        nb = len(X) // 10
        rev = np.concatenate([np.arange(b * 10, b * 10 + 10) for b in range(nb)[::-1]])   # same blocks, reversed
        row = {"seed": seed}
        for mode in ("static", "fork"):
            f = feed(mode, X, Y, w.card, w.d)
            r = feed(mode, X[rev], Y[rev], w.card, w.d)
            l1 = [match_l1(f.ctx[j], r.ctx[j]) for j in range(w.d)]
            row[mode] = {"contexts_fwd": f.n_contexts(), "contexts_rev": r.n_contexts(),
                         "matched_L1_count_distance_per_output": l1,
                         "total_counts_per_output": float(np.sum(f.ctx[0][0]) if mode == "static" else
                                                          sum(c.sum() for c in f.ctx[0])),
                         "state_identical_up_to_context_labels": bool(all(v == 0 for v in l1))}
        out["runs"].append(row)
        print(f"seed {seed}: static identical {row['static']['state_identical_up_to_context_labels']} | fork contexts "
              f"fwd {row['fork']['contexts_fwd']} rev {row['fork']['contexts_rev']}; matched L1 distance per output "
              f"{row['fork']['matched_L1_count_distance_per_output']} (of {row['fork']['total_counts_per_output']:.0f} "
              f"counts/output); identical up to labels {row['fork']['state_identical_up_to_context_labels']}", flush=True)
    base = os.path.join(HERE, "R2-CAP_on_X2_fork_order")
    with open(base + ".json.tmp", "w") as fo:
        json.dump(out, fo, indent=1)
    os.replace(base + ".json.tmp", base + ".json")


if __name__ == "__main__":
    main()
