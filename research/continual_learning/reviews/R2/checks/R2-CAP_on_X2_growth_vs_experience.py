"""R2-CAP check on X2 (LACE): does the persistent candidate statistic grow with mechanisms x cells, or with experience?

X2 claim (PROPOSAL.md §0, §2.4, C-X2-7): the stored statistics are "bounded by the dictionary, saturating once the
reachable cells are visited"; LACE "grows with the number of mechanisms x cells, not with experience or tasks".
LACE stores, for EVERY candidate group S (|S| <= k) -- not only for the mechanisms -- the counts of every visited cell
of S, for every output j and value v (X2's own accounting: visited_cells x d_out x K, lace.py:state_size).

This script counts instantiated cells exactly (first-visit times per group, independent re-implementation of the
mixed-radix cell index of lace.py:ConjunctiveDict.cells) for four input schemas, as a function of the number of
samples n, and compares the persistent statistic with (a) the raw experience ledger n*(V+d_out) (= what a replay /
kNN learner stores) and (b) the active model (d_out mechanism tables).

Schemas
  A  X2's own Exp-A world (10 ternary state vars + ternary action, task = 2-of-3 value subsets), order 3
  B  same layout, cardinality 10 per variable (K = 10)                                                , order 3
  C  8 continuous variables, each quantised at R = 3 resolutions (4, 16, 64 bins) = 24 dictionary variables
     (X2 §2.1: "continuous variables quantised at R fixed resolutions, each resolution a variable"), order 3;
     outputs real-valued -> 3 sufficient numbers (n, sum y, sum y^2) per cell and output
  D  X2's world plus one entity-identifier variable (Zipf(1.1) over 10^5 ids), order 3

Run: taskset -c 46, 1 thread, ~1-2 CPU-min.  Output: R2-CAP_on_X2_growth_vs_experience.json / .out
"""
import itertools
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
X2 = os.path.abspath(os.path.join(HERE, "../../../proposals/X2/proto"))
sys.path.insert(0, X2)
from world import FactoredWorld  # noqa: E402  (read-only import of X2's world generator)

CKPTS = [1_000, 3_000, 10_000, 30_000, 100_000, 300_000]
NMAX = CKPTS[-1]


def groups_upto(V, k, exclude=None):
    gs = [g for r in range(k + 1) for g in itertools.combinations(range(V), r)]
    if exclude is not None:
        gs = [g for g in gs if not exclude(g)]
    return gs


def first_visits(X, card, groups):
    """For every group: sorted array of first-visit sample indices of its cells (one entry per visited cell)."""
    out = []
    for g in groups:
        if len(g) == 0:
            out.append(np.array([0]))
            continue
        idx = np.zeros(len(X), dtype=np.int64)
        for v in g:
            idx = idx * int(card[v]) + X[:, v]
        _, first = np.unique(idx, return_index=True)
        out.append(np.sort(first))
    return out


def analyse(name, X, card, d_out, K_stat, groups, mech_cells, note):
    t0 = time.time()
    fv = first_visits(X, card, groups)
    V = X.shape[1]
    total_cells = int(sum(int(np.prod([card[v] for v in g])) if g else 1 for g in groups))
    rows = []
    for n in CKPTS:
        cells = int(sum(np.searchsorted(f, n, side="left") for f in fv))
        stats = cells * d_out * K_stat
        ledger = n * (V + d_out)
        rows.append({"n": n, "instantiated_cells": cells, "stored_stat_numbers": stats,
                     "raw_ledger_numbers": ledger, "stat_over_ledger": stats / ledger})
    # local log-log growth exponent of stored statistics vs n
    for a, b in zip(rows[:-1], rows[1:]):
        b["growth_exponent_vs_prev"] = float(np.log(b["stored_stat_numbers"] / a["stored_stat_numbers"]) /
                                             np.log(b["n"] / a["n"]))
    res = {"schema": name, "note": note, "V_dictionary_vars": V, "d_out": d_out, "numbers_per_cell_output": K_stat,
           "n_groups": len(groups), "dictionary_cells_total": total_cells,
           "dense_stat_numbers": total_cells * d_out * K_stat,
           "active_model_numbers": mech_cells * d_out * K_stat, "rows": rows, "time_s": time.time() - t0}
    return res


def schema_A(seed):
    w = FactoredWorld(d=10, K=3, A=3, n_parents=2, noise=0.1, seed=seed)
    rng = np.random.default_rng(seed + 1000)
    Xs = []
    for _ in range(NMAX // 100):
        X, _, _ = w.sample(w.sample_task(rng), 100, rng)
        Xs.append(X)
    X = np.vstack(Xs)
    return analyse("A_x2_world_ternary", X, w.card, w.d, 3, groups_upto(X.shape[1], 3), 27,
                   "X2 Exp-A world, 1 task = 100 samples")


def schema_B(seed):
    rng = np.random.default_rng(seed)
    card = np.array([10] * 11)
    X = rng.integers(0, 10, size=(NMAX, 11))
    return analyse("B_card10", X, card, 10, 10, groups_upto(11, 3), 1000,
                   "11 variables of cardinality 10, K=10 output values")


def schema_C(seed):
    rng = np.random.default_rng(seed)
    nv, res = 8, [4, 16, 64]
    # correlated continuous inputs (a smooth latent factor), as in any physical state
    Z = rng.standard_normal((NMAX, 3))
    L = rng.standard_normal((3, nv)) * 0.6
    U = Z @ L + 0.8 * rng.standard_normal((NMAX, nv))
    from scipy.stats import norm
    U = norm.cdf(U / np.sqrt((L ** 2).sum(0) + 0.64))
    cols, card, owner = [], [], []
    for i in range(nv):
        for r in res:
            cols.append(np.minimum((U[:, i] * r).astype(np.int64), r - 1))
            card.append(r); owner.append(i)
    X = np.stack(cols, 1)
    card = np.array(card)
    full = analyse("C_continuous_R3", X, card, nv, 3, groups_upto(X.shape[1], 3), 64 ** 3,
                   "8 continuous vars x 3 resolutions (4/16/64 bins), real-valued outputs (n, sum y, sum y^2)")
    # favourable variant: forbid groups that contain two resolutions of the same variable
    excl = lambda g: len({owner[v] for v in g}) < len(g)  # noqa: E731
    lean = analyse("C_continuous_R3_no_same_var_groups", X, card, nv, 3,
                   groups_upto(X.shape[1], 3, exclude=excl), 64 ** 3,
                   "as C but groups never combine two resolutions of one variable (favourable to LACE)")
    return [full, lean]


def schema_D(seed):
    w = FactoredWorld(d=10, K=3, A=3, n_parents=2, noise=0.1, seed=seed)
    rng = np.random.default_rng(seed + 1000)
    Xs = []
    for _ in range(NMAX // 100):
        X, _, _ = w.sample(w.sample_task(rng), 100, rng)
        Xs.append(X)
    X = np.vstack(Xs)
    nid = 100_000
    p = 1.0 / np.arange(1, nid + 1) ** 1.1
    p /= p.sum()
    ids = rng.choice(nid, size=NMAX, p=p)
    X = np.concatenate([X, ids[:, None]], 1)
    card = np.concatenate([w.card, [nid]])
    return analyse("D_x2_world_plus_entity_id", X, card, w.d, 3, groups_upto(X.shape[1], 3), 27,
                   "X2 world + one Zipf(1.1) entity-id variable over 1e5 ids (e.g. object / user / file id)")


def main():
    t0 = time.time()
    out = {"check": "R2-CAP_on_X2_growth_vs_experience", "ckpts": CKPTS, "results": []}
    for f in (schema_A, schema_B, schema_C, schema_D):
        r = f(0)
        out["results"].extend(r if isinstance(r, list) else [r])
    out["time_s"] = time.time() - t0
    lines = []
    for r in out["results"]:
        lines.append(f"== {r['schema']}: V={r['V_dictionary_vars']} groups={r['n_groups']} d_out={r['d_out']} "
                     f"dictionary cells={r['dictionary_cells_total']:,} dense stats={r['dense_stat_numbers']:,} "
                     f"active model={r['active_model_numbers']:,}")
        for row in r["rows"]:
            lines.append(f"   n={row['n']:>7,}  cells={row['instantiated_cells']:>11,}  stats={row['stored_stat_numbers']:>14,}"
                         f"  ledger={row['raw_ledger_numbers']:>11,}  stats/ledger={row['stat_over_ledger']:8.2f}"
                         f"  slope={row.get('growth_exponent_vs_prev', float('nan')):.2f}")
    txt = "\n".join(lines)
    print(txt)
    base = os.path.join(HERE, "R2-CAP_on_X2_growth_vs_experience")
    tmp = base + ".json.tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1)
    os.replace(tmp, base + ".json")
    with open(base + ".out", "w") as f:
        f.write(txt + f"\n(total {out['time_s']:.1f}s)\n")


if __name__ == "__main__":
    main()
