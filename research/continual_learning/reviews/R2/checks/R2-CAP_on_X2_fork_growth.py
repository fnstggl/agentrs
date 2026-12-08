"""R2-CAP check on X2 context forking (lace_fork.py, Exp B / E6 / C-X2-10) at ~1,000 task shifts.

Questions: does the number of contexts (each = a full copy of the output's candidate statistics over ALL dictionary
groups) stay proportional to genuine regimes, or does it grow with experience (spurious forks) and with the number
of shifts?  How does the active compute per block grow with the number of contexts?  X2 reports 4 spurious
single-block assignments in 14,400 decisions over 80 tasks and "contexts grow without bound unless merged" (F5c);
no merging is implemented.

X2's ForkLACE (read-only import), d = 6, W = 10, alpha = 1, observe-only (predict-then-learn is 25 ms/sample),
three streams of T tasks x 100 samples (each task a new 2-of-3 region, 10% label noise, as in Exp B):
  stationary   no mechanism ever changes
  recurring    mechanisms of vars 0,1 alternate A/B every 10 tasks (T/10 shifts, 2 regimes)
  fresh        every 10 tasks vars 0,1 get a NEW random mechanism (T/10 shifts, T/10 regimes, none recurs)
Logged per 50 tasks: contexts per output, blocks committed to non-dominant contexts, commit CPU per block,
persistent statistic size (dense as implemented: contexts x N_features x K float64; lazy: nonzero rows).
Final accuracy on 300 fresh samples of the current regime (affected vs unaffected outputs).
Usage: taskset -c 49 python R2-CAP_on_X2_fork_growth.py <stream> <T> <seed>
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "../../../proposals/X2/proto")))
from world import FactoredWorld  # noqa: E402
from lace_fork import ForkLACE  # noqa: E402


def main():
    stream = sys.argv[1] if len(sys.argv) > 1 else "stationary"
    T = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    w = FactoredWorld(d=6, K=3, A=3, n_parents=2, noise=0.1, seed=seed)
    tabs_A = w.tables
    tabs_B = w.new_regime([0, 1], seed=seed + 777)
    rng = np.random.default_rng(seed + 2000)
    m = ForkLACE(w.card, w.d, w.K, mode="fork")
    regime_id, cur_tabs = 0, tabs_A
    log, t0 = [], time.time()
    commit_cpu, n_commits = 0.0, 0
    orig_commit = m._commit

    def timed_commit():
        nonlocal commit_cpu, n_commits
        c0 = time.process_time(); orig_commit(); commit_cpu += time.process_time() - c0; n_commits += 1
    m._commit = timed_commit
    blk_cpu_window, blk_window = 0.0, 0
    for t in range(T):
        if t > 0 and t % 10 == 0 and stream != "stationary":
            if stream == "recurring":
                cur_tabs = tabs_B if (t // 10) % 2 == 1 else tabs_A
            else:
                regime_id += 1
                cur_tabs = w.new_regime([0, 1], seed=seed + 10_000 + regime_id)
        X, Y, _ = w.sample(w.sample_task(rng), 100, rng, tables=cur_tabs)
        c_before, n_before = commit_cpu, n_commits
        for x, y in zip(X, Y):
            m.observe(x, y)
        blk_cpu_window += commit_cpu - c_before; blk_window += n_commits - n_before
        if (t + 1) % 50 == 0 or t + 1 == T:
            nctx = m.n_contexts()
            nonmain = []
            for j in range(m.d_out):
                nb = np.array(m.nblk[j])
                nonmain.append(int(nb.sum() - nb.max()))
            dense_bytes = int(sum(len(c) for c in m.ctx) * m.D.N * m.K * 8)
            lazy_rows = int(sum((C.sum(-1) > 0).sum() for cs in m.ctx for C in cs))
            log.append({"task": t + 1, "contexts": nctx, "blocks_in_nondominant_ctx": nonmain,
                        "commit_cpu_ms_per_block": 1e3 * blk_cpu_window / max(blk_window, 1),
                        "dense_stat_bytes": dense_bytes, "lazy_nonzero_feature_rows": lazy_rows,
                        "wall_s": time.time() - t0})
            blk_cpu_window, blk_window = 0.0, 0
            r = log[-1]
            print(f"[{stream} s{seed}] task {t+1}: contexts {nctx} nondominant-blocks {nonmain} "
                  f"commit {r['commit_cpu_ms_per_block']:.2f} ms/block dense {dense_bytes/1e6:.2f} MB "
                  f"lazy rows {lazy_rows:,} ({r['wall_s']:.0f}s)", flush=True)
    # final accuracy on the current regime (predict uses the context of the last committed block)
    Xe, _, Yc = w.sample(w.sample_task(rng), 300, rng, tables=cur_tabs)
    P = np.stack([m.predict_proba(x).argmax(-1) for x in Xe])
    acc = (P == Yc)
    out = {"check": "R2-CAP_on_X2_fork_growth", "stream": stream, "T": T, "seed": seed,
           "n_shifts": 0 if stream == "stationary" else (T - 1) // 10, "log": log,
           "final_acc_affected": float(acc[:, :2].mean()), "final_acc_unaffected": float(acc[:, 2:].mean()),
           "n_features_per_context": int(m.D.N), "K": m.K, "wall_s": time.time() - t0}
    print(f"final acc affected {out['final_acc_affected']:.3f} unaffected {out['final_acc_unaffected']:.3f}")
    base = os.path.join(HERE, f"R2-CAP_on_X2_fork_growth_{stream}_T{T}_s{seed}")
    with open(base + ".json.tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(base + ".json.tmp", base + ".json")


if __name__ == "__main__":
    main()
