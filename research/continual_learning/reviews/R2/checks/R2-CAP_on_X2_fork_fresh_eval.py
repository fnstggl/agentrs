"""R2-CAP follow-up on X2 forks: in a stream of NEVER-recurring regimes, the context count stopped at 7 per affected
output after ~6 regimes (R2-CAP_on_X2_fork_growth_fresh_T1000_s0: final current-regime accuracy on the affected
outputs 0.437 vs 1.000 unaffected).  Is the bounded context count bought by losing plasticity (new regimes averaged
into old "junk" contexts)?

X2's ForkLACE (read-only import), d = 6, every 10 tasks (1,000 samples) variables 0,1 get a NEW random mechanism
(X2's new_regime: differs from the previous table on every cell), 10% label noise, 100 samples per task.
At the end of regimes 1, 2, 3, 5, 8, 10, 20, 50, 100: contexts per output and accuracy on 300 fresh samples of the
CURRENT regime (affected / unaffected outputs; the pending block is empty at task boundaries so the prediction uses
the context of the last committed block).  Modes: fork (X2's contradiction rule) and decay (X2's exponential-decay
baseline, gamma = 0.95 per block) as the plasticity reference.
Usage: taskset -c 49 python R2-CAP_on_X2_fork_fresh_eval.py <mode> <seed> [T]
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

EVAL_REGIMES = {1, 2, 3, 5, 8, 10, 20, 50, 100}


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "fork"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    T = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    w = FactoredWorld(d=6, K=3, A=3, n_parents=2, noise=0.1, seed=seed)
    rng = np.random.default_rng(seed + 2000)
    erng = np.random.default_rng(seed + 99)
    m = ForkLACE(w.card, w.d, w.K, mode=mode)
    cur, regime, log, t0 = w.tables, 1, [], time.time()
    for t in range(T):
        if t > 0 and t % 10 == 0:
            regime += 1
            cur = w.new_regime([0, 1], seed=seed + 10_000 + regime)
        X, Y, _ = w.sample(w.sample_task(rng), 100, rng, tables=cur)
        for x, y in zip(X, Y):
            m.observe(x, y)
        if (t + 1) % 10 == 0 and regime in EVAL_REGIMES:
            Xe, _, Yc = w.sample(w.sample_task(erng), 300, erng, tables=cur)
            P = np.stack([m.predict_proba(x).argmax(-1) for x in Xe])
            acc = P == Yc
            log.append({"regime": regime, "task": t + 1, "contexts": m.n_contexts(),
                        "acc_affected": float(acc[:, :2].mean()), "acc_unaffected": float(acc[:, 2:].mean()),
                        "wall_s": time.time() - t0})
            r = log[-1]
            print(f"[{mode} s{seed}] end of regime {regime:3d}: contexts {r['contexts']} acc affected "
                  f"{r['acc_affected']:.3f} unaffected {r['acc_unaffected']:.3f} ({r['wall_s']:.0f}s)", flush=True)
    out = {"check": "R2-CAP_on_X2_fork_fresh_eval", "mode": mode, "seed": seed, "T": T, "log": log}
    base = os.path.join(HERE, f"R2-CAP_on_X2_fork_fresh_eval_{mode}_s{seed}")
    with open(base + ".json.tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(base + ".json.tmp", base + ".json")


if __name__ == "__main__":
    main()
