"""Post-hoc fairness check: lam sweep for routed blocks on the tuning seed 99 (comp and cigauss), because E4 used the
dense-tuned lam for the routed learner. Output: results/E4_routed_lam_sweep.json."""
from __future__ import annotations

import sys

import common  # noqa: F401
from common import continual_eval, save_json
from exp_generalize import make_stream, tuned
from hdam import RoutedBlockMemory

out = []
for stream in sys.argv[1].split(","):
    st, held, cls = make_stream(stream, 99)
    hp = tuned(stream)["hybrid"]
    for bits in (4, 6):
        for lam in (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0):
            L = RoutedBlockMemory(st.in_dim, st.out_dim, bits, 256, "rff", lam, 99, hp["scale"], cls)
            r = continual_eval(L, st.tasks, held, eval_every=len(st.tasks), diag=False)
            out.append({"stream": stream, "B": 1 << bits, "lam": lam, "acc": r["acc_final"], "held": r["heldout_final"]})
            print(out[-1], flush=True)
            save_json("E4_routed_lam_sweep.json", out)
