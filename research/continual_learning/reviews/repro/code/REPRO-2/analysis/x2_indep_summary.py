"""REPRO-2 item 5: summarise the independent LACE implementation (x2/indep_lace.py) per variant."""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats import fmt
C = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "x2", "indep"))
for tag, desc in (("k3", "order-3 world, k=3 (matched)"), ("k2", "order-3 world, k=2 (under-specified dictionary)"),
                  ("k3corr", "order-3 world, k=3, within-task input correlation 0.7"),
                  ("k3par3", "order-4 world (3 parents + action), k=3 (A2 analogue)")):
    rs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(C, f"{tag}_s*.json")))]
    if not rs:
        continue
    print(f"\n{tag}: {desc}; seeds {[r['seed'] for r in rs]}")
    for k in ("final_seen", "worst_seen", "heldout_final", "forgetting_mean", "forgetting_max", "min_R_ever_after_learning",
              "novelty_heldout_configs"):
        vals = [r[k] for r in rs]
        print(f"  {k}: {[round(v, 4) for v in vals]}  {fmt(vals, 4)}")
    for t in (1, 2, 5, 10, 100):
        print(f"  heldout@{t}: {fmt([r['heldout_curve'][t - 1] for r in rs], 3)};  structure@{t}: {fmt([r['structure_recovery'][t - 1] for r in rs], 2)}")
    # number of (t, i) cells where accuracy dropped by > 1 pp after first reaching its max
    drops = []
    for r in rs:
        R = np.array(r["R"], float); T = len(R)
        d = 0
        for i in range(T):
            col = R[i:, i]
            d += int(np.sum(np.maximum.accumulate(col) - col > 0.01))
        drops.append(d)
    print(f"  R cells (t>=i) more than 1 pp below the task's running max: {drops} of {T * (T + 1) // 2} per seed")
