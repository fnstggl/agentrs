import json, sys
import numpy as np
EV = sys.argv[1]
TYPES = ("intake", "thermal", "ignition", "mixing", "catalysis")
r = json.load(open(f"{EV}/results.json"))
Z = {t: np.load(f"{EV}/records_{t}.npz") for t in TYPES}
print("cell: VERIFIED | binding boot-only | binding lfc (boot+seed+world) | seed-rule pass | rep status pass")
for t in TYPES:
    for c in ("P1_k1", "P2_k1", "P3_k1", "P4_k1", "P5_k1", "P6_k1"):
        z = Z[t]
        v = (z[f"{c}|verdict"] == 2).mean() * 100
        bo = (z[f"{c}|random:boot"] == 1).mean() * 100
        lf = (z[f"{c}|random:lfc"] == 1).mean() * 100
        sd = (z[f"{c}|random:seeds"] == 1).mean() * 100
        rp = (z[f"{c}|rep"] == 2).mean() * 100
        print(f"{t:9s} {c}: V {v:5.2f} | boot {bo:5.2f} | lfc {lf:5.2f} | seeds {sd:5.1f} | rep {rp:5.2f}")
print()
print("L-cells: target lfc vs boot, and frozen:lfc, joint random&frozen lfc, compare status (rep==2)")
for t in TYPES:
    for c in ("L-P1_random", "L-P4_random", "L-P1_wait_only", "L-P4_wait_only", "L-P1_contingency_shuffled_replay", "L-P4_contingency_shuffled_replay", "G-P1_random", "G-P4_random", "G-P1_wait_only", "G-P4_wait_only"):
        z = Z[t]
        tgt = c.split("_", 1)[1]
        n = len(z[f"{c}|i"])
        lf = (z[f"{c}|{tgt}:lfc"] == 1)
        bo = (z[f"{c}|{tgt}:boot"] == 1)
        fz = (z[f"{c}|frozen:lfc"] == 1)
        rp = (z[f"{c}|rep"] == 2)
        extra = f" frozen-lfc {100*fz.mean():5.2f} joint(rand&froz) {100*(lf&fz).mean():5.2f}" if tgt == "random" else ""
        print(f"{t:9s} {c:34s} n={n:5d} lfc {100*lf.mean():5.2f} boot {100*bo.mean():5.2f} status-pass {100*rp.mean():5.2f}{extra}")
