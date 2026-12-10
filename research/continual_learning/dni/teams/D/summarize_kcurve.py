"""Seed-mean held-out scores vs k from runs/kcurve_*.json (markdown)."""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
print("| arm | preset | k | h2 | h3 | hmacro | hlate | hprim | h4macro |")
print("|---|---|---|---|---|---|---|---|---|")
for p in sorted(glob.glob(os.path.join(HERE, "runs", "kcurve_*.json"))):
    d = json.load(open(p))
    ks = sorted({int(k) for s in d["per_seed"].values() for k in s})
    for k in ks:
        row = [np.mean([s[str(k)][g] for s in d["per_seed"].values()]) for g in
               ("h2", "h3", "hmacro", "hlate", "hprim", "h4macro")]
        print(f"| {d['arm']} | {d['preset']} | {k} | " + " | ".join(f"{v:.3f}" for v in row) + " |")
