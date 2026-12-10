"""Seed means of runs/kshot_calib.json (K-D probe 1). Prints value and source."""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
src = os.path.join(HERE, "runs", "kshot_calib.json")
d = json.load(open(src))
seeds = sorted(d, key=int)
G = ["d1", "d2", "d3", "late", "h2", "h3", "hmacro", "hlate", "hprim", "h4macro"]
H = ["h2", "h3", "hmacro", "hlate", "hprim", "h4macro"]
print(f"source: {os.path.relpath(src, HERE)}  seeds {seeds}")
for arm in ("egl", "table_egl"):
    gm = {g: np.mean([d[s][arm]["group_means"][g] for s in seeds]) for g in G}
    mn = {g: np.min([d[s][arm]["group_means"][g] for s in seeds]) for g in G}
    cpu = np.mean([d[s][arm]["cpu_s"] for s in seeds])
    al = np.mean([d[s][arm]["align"]["matched_distinct"] for s in seeds])
    print(f"{arm:10s} harness: " + " ".join(f"{g}={gm[g]:.3f}" for g in G) + f" | aligned {al:.1f}/8 | cpu/seed {cpu:.0f}s")
    print(f"{'':10s} min    : " + " ".join(f"{g}={mn[g]:.3f}" for g in G))
    for k in ("1", "2", "4", "8"):
        km = {g: np.mean([d[s][arm]["kshot"][k][g] for s in seeds]) for g in H}
        print(f"{'':10s} k={k}    : " + " ".join(f"{g}={km[g]:.3f}" for g in H))
for k in ("1", "8"):
    km = {g: np.mean([d[s]["true_table_ceiling"][k][g] for s in seeds]) for g in H + ["mean_programs_tied_at_best"]}
    print(f"true-table k={k}: " + " ".join(f"{g}={km[g]:.3f}" for g in km))
