"""Tune the hand-designed baselines' hyperparameters on a family (default: the META-TRAINING family = permuted MNIST,
5 tasks, hidden 50, seeds 1000-1005), by the same anytime-average-accuracy criterion the ES meta-objective uses.
Usage: python run_tune.py [family] [hidden] [seed0] [nseeds] [tag] [grid: full | oracle]
"oracle" = re-tuning ON A TEST FAMILY (dev seeds 500+, disjoint from meta-test seeds 0-2): ft, ewc, si, er (equal bytes)."""
import json, sys, time
import numpy as np
import blab

fam = sys.argv[1] if len(sys.argv) > 1 else "perm5"
hidden = int(sys.argv[2]) if len(sys.argv) > 2 else 50
seed0 = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
ns = int(sys.argv[4]) if len(sys.argv) > 4 else 6
tag = sys.argv[5] if len(sys.argv) > 5 else "metatrain"
b, d, n = blab.FAMILIES[fam]
streams = [b(seed0 + i) for i in range(ns)]
P = d * hidden + hidden + hidden * n + n
eq = blab.equal_bytes_items(P, 3, d)
grid = [("ft", {"lr": lr}) for lr in (3e-4, 1e-3, 2e-3, 3e-3)]
grid += [("l2", {"lr": lr, "lam": lam}) for lr in (1e-3, 2e-3, 3e-3) for lam in (1e-3, 1e-2, 1e-1, 1.0)]
grid += [("ewc", {"lr": lr, "lam": lam}) for lr in (1e-3, 2e-3, 3e-3) for lam in (1e1, 1e2, 1e3, 1e4, 1e5)]
grid += [("si", {"lr": lr, "lam": c}) for lr in (1e-3, 2e-3, 3e-3) for c in (0.01, 0.1, 1.0, 10.0, 100.0)]
grid += [("er", {"lr": lr, "buf": eq}) for lr in (1e-3, 2e-3, 3e-3, 5e-3)]
grid += [("er", {"lr": lr, "buf": 100}) for lr in (1e-3, 2e-3, 3e-3, 5e-3)]
if (sys.argv[6] if len(sys.argv) > 6 else "full") == "oracle":
    grid = [g for g in grid if g[0] in ("ft", "ewc", "si") or (g[0] == "er" and g[1]["buf"] == eq)]
t0 = time.process_time()
rows = []
for m, hp in grid:
    vals = [blab.anytime_acc(blab.run_stream(s, d, n, m, hp, seed=i, hidden=hidden, buf_items=hp.get("buf", 0))["A"])
            for i, s in enumerate(streams)]
    rows.append({"method": m, "hp": hp, "anytime": float(np.mean(vals)), "sd": float(np.std(vals))})
    print(m, hp, round(rows[-1]["anytime"], 4), flush=True)
best = {}
for r in rows:
    key = r["method"] if r["method"] != "er" else f"er{r['hp']['buf']}"
    if key not in best or r["anytime"] > best[key]["anytime"]:
        best[key] = r
out = {"family": fam, "hidden": hidden, "seeds": list(range(seed0, seed0 + ns)), "rows": rows, "best": best,
       "equal_bytes_items": eq, "cpu_s": time.process_time() - t0}
json.dump(out, open(f"runs/tune_{tag}_{fam}_h{hidden}.json", "w"), indent=1)
print("BEST", {k: (v["hp"], round(v["anytime"], 4)) for k, v in best.items()}, "cpu", round(out["cpu_s"]))
