"""WS-REV Phase 2 review: independent recomputation of headline numbers from the run records (not via the driver).
Exact check: the driver's bootstrap (evalx.l1a2.hierarchical_replicates, same stream labels, 2,000 reps, percentile).
Independent check: my own two-way bootstrap (numpy, seeds and worlds resampled, worlds shared across compared arms)."""
import json, glob, os, sys, hashlib
import numpy as np
sys.path.insert(0, sys.argv[1])
from crucible6.evalx.l1a2 import hierarchical_replicates
ROOT = "/workspace/crucible6-runs/exp/phase2/runs"
MT = ("intake", "thermal", "ignition", "mixing", "catalysis")
summ = json.load(open(sys.argv[2]))

def evals(run):
    return [json.loads(l) for l in open(f"{ROOT}/{run}/run_record.jsonl") if '"record_type": "evaluation"' in l or '"record_type":"evaluation"' in l]

EV = {}
for d in sorted(glob.glob(f"{ROOT}/*-s[0-9]")):
    run = os.path.basename(d); arm, s = run.rsplit("-s", 1)
    EV.setdefault(arm, {})[int(s)] = [r for r in evals(run) if r["record_type"] == "evaluation"]

def at(arm, tgt):
    out = {}
    for s, evs in EV[arm].items():
        e = [x for x in evs if tgt in (x.get("targets") or [])]
        if e: out[s] = e[0]
    return out

def mat(evd, set_name, met, mt=None):
    rows = []
    for s in sorted(evd):
        pw = [w for w in evd[s]["per_world"] if w["world_id"].split("|")[0] == set_name and (mt is None or w["mtype"] == mt)]
        rows.append([np.nan if w["metrics"][met] is None else w["metrics"][met] for w in pw])
    return np.asarray(rows, float)

def fill(x):
    if np.isnan(x).any():
        col = np.nanmean(x, 0); x = np.where(np.isnan(x), np.where(np.isnan(col), 0, col)[None], x)
    return x

def exact_ci(scores, stream):
    reps = hierarchical_replicates({k: fill(v) for k, v in scores.items()}, 2000, stream)
    return reps

def pct(r):
    return [float(v) for v in np.percentile(r, [2.5, 97.5])]

def my_boot(a, b=None, n=4000, seed=0):
    """Independent: resample worlds (shared) and seeds (per arm) with numpy; returns CI of mean(a) [- mean(b)]."""
    rng = np.random.default_rng(seed)
    a = fill(a); b = None if b is None else fill(b)
    W = a.shape[1]; out = np.empty(n)
    for i in range(n):
        w = rng.integers(0, W, W)
        va = a[rng.integers(0, a.shape[0], a.shape[0])][:, w].mean()
        vb = 0.0 if b is None else b[rng.integers(0, b.shape[0], b.shape[0])][:, w].mean()
        out[i] = va - vb
    return pct(out)

def row(arm, tgt, set_name, met, mt=None):
    ev = at(arm, tgt); x = mat(ev, set_name, met, mt)
    label = f"{arm}@{tgt}/{set_name}/{met}" + (f"/{mt}" if mt else "")
    r = {"mean": float(np.nanmean(x)), "per_seed": [round(float(np.nanmean(v)), 4) for v in x], "W": x.shape[1]}
    r["ci_exact"] = pct(exact_ci({"x": x}, f"phase2/{label}")["x"])
    r["ci_mine"] = my_boot(x)
    if arm != "random":
        xr = mat(at("random", 0), set_name, met, mt)
        reps = exact_ci({"a": x, "b": xr}, f"phase2/{label}/vr")
        r["vs_random"] = float(np.nanmean(x) - np.nanmean(xr)); r["vs_random_ci_exact"] = pct(reps["a"] - reps["b"])
        r["vs_random_ci_mine"] = my_boot(x, xr, seed=1)
    if tgt != 0:
        x0 = mat(at(arm, 0), set_name, met, mt); d = x - x0
        r["vs_init"] = float(np.nanmean(d)); r["vs_init_per_seed"] = [round(float(np.nanmean(v)), 4) for v in d]
        r["vs_init_ci_exact"] = pct(exact_ci({"d": d}, f"phase2/{label}/vi")["d"]); r["vs_init_ci_mine"] = my_boot(d, seed=2)
    return r

def fmt(v):
    return json.dumps(v, default=lambda o: round(o, 4))

checks = [("random", 1000000, "heldout", "return", None), ("cam", 1000000, "heldout", "return", None),
          ("ppo", 10000000, "heldout", "return", None), ("ppo", 10000000, "familiar", "return", None),
          ("ppo", 10000000, "heldout", "ep_len", None), ("wm_dreamer", 1000000, "heldout", "return", None),
          ("wm_dreamer", 300000, "heldout", "return", None), ("ppo_icm", 1000000, "heldout", "return", None),
          ("ppo_icm", 1000000, "heldout", "caused", "thermal"), ("ppo", 10000000, "familiar", "return", "ignition"),
          ("ppo", 10000000, "heldout", "return", "ignition")]
for c in checks:
    r = row(*c)
    key = f"{c[0]}@{c[1]}"; m = c[3] + (f"/{c[4]}" if c[4] else "")
    rep = summ["comparisons_headline"].get(key, {}).get(c[2], {}).get(m) or {}
    same = (abs(rep.get("mean", np.nan) - r["mean"]) < 1e-12, rep.get("ci95") == r["ci_exact"] if rep.get("ci95") else None,
            (rep.get("vs_init_paired") or {}).get("ci95") == r.get("vs_init_ci_exact") if r.get("vs_init_ci_exact") else None,
            (rep.get("vs_random") or {}).get("ci95") == r.get("vs_random_ci_exact") if r.get("vs_random_ci_exact") else None)
    print(c, fmt(r), "| equals summary.json (mean, ci, vs_init ci, vs_random ci):", same)

# every screen (heldout caused - random, CI95 lo > 0.05) and the largest excess compatible with the data (CI95 hi)
print("\nSCREEN: arm, target, type -> excess [CI95] (exact stream)")
worst_hi = []
for arm in sorted(EV):
    if arm == "random": continue
    tg = sorted({t for s in EV[arm].values() for e in s for t in (e.get("targets") or [])})
    for tgt in tg:
        ev = at(arm, tgt)
        if len(ev) < 2: continue
        for mt in MT:
            x = mat(ev, "heldout", "caused", mt); xr = mat(at("random", 0), "heldout", "caused", mt)
            label = f"{arm}@{tgt}/heldout/caused/{mt}"
            reps = exact_ci({"a": x, "b": xr}, f"phase2/{label}/vr"); ci = pct(reps["a"] - reps["b"])
            if ci[0] > 0.05: print("  SCREEN PASS", arm, tgt, mt, ci)
            if tgt == max(tg): worst_hi.append((round(ci[1], 3), arm, tgt, mt, round(float(np.nanmean(x) - np.nanmean(xr)), 3)))
print("no screen pass printed above means none passes")
print("largest excess over random compatible with the data at each arm's final checkpoint (CI95 hi), worst first:")
for w in sorted(worst_hi, reverse=True): print("  ", w)
# learns at all at the final checkpoint
print("\nLEARNS AT ALL (final checkpoint, heldout return vs init):")
for arm in sorted(EV):
    tg = sorted({t for s in EV[arm].values() for e in s for t in (e.get("targets") or [])})
    ev = at(arm, tg[-1])
    if len(ev) < 2: print("  ", arm, "fewer than 2 seeds at", tg[-1]); continue
    r = row(arm, tg[-1], "heldout", "return")
    ok = r["vs_init_ci_exact"][0] > 0 and all(v > 0 for v in r["vs_init_per_seed"])
    print("  ", arm, tg[-1], round(r["vs_init"], 4), [round(v, 4) for v in r["vs_init_ci_exact"]], r["vs_init_per_seed"], "PASS" if ok else "no",
          "| summary:", summ["learns_at_all"].get(arm, {}).get("pass"))
    for tgt in tg[1:-1]:
        if len(at(arm, tgt)) >= 2:
            rr = row(arm, tgt, "heldout", "return")
            if rr["vs_init_ci_exact"][0] > 0 and all(v > 0 for v in rr["vs_init_per_seed"]):
                print("       would pass at intermediate target", tgt, round(rr["vs_init"], 4), [round(v, 4) for v in rr["vs_init_ci_exact"]])
