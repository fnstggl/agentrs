"""WS-REV3: cam60 versus cam (adapter 5.0), side by side and as a between-arm difference (never pooled), on held-out
worlds: return, ep_len and REACT attempts, per checkpoint; plus a small-S sensitivity of the 1e6 upper bounds.
Usage: python -I c60_between_arms.py <crucible6/src>"""
import hashlib, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, sys.argv[1])
from crucible6.evalx.l1a2 import hierarchical_replicates      # noqa: E402
from crucible6.benchmarks.statistical_analysis import bootstrap_ci  # noqa: E402
from scipy import stats  # noqa: E402

RUNS = Path("/workspace/crucible6-runs/exp/phase2/runs")
TYPES = ("intake", "thermal", "ignition", "mixing", "catalysis")


def evals(run):
    lines = (RUNS / run / "run_record.jsonl").read_bytes().splitlines()
    recs = [json.loads(x) for x in lines]
    assert all(recs[i]["prev_sha256"] == hashlib.sha256(lines[i - 1]).hexdigest() for i in range(1, len(recs)))
    return [r for r in recs if r["record_type"] == "evaluation"]


E = {a: {s: evals(f"{a}-s{s}") for s in (0, 1, 2)} for a in ("cam60", "cam", "random")}


def mat(a, tgt, metric, set_name="heldout", mt=None):
    rows = []
    for s in (0, 1, 2):
        ev = [x for x in E[a][s] if tgt in (x.get("targets") or [])][0]
        rows.append([w["metrics"][metric] for w in ev["per_world"]
                     if w["world_id"].startswith(set_name + "|") and (mt is None or w["mtype"] == mt)])
    return np.asarray(rows, np.float64)


def diff_ci(x, y, stream):
    r = hierarchical_replicates({"a": x, "b": y}, 2000, stream)
    return bootstrap_ci(r["a"] - r["b"])


print("held-out, per checkpoint: arm level and vs its own init (per seed); cam60 - cam difference with CI")
for metric in ("return", "ep_len", "react_tries", "react_ok"):
    for tgt in (100000, 300000, 1000000):
        out = []
        for a in ("cam", "cam60"):
            x, x0 = mat(a, tgt, metric), mat(a, 0, metric)
            out.append((a, x.mean(), (x - x0).mean(), [round(v, 3) for v in (x - x0).mean(1)]))
        xa, xb = mat("cam60", tgt, metric), mat("cam", tgt, metric)
        ga = mat("cam60", tgt, metric) - mat("cam60", 0, metric)
        gb = mat("cam", tgt, metric) - mat("cam", 0, metric)
        print(f"{metric:12s} @{tgt:>7d}: " + "; ".join(f"{a} {m:.3f} (vs init {d:+.3f} {ps})" for a, m, d, ps in out)
              + f" | cam60-cam level {xa.mean() - xb.mean():+.3f} {np.round(diff_ci(xa, xb, f'rev3/{metric}/{tgt}/lvl'), 3)}"
              + f" | gain diff {ga.mean() - gb.mean():+.3f} {np.round(diff_ci(ga, gb, f'rev3/{metric}/{tgt}/gain'), 3)}")

print("\nsmall-S sensitivity of the cam60@1e6 caused-minus-random upper bounds (report: bootstrap CI95 upper <= 0.036)")
print("  (i) hierarchical bootstrap (driver); (ii) seed-level t interval (3 seed means minus random's mean, t_2);")
print("  (iii) normal interval with the bootstrap's seed-variance component inflated by S/(S-1) = 1.5")
rng = np.random.default_rng(7)
for mt in TYPES:
    x, xr = mat("cam60", 1000000, "caused", mt=mt), mat("random", 0, "caused", mt=mt)
    d_seed = x.mean(1) - xr.mean()
    m = d_seed.mean()
    t_ub = m + stats.t.ppf(0.975, 2) * d_seed.std(ddof=1) / np.sqrt(3)
    # variance components of the difference by bootstrap: seeds only (worlds fixed) / worlds only (seeds fixed)
    n = 4000
    W = x.shape[1]
    vs = np.var([x[rng.integers(0, 3, 3)].mean() - xr[rng.integers(0, 3, 3)].mean() for _ in range(n)])
    vw = np.var([(lambda w: x[:, w].mean() - xr[:, w].mean())(rng.integers(0, W, W)) for _ in range(n)])
    n_ub = m + 1.96 * np.sqrt(1.5 * vs + vw)
    b = diff_ci(x, xr, f"phase2/cam60@1000000/heldout/caused/{mt}/vr")
    print(f"  {mt:9s} delta {m:+.4f}  (i) {b[1]:+.4f}  (ii) {t_ub:+.4f}  (iii) {n_ub:+.4f}")

print("\nheld-out return vs init at 1e6, seed-level t interval (3 paired seed means):")
for a in ("cam60", "cam"):
    d = (mat(a, 1000000, "return") - mat(a, 0, "return")).mean(1)
    h = stats.t.ppf(0.975, 2) * d.std(ddof=1) / np.sqrt(3)
    print(f"  {a}: {d.mean():+.4f} [{d.mean() - h:+.4f}, {d.mean() + h:+.4f}]  seeds {np.round(d, 4)}")
