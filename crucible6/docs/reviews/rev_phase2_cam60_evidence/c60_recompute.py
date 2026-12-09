"""WS-REV3: recompute the cam60 headline numbers of PHASE2_PILOT.md section 5 from the raw run records.

Reads /workspace/crucible6-runs/exp/phase2/runs/<run>/run_record.jsonl directly (json + hashlib; no telemetry
loader, no driver code). Two bootstraps per quantity:
  (a) "lib": crucible6.evalx.l1a2.hierarchical_replicates + bootstrap_ci with the driver's stream labels (should
      equal summary.json to float precision if the driver did what its text says);
  (b) "own": an independent numpy two-way bootstrap (worlds resampled once and shared by the arms compared, seeds
      resampled per arm), 4,000 resamples, fixed seed.
Usage: python -I c60_recompute.py <crucible6/src> <results/summary.json>
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np

SRC, SUMMARY = sys.argv[1], sys.argv[2]
sys.path.insert(0, SRC)
from crucible6.evalx.l1a2 import hierarchical_replicates      # noqa: E402
from crucible6.benchmarks.statistical_analysis import bootstrap_ci  # noqa: E402

RUNS = Path("/workspace/crucible6-runs/exp/phase2/runs")
TYPES = ("intake", "thermal", "ignition", "mixing", "catalysis")
S = json.load(open(SUMMARY))
FULL = None
RNG = np.random.default_rng(20261209)


def load(run):
    lines = (RUNS / run / "run_record.jsonl").read_bytes().splitlines()
    recs = [json.loads(x) for x in lines]
    ok = all(r["seq"] == i for i, r in enumerate(recs)) and recs[0]["prev_sha256"] == "0" * 64 and all(
        recs[i]["prev_sha256"] == hashlib.sha256(lines[i - 1]).hexdigest() for i in range(1, len(recs)))
    return recs, ok


ARMS = {}
for arm in ("cam60", "random", "cam"):
    ARMS[arm] = {}
    for s in (0, 1, 2):
        recs, ok = load(f"{arm}-s{s}")
        assert ok, f"chain broken {arm}-s{s}"
        ARMS[arm][s] = [r for r in recs if r["record_type"] == "evaluation"]


def ev_at(arm, tgt):
    out = {}
    for s, evs in ARMS[arm].items():
        e = [x for x in evs if tgt in (x.get("targets") or [])]
        if e:
            out[s] = e[0]
    return out


WORLD_ORDER = {}


def mat(arm, tgt, set_name, metric, mt=None):
    rows, order = [], None
    for s, ev in sorted(ev_at(arm, tgt).items()):
        pw = [w for w in ev["per_world"] if w["world_id"].split("|")[0] == set_name and (mt is None or w["mtype"] == mt)]
        ids = [w["world_id"] for w in pw]
        order = order or ids
        assert ids == order, "world order differs between seeds"
        rows.append([np.nan if w["metrics"][metric] is None else w["metrics"][metric] for w in pw])
    key = (set_name, mt)
    WORLD_ORDER.setdefault(key, order)
    assert WORLD_ORDER[key] == order, f"world order differs between arms/targets for {key}"
    x = np.asarray(rows, np.float64)
    if np.isnan(x).any():
        col = np.nanmean(x, axis=0)
        x = np.where(np.isnan(x), np.where(np.isnan(col), 0.0, col)[None, :], x)
    return x


def lib_ci(scores, stream):
    reps = hierarchical_replicates(scores, 2000, stream)
    return reps


def own_reps(mats, n=4000):
    W = mats[0].shape[1]
    out = [np.empty(n) for _ in mats]
    for i in range(n):
        w = RNG.integers(0, W, W)
        for j, x in enumerate(mats):
            si = RNG.integers(0, x.shape[0], x.shape[0])
            out[j][i] = x[np.ix_(si, w)].mean()
    return out


def pct(r):
    return [float(v) for v in np.percentile(r, [2.5, 97.5])]


ROWS = []


def report(name, mean, per_seed, ci_lib, ci_own, ref):
    d = None
    if ref is not None:
        d = max(abs(mean - ref["mean"]), *(abs(a - b) for a, b in zip(ci_lib, ref["ci95"])))
    ROWS.append(dict(q=name, mean=mean, per_seed=per_seed, ci_lib=ci_lib, ci_own=ci_own,
                     summary=ref, max_abs_diff_vs_summary=d))
    print(f"{name:52s} {mean:+.4f} lib[{ci_lib[0]:+.4f},{ci_lib[1]:+.4f}] own[{ci_own[0]:+.4f},{ci_own[1]:+.4f}] "
          f"seeds {['%+.4f' % v for v in per_seed]}" + (f"  |diff vs summary| {d:.1e}" if d is not None else "  (no summary entry)"))


def level(arm, tgt, set_name, metric, mt=None):
    x = mat(arm, tgt, set_name, metric, mt)
    label = f"{arm}@{tgt}/{set_name}/{metric}" + (f"/{mt}" if mt else "")
    r = lib_ci({"x": x}, f"phase2/{label}")["x"]
    (o,) = own_reps([x])
    c = S["comparisons_headline"].get(f"{arm}@{tgt}", {}).get(set_name, {}).get(metric + (f"/{mt}" if mt else ""))
    ref = {"mean": c["mean"], "ci95": c["ci95"]} if c else None
    report(label, float(np.mean(x)), [float(v) for v in x.mean(1)], bootstrap_ci(r), pct(o), ref)
    return x, c


def vs_init(arm, tgt, set_name, metric, mt=None):
    x, x0 = mat(arm, tgt, set_name, metric, mt), mat(arm, 0, set_name, metric, mt)
    d = x - x0
    label = f"{arm}@{tgt}/{set_name}/{metric}" + (f"/{mt}" if mt else "")
    r = lib_ci({"d": d}, f"phase2/{label}/vi")["d"]
    (o,) = own_reps([d])
    c = S["comparisons_headline"].get(f"{arm}@{tgt}", {}).get(set_name, {}).get(metric + (f"/{mt}" if mt else ""))
    ref = None
    if c and "vs_init_paired" in c:
        ref = {"mean": c["vs_init_paired"]["delta"], "ci95": c["vs_init_paired"]["ci95"]}
    ci = bootstrap_ci(r)
    report(label + " vs init", float(np.mean(d)), [float(v) for v in d.mean(1)], ci, pct(o), ref)
    return ci, [float(v) for v in d.mean(1)]


def vs_random(arm, tgt, set_name, metric, mt=None):
    x, xr = mat(arm, tgt, set_name, metric, mt), mat("random", 0, set_name, metric, mt)
    label = f"{arm}@{tgt}/{set_name}/{metric}" + (f"/{mt}" if mt else "")
    reps = lib_ci({"a": x, "b": xr}, f"phase2/{label}/vr")
    r = reps["a"] - reps["b"]
    oa, ob = own_reps([x, xr])
    c = S["comparisons_headline"].get(f"{arm}@{tgt}", {}).get(set_name, {}).get(metric + (f"/{mt}" if mt else ""))
    ref = None
    if c and "vs_random" in c:
        ref = {"mean": c["vs_random"]["delta"], "ci95": c["vs_random"]["ci95"]}
    ci = bootstrap_ci(r)
    report(label + " vs random", float(np.mean(x) - np.mean(xr)), [float(v) for v in x.mean(1) - xr.mean()], ci,
           pct(oa - ob), ref)
    return ci


print("=== cam60 held-out return / ep_len / familiar / novel at 1e6 (section 5 table)")
level("cam60", 1000000, "heldout", "return")
level("cam60", 1000000, "familiar", "return")
level("cam60", 1000000, "novel", "return")
level("cam60", 1000000, "heldout", "ep_len")
for mt in TYPES:
    level("cam60", 1000000, "heldout", "caused", mt)

print("=== learns at all (PROTOCOL 8) at every checkpoint, and ep_len vs init")
LAA = {}
for tgt in (1000, 3000, 10000, 30000, 100000, 300000, 1000000):
    ci, ps = vs_init("cam60", tgt, "heldout", "return")
    LAA[tgt] = bool(ci[0] > 0 and all(v > 0 for v in ps))
print("learns-at-all pass per checkpoint:", LAA)
vs_init("cam60", 1000000, "heldout", "ep_len")
ref_laa = S["learns_at_all"]["cam60"]
print("summary learns_at_all.cam60: pass", ref_laa["pass"], "return_vs_init", ref_laa["return_vs_init"]["delta"],
      ref_laa["return_vs_init"]["ci95"], "ep_len", ref_laa["ep_len_vs_init"]["delta"], ref_laa["ep_len_vs_init"]["ci95"])

print("=== screen: heldout caused minus random, every type and checkpoint (pass = CI95 lo > 0.05)")
SCREEN = {}
UB = {}
for tgt in (0, 1000, 3000, 10000, 30000, 100000, 300000, 1000000):
    for mt in TYPES:
        ci = vs_random("cam60", tgt, "heldout", "caused", mt)
        SCREEN[(tgt, mt)] = ci[0] > 0.05
        if tgt == 1000000:
            UB[mt] = ci[1]
print("screen passes:", [k for k, v in SCREEN.items() if v] or "none")
print("1e6 upper bounds:", {k: round(v, 4) for k, v in UB.items()}, "max", round(max(UB.values()), 4))

print("=== generalisation gaps at 1e6 (driver: seeds resampled jointly, each set's worlds independently)")
for a_, b_ in (("heldout", "familiar"), ("novel", "heldout")):
    xa, xb = mat("cam60", 1000000, a_, "return"), mat("cam60", 1000000, b_, "return")
    d = float(xa.mean() - xb.mean())
    reps = np.empty(4000)
    for i in range(4000):
        si = RNG.integers(0, 3, 3)
        reps[i] = xa[np.ix_(si, RNG.integers(0, xa.shape[1], xa.shape[1]))].mean() - \
            xb[np.ix_(si, RNG.integers(0, xb.shape[1], xb.shape[1]))].mean()
    g = S["generalization_headline"]["cam60@1000000"][f"{a_}-{b_}/return"]
    print(f"{a_}-{b_}/return delta {d:+.4f} own[{pct(reps)[0]:+.4f},{pct(reps)[1]:+.4f}]  summary {g['delta']:+.4f} {g['ci95']}")

print("=== capability (first-observation A-intake reward queries) vs init")
for tgt in (1000, 3000, 10000, 30000, 100000, 300000, 1000000):
    for m in ("neg_mse", "discrimination"):
        e, e0 = ev_at("cam60", tgt), ev_at("cam60", 0)
        x = np.asarray([e[s]["metrics"]["capability_d1_d2"]["per_world"][m] for s in sorted(e)], np.float64)
        x0 = np.asarray([e0[s]["metrics"]["capability_d1_d2"]["per_world"][m] for s in sorted(e)], np.float64)
        d = x - x0
        r = lib_ci({"d": d}, f"phase2/cam60@{tgt}/cap/{m}/vi")["d"]
        (o,) = own_reps([d])
        c = S["capability"][f"cam60@{tgt}"][m]["vs_init_paired"]
        report(f"cam60@{tgt}/cap/{m} vs init (level {np.nanmean(x):+.4f})", float(np.nanmean(d)),
               [float(v) for v in np.nanmean(d, 1)], bootstrap_ci(r), pct(o), {"mean": c["delta"], "ci95": c["ci95"]})

print("=== cam (adapter 5.0) reference row at 1e6")
level("cam", 1000000, "heldout", "return")
vs_init("cam", 1000000, "heldout", "return")
vs_init("cam", 1000000, "heldout", "ep_len")

print("=== same-world check: frozen@1e6 and cam60@1e6 intake caused vs random have the same CI in the report")
fz = S["comparisons_headline"]["frozen@1000000"]["heldout"]["caused/intake"]["vs_random"]
cz = S["comparisons_headline"]["cam60@1000000"]["heldout"]["caused/intake"]["vs_random"]
print("frozen", fz["delta"], fz["ci95"], " cam60", cz["delta"], cz["ci95"])
xc = mat("cam60", 1000000, "heldout", "caused", "intake")
print("cam60 intake per-(seed,world) caused nonzero cells:", [(s, w, xc[s, w]) for s, w in zip(*np.nonzero(xc))])

worst = max((r["max_abs_diff_vs_summary"] or 0) for r in ROWS)
print(f"=== {len(ROWS)} quantities; max |recomputed (lib) - summary.json| over means and CI ends = {worst:.2e}")
own_gap = max(max(abs(a - b) for a, b in zip(r["ci_lib"], r["ci_own"])) for r in ROWS)
print(f"=== max |lib CI end - own CI end| = {own_gap:.4f}")
json.dump({"rows": ROWS, "learns_at_all": {str(k): v for k, v in LAA.items()},
           "screen_passes": [list(k) for k, v in SCREEN.items() if v], "upper_bounds_1e6": UB},
          open("/workspace/crucible6-runs/rev3/c60_recompute.json", "w"), indent=1)
