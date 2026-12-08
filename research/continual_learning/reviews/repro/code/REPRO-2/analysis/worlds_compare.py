"""REPRO-2 item 7: compare builder-code reruns of results/worlds/run_worlds.py (outputs in code/REPRO-2/worlds/out)
with the builder's JSON; summarise held-out-variant scores, growth correlations, control scores (renormalised with
the builder's analyze.renorm logic), routing ablations and the independent factored/monolithic implementation."""
import glob, json, os, sys
import numpy as np
from scipy import stats as SS
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats import fmt
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))
B = os.path.join(R, "results", "worlds")
C = os.path.join(R, "reviews", "repro", "code", "REPRO-2", "worlds")
sys.path.insert(0, B)
import analyze as AZ  # builder's renormalisation (reads calibration from AZ.HERE)

print("=== supervised T100_V20_codes: held-out variants (mean R2 over 10 held-out variants) and forgetting")
sup = {}
for p in sorted(glob.glob(os.path.join(C, "out", "supervised", "T100_V20_codes", "*.json"))):
    r = json.load(open(p)); ln = r["summary"]["learner"]; s = r["args"]["seed"]
    e = dict(held=float(np.mean(r["heldout_variant_in"])), final=r["summary"]["acc_final"],
             fmean=r["summary"]["forgetting_mean"], fmax=r["summary"]["forgetting_max"])
    bp = os.path.join(B, "supervised", "T100_V20_codes", os.path.basename(p))
    if os.path.exists(bp):
        th = json.load(open(bp))
        e["identical"] = (r["R"] == th["R"] and r["heldout_variant_in"] == th["heldout_variant_in"])
    sup.setdefault(ln, {})[s] = e
for ln, d in sup.items():
    ss = sorted(d)
    print(f"{ln}: seeds {ss} identical-to-builder {[d[s].get('identical') for s in ss]}")
    for k in ("held", "final", "fmean", "fmax"):
        print(f"   {k}: per-seed {[round(d[s][k], 3) for s in ss]}  s0-2 {fmt([d[s][k] for s in ss if s <= 2])}  all {fmt([d[s][k] for s in ss])}")

print("\n=== mechlib growth (builder exp_mechlib)")
rows = []
for p in sorted(glob.glob(os.path.join(C, "out", "growth", "mechlib_s*.json"))):
    me = json.load(open(p)); th = json.load(open(os.path.join(B, "growth", os.path.basename(p))))
    print(os.path.basename(p), "identical rows to builder:", me["rows"] == th["rows"])
    rows += me["rows"]
if rows:
    mods = np.array([r["modules"] for r in rows], float); pairs = np.array([r["distinct_var_mech_pairs"] for r in rows], float)
    vs = np.array([r["V_seen"] for r in rows], float)
    print(f"r(modules, pairs) = {SS.pearsonr(mods, pairs).statistic:.3f}; r(modules, variants seen) = {SS.pearsonr(mods, vs).statistic:.3f}; n={len(rows)}")
    print(f"oracle-routed R2 final mean {np.mean([r['acc_final_oracle_routing'] for r in rows]):.3f}; purity mean {np.mean([r['purity'] for r in rows]):.3f}")

print("\n=== control streams (scores renormalised with the builder's analyze.renorm; calibration from REPRO-2 out/)")
AZ.HERE = os.path.join(C, "out")
ctl = {}
for p in sorted(glob.glob(os.path.join(C, "out", "control", "*_T*", "*.json"))):
    r = json.load(open(p)); s = r["args"]["seed"]; key = (os.path.basename(os.path.dirname(p)), r["agent"])
    x = AZ.renorm(r)
    bp = os.path.join(B, "control", os.path.basename(os.path.dirname(p)), os.path.basename(p))
    if os.path.exists(bp):
        th = json.load(open(bp))
        x["identical_raw"] = th["R_raw"] == r["R_raw"]
    ctl.setdefault(key, {})[s] = x
for key, d in sorted(ctl.items()):
    for s in sorted(d):
        x = d[s]
        print(f"{key[0]} {key[1]} s{s}: final {x['acc_final']:.3f} min {x['acc_final_min']:.3f} forg mean {x['forgetting_mean']:.3f} max {x['forgetting_max']:.3f} unseen-objectives {x['unseen_final']:.3f} identical-raw-to-builder {x.get('identical_raw')}")

print("\n=== routing ablation of the builder's MechLibLearner (mechlib_ablation.py)")
abl = {}
for p in sorted(glob.glob(os.path.join(C, "ablation", "mechlib_ablation_s*.json"))):
    r = json.load(open(p)); s = r["seed"]
    for k, v in r["variants"].items():
        abl.setdefault(k, {})[s] = v["mean_score"]
    abl.setdefault("_modules", {})[s] = r["modules"]; abl.setdefault("_chunk64_modules", {})[s] = r["chunk64_modules"]
    abl.setdefault("_true_pairs", {})[s] = r["true_distinct_var_mech_pairs"]
for k, d in abl.items():
    ss = sorted(d)
    print(f"{k}: per-seed {[round(d[s], 3) for s in ss]}  mean[95%CI] {fmt([d[s] for s in ss])}")

print("\n=== independent implementation (indep_factored.py)")
ind = {}
for p in sorted(glob.glob(os.path.join(C, "indep", "indep_factored_s[0-9]*.json")) + sorted(glob.glob(os.path.join(C, "indep", "indep_factored_sqrtd_s*.json")))):
    r = json.load(open(p)); s = r["seed"]; lm = r.get("ls_mode", "unit")
    for k, v in r["means"].items():
        ind.setdefault(f"{k}[ls={lm}]", {})[s] = v
    ind.setdefault(f"_modules[ls={lm}]", {})[s] = r["modules"]; ind.setdefault("_true_pairs", {})[s] = r["true_pairs"]
    ind.setdefault("_code_unknown(var,mech pairs of held-out variants never trained, of 60)", {})[s] = r["code_unknown"]
for k, d in ind.items():
    ss = sorted(d)
    print(f"{k}: per-seed {[round(d[s], 3) for s in ss]}  mean[95%CI] {fmt([d[s] for s in ss])}")
