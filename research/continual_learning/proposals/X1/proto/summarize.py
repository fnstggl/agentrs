"""Aggregate proto/results/exp*_seed*.json over seeds into results/SUMMARY.md (mean ± sd, n seeds)."""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
lines = []


def ms(v):
    v = [x for x in v if x is not None]
    if not v:
        return "—"
    a = np.array(v, dtype=float)
    if len(a) == 1:
        return f"{a[0]:.4g}"
    return f"{a.mean():.4g} ± {a.std(ddof=1):.2g}"


def table(prefix, cols):
    import re
    files = sorted(f for f in glob.glob(os.path.join(RES, f"{prefix}_seed*.json"))
                   if re.fullmatch(prefix + r"_seed\d+(_.*)?\.json", os.path.basename(f)))
    by_seed = {}
    for f in files:  # merge partial runs of the same seed (split by method subsets); dev seed 100 excluded
        r = json.load(open(f))
        if r["seed"] == 100:
            continue
        by_seed.setdefault(r["seed"], {"seed": r["seed"], "methods": {}})["methods"].update(r["methods"])
    runs = [by_seed[k] for k in sorted(by_seed)]
    if not runs:
        return
    seeds = [r["seed"] for r in runs]
    lines.append(f"\n### {prefix} (seeds {seeds})\n")
    lines.append("| method | " + " | ".join(c for c, _ in cols) + " |")
    lines.append("|---" * (len(cols) + 1) + "|")
    names = []
    for r in runs:
        names += [k for k in r["methods"] if k not in names]
    for nm in names:
        row = [nm]
        for _, fn in cols:
            vals = []
            for r in runs:
                m = r["methods"].get(nm)
                try:
                    vals.append(fn(m) if m is not None else None)
                except Exception:
                    vals.append(None)
            row.append(ms(vals))
        lines.append("| " + " | ".join(row) + " |")


common_cols = [("final nMSE", lambda m: m["final_nmse_mean"]), ("final MSE", lambda m: m["final_mse_mean"]),
               ("worst-task MSE", lambda m: m["final_mse_worst"]),
               ("just-learned MSE", lambda m: m["just_learned_mse_mean"]),
               ("mean forgetting", lambda m: m["forgetting_mean"]), ("max forgetting", lambda m: m["forgetting_max"]),
               ("BWT (MSE↓)", lambda m: m["bwt_mean"]),
               ("evidence floats", lambda m: m["memory"].get("evidence_floats")),
               ("#features", lambda m: m["memory"].get("n_features")),
               ("sec", lambda m: m["sec"])]
table("exp1", common_cols)
table("exp2", common_cols + [("#views admitted", lambda m: m["n_admitted"]),
                             ("subspace cos (last admitted view only)", lambda m: m["subspace_cos_last"])])

# checks
for f in sorted(glob.glob(os.path.join(RES, "exp1_seed[0-9]*.json"))):
    r = json.load(open(f))
    if r["seed"] == 100:
        continue
    for nm, m in r["methods"].items():
        if "checks" in m:
            c = m["checks"]
            lines.append(f"- exp1 seed {r['seed']} {nm}: joint-ridge max|Δpred| = {c['joint_ridge_max_abs_diff']:.2e} "
                         f"(pred scale {c['pred_scale']:.2f}); permuted-order max|Δpred| = {c['order_perm_max_abs_diff']:.2e}; "
                         f"fresh-process reload max|Δpred| = {c['restart']['max_abs_diff']:.2e} (pid {c['restart']['pid']}); "
                         f"CG rel. residual {c['last_solve'].get('rel_residual', float('nan')):.1e}")

# long horizon
lf = sorted(glob.glob(os.path.join(RES, "exp1_long_seed*.json")))
if lf:
    lines.append("\n### exp1_long (AEN-0, 1000 task shifts)\n")
    lines.append("| t | samples | #features | nnz(A) upper | evidence floats | raw-log floats | probe MSE (first 100 tasks) |")
    lines.append("|---|---|---|---|---|---|---|")
    runs = [json.load(open(f)) for f in lf]
    for t in (10, 40, 100, 200, 400, 700, 1000):
        rr = [next(x for x in r["rows"] if x["t"] == t) for r in runs if any(x["t"] == t for x in r["rows"])]
        if not rr:
            continue
        lines.append(f"| {t} | {rr[0]['n_samples']} | {ms([x['n_features'] for x in rr])} | {ms([x['A_nnz_upper'] for x in rr])} | "
                     f"{ms([x['evidence_floats'] for x in rr])} | {rr[0]['raw_log_floats_equiv']} | "
                     f"{ms([x.get('probe_mse_first100') for x in rr])} |")

e3 = sorted(glob.glob(os.path.join(RES, "exp3_seed*.json")))
if e3:
    runs = [json.load(open(f)) for f in e3]
    lines.append(f"\n### exp3 mechanism change (seeds {[r['seed'] for r in runs]})\n")
    lines.append("| method | MSE changed half (new truth) | MSE unchanged half | unchanged half before change | #feature revisions |")
    lines.append("|---|---|---|---|---|")
    for nm in runs[0]["methods"]:
        g = lambda k: ms([r["methods"][nm].get(k) for r in runs])  # noqa: E731
        lines.append(f"| {nm} | {g('mse_changed_half')} | {g('mse_unchanged_half')} | "
                     f"{g('mse_unchanged_half_vs_old_truth_before_change')} | {g('n_feature_revisions')} |")

open(os.path.join(RES, "SUMMARY.md"), "w").write("# X1 prototype results (auto-generated by summarize.py)\n" + "\n".join(lines) + "\n")
print("\n".join(lines))
