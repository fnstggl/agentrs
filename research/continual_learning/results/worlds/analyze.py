"""Aggregate results/worlds/*/*.json into markdown tables (mean [95% CI] over seeds via clr.metrics.mean_ci).
Usage: PYTHONPATH=src python results/worlds/analyze.py > results/worlds/tables.md"""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
from clr.metrics import mean_ci  # noqa: E402


def ci(vals, fmt="{:.3f}"):
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
    if not vals:
        return "n/a"
    m, lo, hi = mean_ci(vals)
    if len(vals) < 2:
        return fmt.format(m) + " (n=1)"
    return f"{fmt.format(m)} [{fmt.format(lo)}, {fmt.format(hi)}]"


def _gap_ok(hi, lo):
    return (hi - lo) >= max(10.0, 0.1 * abs(lo))      # same rule as clr.planning._gap_ok


def renorm(r):
    """Recompute normalised control scores from raw returns + the stream's calibration file with ONE validity rule
    (earlier jobs ran with a looser rule), and recompute the summary metrics from them."""
    a = r["args"]
    cal_p = os.path.join(HERE, "control", f"calib_{a['kind']}_T{a['tasks']}_V{a['variants']}_{a['context']}"
                                          f"_ep{a['ep_len']}_e{a['eval_eps']}_s{a['seed']}.json")
    cal = json.load(open(cal_p))
    T = len(r["diag"])
    raw = np.array(r["R_raw"], float)
    R = np.full_like(raw, np.nan)
    for i in range(T):
        c = cal[str(i)]
        if _gap_ok(c["ret_oracle"], c["ret_random"]):
            R[:, i] = (raw[:, i] - c["ret_random"]) / (c["ret_oracle"] - c["ret_random"])
    uraw = r["meta"].get("R_unseen_raw")
    if uraw:
        uraw = np.array(uraw, float)
        RU = np.full_like(uraw, np.nan)
        for j in range(uraw.shape[1]):
            c = cal[str(T + j)]
            if _gap_ok(c["ret_oracle"], c["ret_random"]):
                RU[:, j] = (uraw[:, j] - c["ret_random"]) / (c["ret_oracle"] - c["ret_random"])
    else:
        RU = np.array(r["R_unseen"], float)
    rows = r["eval_rows"]
    fin = R[-1]
    best = np.nanmax(R, axis=0)
    old = np.arange(T) < rows[-1]
    diag = np.array([R[k, t] for k, t in enumerate(rows)])
    with np.errstate(all="ignore"):
        s = {"acc_final": float(np.nanmean(fin)), "acc_final_min": float(np.nanmin(fin)),
             "acc_final_p10": float(np.nanquantile(fin, 0.1)), "n_valid_tasks": int(np.sum(~np.isnan(fin))),
             "n_tasks": T, "forgetting_mean": float(np.nanmean((best - fin)[old])),
             "forgetting_max": float(np.nanmax((best - fin)[old])),
             "unseen_final": float(np.nanmean(RU[-1])) if RU.size else float("nan"),
             "just_trained_mean": float(np.nanmean(diag)),
             "train_return_mean": r["summary"]["train_return_mean"], "wall_s": r["wall_s"],
             "first_block_by_row": [float(np.nanmean(R[k, :5])) for k in range(len(rows))]}
    return s


def control_tables():
    out = []
    for d in sorted(glob.glob(os.path.join(HERE, "control", "*_T*"))):
        if not os.path.isdir(d):
            continue
        by = defaultdict(list)
        for p in sorted(glob.glob(os.path.join(d, "*.json"))):
            r = json.load(open(p))
            by[r["agent"]].append(r)
        out.append(f"\n### Control stream `{os.path.basename(d)}` ({next(iter(by.values()))[0]['stream']})\n")
        out.append("| agent | seeds | final mean norm. return (all trained tasks) | final min | forgetting mean |"
                   " forgetting max | just-trained (diag) | unseen objectives (final) | train-episode return |"
                   " persistent MB | wall s | valid tasks |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for ag, rs in sorted(by.items(), key=lambda kv: -np.mean([renorm(r)["acc_final"] for r in kv[1]])):
            s = [renorm(r) for r in rs]
            mb = [(r["resources"][-1].get("persistent_bytes", 0) or 0) / 1e6 for r in rs]
            nv = f"{np.mean([x.get('n_valid_tasks', 0) for x in s]):.1f}/{s[0].get('n_tasks', '?')}"
            out.append(f"| {ag} | {len(rs)} | {ci([x['acc_final'] for x in s])} | {ci([x['acc_final_min'] for x in s])}"
                       f" | {ci([x['forgetting_mean'] for x in s])} | {ci([x['forgetting_max'] for x in s])}"
                       f" | {ci([x['just_trained_mean'] for x in s])} | {ci([x['unseen_final'] for x in s])}"
                       f" | {ci([x['train_return_mean'] for x in s])} | {np.mean(mb):.1f} | {np.mean([x['wall_s'] for x in s]):.0f} | {nv} |")
        # retention curve of the first evaluated block of tasks
        out.append("\nMean normalised return of tasks 0-4 at each evaluation row (mean over seeds):\n")
        rows0 = next(iter(by.values()))[0]["eval_rows"]
        out.append("| agent | " + " | ".join(f"after t={t}" for t in rows0) + " |")
        out.append("|---|" + "---|" * len(rows0))
        for ag, rs in sorted(by.items()):
            vals = np.nanmean([renorm(r)["first_block_by_row"] for r in rs], axis=0)
            out.append(f"| {ag} | " + " | ".join(f"{v:.2f}" for v in vals) + " |")
    return "\n".join(out)


def supervised_tables():
    out = []
    for d in sorted(glob.glob(os.path.join(HERE, "supervised", "*"))):
        by = defaultdict(list)
        for p in sorted(glob.glob(os.path.join(d, "*.json"))):
            r = json.load(open(p))
            by[r["summary"]["learner"]].append(r)
        if not by:
            continue
        out.append(f"\n### Supervised transition stream `{os.path.basename(d)}` ({next(iter(by.values()))[0]['stream']})\n")
        out.append("| learner | seeds | final R2 in-dist (mean) | final min | forgetting mean | forgetting max |"
                   " just-trained R2 | final R2 OOD region | held-out variants R2 | persistent MB | wall s |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for ln, rs in sorted(by.items(), key=lambda kv: -np.mean([r["summary"]["acc_final"] for r in kv[1]])):
            s = [r["summary"] for r in rs]
            hv = [np.mean(r["heldout_variant_in"]) for r in rs if r["heldout_variant_in"]]
            mb = [(r["resources"][-1].get("persistent_bytes", 0) or 0) / 1e6 for r in rs]
            out.append(f"| {ln} | {len(rs)} | {ci([x['acc_final'] for x in s])} | {ci([x['acc_final_min'] for x in s])}"
                       f" | {ci([x['forgetting_mean'] for x in s])} | {ci([x['forgetting_max'] for x in s])}"
                       f" | {ci([x['learning_acc'] for x in s])} | {ci([r['ood_final_mean'] for r in rs])}"
                       f" | {ci(hv) if hv else 'n/a'} | {np.mean(mb):.2f} | {np.mean([r['wall_s'] for r in rs]):.0f} |")
    return "\n".join(out)


def ident_tables():
    rows = []
    for p in sorted(glob.glob(os.path.join(HERE, "ident", "*.json"))):
        rows += json.load(open(p))["rows"]
    if not rows:
        return ""
    out = ["\n### Identification: observational vs interventional data (hidden confounder, state-feedback policy)\n",
           "| learner | regime | n | edge AUROC | edge F1 | SHD | R2 on-distribution | R2 under do() | control norm. return |",
           "|---|---|---|---|---|---|---|---|---|"]
    g = defaultdict(list)
    for r in rows:
        g[(r["learner"], r["regime"], r["n"])].append(r)
    for k in sorted(g):
        rs = g[k]
        out.append(f"| {k[0]} | {k[1]} | {k[2]} | {ci([r['auroc'] for r in rs])} | {ci([r['f1'] for r in rs])}"
                   f" | {ci([r['shd'] for r in rs], '{:.1f}')} | {ci([r['r2_on_distribution'] for r in rs])}"
                   f" | {ci([r['r2_interventional'] for r in rs])} | {ci([r['control_norm_return'] for r in rs])} |")
    return "\n".join(out)


def growth_tables():
    out = []
    rows = []
    for p in sorted(glob.glob(os.path.join(HERE, "growth", "growth_s*.json"))):
        rows += json.load(open(p))["rows"]
    if rows:
        out.append("\n### Capacity of a fixed-feature analytic learner vs (V variants, M mechanisms): mean R2 over all"
                   " variants, by feature dimension d (mean over seeds)\n")
        dims = sorted({r["d"] for r in rows})
        out.append("| M | V | " + " | ".join(f"d={d}" for d in dims) + " | d* (R2>=0.9) |")
        out.append("|---|---|" + "---|" * (len(dims) + 1))
        g = defaultdict(list)
        for r in rows:
            g[(r["M"], r["V"], r["d"])].append(r["r2_mean"])
        MV = sorted({(r["M"], r["V"]) for r in rows})
        dstar = {}
        for M_, V in MV:
            vals = [np.mean(g[(M_, V, d)]) for d in dims]
            ds = next((d for d, v in zip(dims, vals) if v >= 0.9), None)
            dstar[(M_, V)] = ds
            out.append(f"| {M_} | {V} | " + " | ".join(f"{v:.3f}" for v in vals) + f" | {ds if ds else '>' + str(dims[-1])} |")
        # regression of log(1 - R2) at the largest-but-one dimension on log V and log M
        from scipy import stats
        dsel = dims[len(dims) // 2]
        X = np.array([[np.log(M_), np.log(V)] for M_, V in MV])
        yv = np.array([np.log(max(1e-4, 1 - np.mean(g[(M_, V, dsel)]))) for M_, V in MV])
        rM = stats.spearmanr(X[:, 0], yv)
        rV = stats.spearmanr(X[:, 1], yv)
        A = np.column_stack([X, np.ones(len(X))])
        coef = np.linalg.lstsq(A, yv, rcond=None)[0]
        out.append(f"\nAt d={dsel}: Spearman(log M, log(1-R2)) = {rM.statistic:.2f} (p={rM.pvalue:.3g}); "
                   f"Spearman(log V, log(1-R2)) = {rV.statistic:.2f} (p={rV.pvalue:.3g}); "
                   f"OLS log(1-R2) = {coef[0]:.2f} log M + {coef[1]:.2f} log V + {coef[2]:.2f}.")
    rows = []
    for p in sorted(glob.glob(os.path.join(HERE, "growth", "mechlib_s*.json"))):
        rows += json.load(open(p))["rows"]
    if rows:
        out.append("\n### Expandable mechanism library (function-novelty allocation): growth vs V and M (mean over seeds)\n")
        out.append("| M | V | distinct variants seen | distinct (var, mech) pairs | modules | purity | modules per true pair |"
                   " R2 final (ORACLE routing) | R2 min |")
        out.append("|---|---|---|---|---|---|---|---|---|")
        g = defaultdict(list)
        for r in rows:
            g[(r["M"], r["V"])].append(r)
        for k in sorted(g):
            rs = g[k]
            f = lambda key: np.mean([r[key] for r in rs])
            out.append(f"| {k[0]} | {k[1]} | {f('V_seen'):.1f} | {f('distinct_var_mech_pairs'):.1f} | {f('modules'):.1f}"
                       f" | {f('purity'):.3f} | {f('modules_per_true_pair'):.2f} | {f('acc_final_oracle_routing'):.3f}"
                       f" | {f('acc_min'):.3f} |")
        from scipy import stats
        mods = np.array([r["modules"] for r in rows], float)
        pairs = np.array([r["distinct_var_mech_pairs"] for r in rows], float)
        vs = np.array([r["V_seen"] for r in rows], float)
        ms = np.array([r["M_used"] for r in rows], float)
        out.append(f"\nPearson r(modules, distinct (var,mech) pairs) = {stats.pearsonr(mods, pairs).statistic:.3f}; "
                   f"r(modules, distinct variants seen) = {stats.pearsonr(mods, vs).statistic:.3f}; "
                   f"r(modules, M used) = {stats.pearsonr(mods, ms).statistic:.3f} (n={len(rows)} configs x seeds).")
    return "\n".join(out)


def revision_tables():
    files = sorted(glob.glob(os.path.join(HERE, "revision", "*.json")))
    if not files:
        return ""
    g = defaultdict(lambda: defaultdict(list))
    for p in files:
        r = json.load(open(p))
        for k, v in r["learners"].items():
            per = v["per_task"]
            rc = [q["r2_current_recently_changed"] for q in per if q["r2_current_recently_changed"] is not None]
            g[v["name"]]["current"].append(np.mean([q["r2_current_all"] for q in per]))
            g[v["name"]]["changed"].append(np.mean(rc))
            g[v["name"]]["stable_old"].append(np.nanmean([q["r2_old_tasks_stable_vars"] for q in per]))
    out = ["\n### Revision under silent sparse mechanism shifts (no context)\n",
           "| learner | seeds | R2 current dynamics (all vars) | R2 current, recently-changed vars (revision) |"
           " R2 on phase-0 tasks, never-changed vars (retention) |", "|---|---|---|---|---|"]
    for k, v in sorted(g.items()):
        out.append(f"| {k} | {len(v['current'])} | {ci(v['current'])} | {ci(v['changed'])} | {ci(v['stable_old'])} |")
    return "\n".join(out)


def stage9_tables():
    files = sorted(glob.glob(os.path.join(HERE, "stage9", "*.json")))
    if not files:
        return ""
    g = defaultdict(list)
    for p in files:
        r = json.load(open(p))
        g[(r["summary"]["learner"], r["args"]["history"])].append(r)
    out = ["\n### Stage-9 option stream (hidden confounders, obs noise, delay 1, 5% contradictory labels, recurrence)\n",
           "| learner | history input | seeds | final R2 | final min | forgetting mean | forgetting max | just-trained | OOD R2 |",
           "|---|---|---|---|---|---|---|---|---|"]
    for k, rs in sorted(g.items()):
        s = [r["summary"] for r in rs]
        out.append(f"| {k[0]} | {k[1]} | {len(rs)} | {ci([x['acc_final'] for x in s])} | {ci([x['acc_final_min'] for x in s])}"
                   f" | {ci([x['forgetting_mean'] for x in s])} | {ci([x['forgetting_max'] for x in s])}"
                   f" | {ci([x['learning_acc'] for x in s])} | {ci([r['ood_final_mean'] for r in rs])} |")
    return "\n".join(out)


if __name__ == "__main__":
    print("# IMPL-W result tables (generated by results/worlds/analyze.py)\n")
    for fn in (control_tables, supervised_tables, ident_tables, growth_tables, revision_tables, stage9_tables):
        print(fn())
