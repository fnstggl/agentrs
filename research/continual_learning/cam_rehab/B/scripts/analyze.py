#!/usr/bin/env python3
"""Summaries for CAM-REHAB-B1..B5 from the raw result files only (per-seed values + 95% t-intervals).
Usage: analyze.py [B1 B2 B3 B4 B5]  -> results/cam_rehab/B/<EXP>/SUMMARY.md + summary.json"""
from __future__ import annotations

import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

from rehab_b.runutil import RESULTS, t_interval, write_json  # noqa: E402


def load(p):
    with open(p) as f:
        return json.load(f)


def done_cells(pattern):
    out = {}
    for d in sorted(glob.glob(pattern)):
        if os.path.exists(os.path.join(d, "DONE.json")):
            out[d] = load(os.path.join(d, "metrics.json"))
    return out


def fmt(ci, nd=4):
    if ci["mean"] is None:
        return "n/a"
    if ci.get("lo") is None:
        return f"{ci['mean']:.{nd}f} (n={ci['n']})"
    return f"{ci['mean']:.{nd}f} [{ci['lo']:.{nd}f}, {ci['hi']:.{nd}f}] (n={ci['n']})"


def seed_of(path):
    return int(os.path.basename(path).replace("seed", ""))


# ===================================================================================================== B1
def b1():
    root = os.path.join(RESULTS, "CAM-REHAB-B1")
    out = {"census": {}, "governed": {}, "stress": {}, "center_belief": {}}
    lines = ["# CAM-REHAB-B1 summary (unified learning operator)", ""]
    cen = done_cells(os.path.join(root, "census", "seed*"))
    agg = {}
    for d, m in cen.items():
        for k, v in m["census"].items():
            a = agg.setdefault(k, {"detections": [], "entries": set()})
            a["detections"].append(v["detections"])
            a["entries"].update(v["entries"])
    out["census"] = {k: {"detections_per_seed": v["detections"], "entries": sorted(v["entries"])} for k, v in agg.items()}
    lines += ["## (a) Bypass census: CAM schedule with only the learner's logged path governed", "",
              f"Seeds: {len(cen)}. Each row: writes detected by the seal check right after the named CAM pathway ran "
              "outside the operator.", "", "| CAM pathway run outside the operator | detections per seed | state entries written |",
              "|---|---|---|"]
    for k, v in sorted(out["census"].items()):
        lines.append(f"| {k} | {v['detections_per_seed']} | {', '.join(v['entries'])} |")
    if cen:
        drop = next(iter(cen.values()))["cam_checkpoint_would_drop"]
        lines += ["", f"A CAM-style checkpoint (model state_dict + 2 learner optimisers + schedules) does not carry: "
                  f"{json.dumps(drop)}", ""]
    gov = done_cells(os.path.join(root, "governed", "seed*"))
    out["governed"] = {seed_of(d): {k: m[k] for k in ("bypass_detected", "bitwise_equal_to_raw", "log_chain_ok",
                                                       "log_entries", "n_state_entries", "overhead_ratio", "stats")}
                       for d, m in gov.items()}
    lines += ["## (b) Fully governed schedule", "", "| seed | bypass detections | final state bitwise = raw | state entries "
              "| audit entries | hash chain | overhead (governed / raw time) |", "|---|---|---|---|---|---|---|"]
    for s, g in sorted(out["governed"].items()):
        lines.append(f"| {s} | {g['bypass_detected']} | {g['bitwise_equal_to_raw']} | {g['n_state_entries']} | "
                     f"{g['log_entries']} | {g['log_chain_ok']} | {g['overhead_ratio']:.2f} |")
    if gov:
        st = next(iter(gov.values()))["stats"]
        lines += ["", "Transactions per pathway (seed 0): " + ", ".join(f"{k.split(':')[1]} {v}" for k, v in sorted(st.items())
                                                                         if k.startswith("committed:")), ""]
    strs = done_cells(os.path.join(root, "stress", "seed*"))
    out["stress"] = {seed_of(d): {"n_rejected": m["n_rejected"], "n_bitwise_restored": m["n_bitwise_restored"],
                                  "by_pathway": m["by_pathway"], "failures": m["failures"]} for d, m in strs.items()}
    tot = sum(v["n_rejected"] for v in out["stress"].values())
    ok = sum(v["n_bitwise_restored"] for v in out["stress"].values())
    byp = {}
    for v in out["stress"].values():
        for k, x in v["by_pathway"].items():
            b = byp.setdefault(k, [0, 0, 0])
            b[0] += x["rejected"]
            b[1] += x["bitwise"]
            b[2] += x["changed_before_rollback"]
    lines += ["## (c) Rollback stress (30% of all transactions rejected after their real proposal)", "",
              f"{ok} of {tot} rejected transactions restored the full state (parameters, buffers incl. non-persistent, "
              "optimiser moments and step counts, auxiliary state, sealed and unsealed RNGs) bitwise.", "",
              "| pathway | rejected | bitwise restored | had written state before rollback |", "|---|---|---|---|"]
    for k, (a, b, c) in sorted(byp.items()):
        lines.append(f"| {k} | {a} | {b} | {c} |")
    cb = done_cells(os.path.join(root, "center_belief", "seed*"))
    out["center_belief"] = {seed_of(d): m for d, m in cb.items()}
    lines += ["", "## (d) Non-persistent running statistic (DecisionTrunk.center_belief on)", ""]
    for s, m in sorted(out["center_belief"].items()):
        lines.append(f"- seed {s}: undeclared write caught = {m['undeclared_write_caught']} after "
                     f"{m['decisions_before_detection']} decision(s): `{(m['message'] or '')[:160]}`; dropped by a CAM "
                     f"checkpoint: {m['non_persistent_buffers_dropped_by_cam_checkpoint']}")
    write_json(os.path.join(root, "summary.json"), out)
    open(os.path.join(root, "SUMMARY.md"), "w").write("\n".join(lines) + "\n")
    return out


# ===================================================================================================== B2
def rows_of(d):
    p = os.path.join(d, "updates.jsonl")
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def b2():
    root = os.path.join(RESULTS, "CAM-REHAB-B2")
    out = {}
    lines = ["# CAM-REHAB-B2 summary (evidence-aware updates)", "",
             "KL = mean KL(p_true || p_hat) of the world head on the evaluator panel (nats; lower is better). d_kl = change "
             "of KL caused by one update (negative = the update improved held-out verified predictions). Intervals: 95% t "
             "across seeds; 'paired' = per-seed difference to `cam`.", ""]
    choice = os.path.join(root, "pilot_sgd_lr", "choice.json")
    if os.path.exists(choice):
        c = load(choice)
        lines += [f"SGD learning rate from the pre-registered pilot (seed 99): {c['chosen']} (final KL by lr: "
                  f"{ {k: round(v, 4) for k, v in c['kl_by_lr'].items()} })", ""]
    for regime in ("sparse", "dense"):
        cells = {}
        for d in glob.glob(os.path.join(root, regime, "*", "seed*")):
            if os.path.exists(os.path.join(d, "DONE.json")):
                strat = os.path.basename(os.path.dirname(d))
                cells.setdefault(strat, {})[seed_of(d)] = (d, load(os.path.join(d, "metrics.json")))
        if not cells:
            continue
        R = out.setdefault(regime, {})
        lines += [f"## Regime `{regime}`", "", "| strategy | final KL | paired KL - cam | regret | value top-1 agree | "
                  "skip fraction | updates (V / B / Z) | step-length share V / B / Z | core stable rank init -> final |",
                  "|---|---|---|---|---|---|---|---|---|"]
        cam = {s: m["final"]["kl"] for s, (_, m) in cells.get("cam", {}).items()}
        for strat in sorted(cells, key=lambda s: ["cam", "gate_info", "gate_gradnorm", "scale_lr_info", "weight_targets",
                                                   "sgd", "verified_only"].index(s) if s in ["cam", "gate_info", "gate_gradnorm", "scale_lr_info", "weight_targets", "sgd", "verified_only"] else 99):
            ms = cells[strat]
            kl = t_interval([m["final"]["kl"] for _, m in ms.values()])
            paired = t_interval([m["final"]["kl"] - cam[s] for s, (_, m) in ms.items() if s in cam]) if strat != "cam" else None
            reg = t_interval([m["final"]["regret"] for _, m in ms.values()])
            agr = t_interval([m["final"]["value_top1_agree"] for _, m in ms.values()])
            skip = t_interval([m["skip_fraction"] for _, m in ms.values()])
            cc = {c: int(np.sum([m["class_counts"][c] for _, m in ms.values()])) for c in ("verified", "bootstrapped", "near_zero")}
            shares = []
            for _, m in ms.values():
                tot = sum(m["step_len_exp_by_class"].values())
                shares.append([m["step_len_exp_by_class"][c] / tot if tot > 0 else np.nan for c in ("verified", "bootstrapped", "near_zero")])
            sh = np.nanmean(np.array(shares), axis=0) if shares else [np.nan] * 3
            sr = np.mean([m["stable_rank_core"] for _, m in ms.values()], axis=0)
            R[strat] = {"final_kl": kl, "paired_vs_cam": paired, "regret": reg, "value_top1_agree": agr, "skip": skip,
                        "class_counts": cc, "step_share": list(map(float, sh)), "stable_rank_core": list(map(float, sr)),
                        "per_seed_final_kl": {s: m["final"]["kl"] for s, (_, m) in ms.items()},
                        "initial_kl": t_interval([m["initial"]["kl"] for _, m in ms.values()])}
            lines.append(f"| {strat} | {fmt(kl)} | {fmt(paired) if paired else '-'} | {fmt(reg, 3)} | {fmt(agr, 3)} | "
                         f"{fmt(skip, 2)} | {cc['verified']} / {cc['bootstrapped']} / {cc['near_zero']} | "
                         f"{sh[0]:.2f} / {sh[1]:.2f} / {sh[2]:.2f} | {sr[0]:.1f} -> {sr[1]:.1f} |")
        # per-update effect by class (seed means), from the ungated cam runs and all strategies
        lines += ["", "### Per-update held-out effect by target class (applied updates of each strategy)", "",
                  "| strategy | class | n applied | mean d_kl x1e4 (per-seed means, 95% CI) | fraction improving | sum d_kl |",
                  "|---|---|---|---|---|---|"]
        for strat, ms in sorted(cells.items()):
            for cls in ("verified", "bootstrapped", "near_zero"):
                per_seed, fi, n, sm = [], [], 0, []
                for s, (d, m) in ms.items():
                    rs = [r for r in rows_of(d) if r.get("class") == cls and r.get("applied") and "d_kl" in r]
                    if rs:
                        dk = np.array([r["d_kl"] for r in rs])
                        per_seed.append(1e4 * dk.mean())
                        fi.append((dk < 0).mean())
                        sm.append(dk.sum())
                        n += len(rs)
                if n:
                    ci = t_interval(per_seed)
                    R.setdefault(strat, {}).setdefault("per_update", {})[cls] = {"n": n, "mean_dkl_x1e4": ci,
                                                                                 "frac_improve": float(np.mean(fi)),
                                                                                 "sum_dkl": t_interval(sm)}
                    lines.append(f"| {strat} | {cls} | {n} | {fmt(ci, 3)} | {np.mean(fi):.2f} | {fmt(t_interval(sm), 4)} |")
        # target-level classes, stable rank and selected paired comparisons
        lines += ["", "### Target-level classes (all learning updates, summed over seeds) and paired comparisons", "",
                  "| strategy | targets V / B / Z | paired final core stable rank - cam |", "|---|---|---|"]
        sr_cam = {s: m["stable_rank_core"][1] for s, (_, m) in cells.get("cam", {}).items()}
        for strat, ms in sorted(cells.items()):
            tv = tb = tz = 0
            for s, (d, m) in ms.items():
                for r in rows_of(d):
                    if r.get("pathway") in ("per_decision", "frequent"):
                        tv += r.get("n_verified", 0)
                        tb += r.get("n_bootstrapped", 0)
                        tz += r.get("n_near_zero", 0)
            psr = t_interval([m["stable_rank_core"][1] - sr_cam[s] for s, (_, m) in ms.items() if s in sr_cam]) \
                if strat != "cam" else None
            R.setdefault(strat, {})["targets"] = {"verified": tv, "bootstrapped": tb, "near_zero": tz}
            R[strat]["paired_stable_rank_vs_cam"] = psr
            lines.append(f"| {strat} | {tv} / {tb} / {tz} | {fmt(psr, 2) if psr else '-'} |")
        if "gate_info" in cells and "gate_gradnorm" in cells:
            gi = {s: m["final"]["kl"] for s, (_, m) in cells["gate_info"].items()}
            pg = t_interval([m["final"]["kl"] - gi[s] for s, (_, m) in cells["gate_gradnorm"].items() if s in gi])
            R["gate_gradnorm_minus_gate_info"] = pg
            lines.append(f"\nPaired final KL gate_gradnorm - gate_info: {fmt(pg)}")
        # what would each rule discard on the same (ungated) trajectory?
        if "cam" in cells:
            lines += ["", "### On the ungated `cam` trajectory: updates each gating rule would discard", "",
                      "Information rule: mean verified information < tau = 1e-3 nats. Gradient rule: gradient norm below the "
                      "quantile that discards the same number of updates. Spearman rho: information vs d_kl.", "",
                      "| seed | n updates | discarded | Jaccard(info, grad) | mean d_kl x1e4 of info-discarded | of grad-discarded | "
                      "of kept-by-info | rho(info, d_kl) | rho(grad norm, d_kl) |", "|---|---|---|---|---|---|---|---|---|"]
            wd = []
            for s, (d, m) in sorted(cells["cam"].items()):
                rs = [r for r in rows_of(d) if r.get("pathway") in ("per_decision", "frequent") and "d_kl" in r]
                if not rs:
                    continue
                info = np.array([r["info_mean"] for r in rs])
                g = np.array([r["grad_norm"] for r in rs])
                dk = np.array([r["d_kl"] for r in rs])
                a = info < 1e-3
                k = int(a.sum())
                b = np.zeros_like(a)
                if k:
                    b[np.argsort(g)[:k]] = True
                jac = float((a & b).sum() / max(1, (a | b).sum()))
                r1 = stats.spearmanr(info, dk).correlation
                r2 = stats.spearmanr(g, dk).correlation
                row = {"seed": s, "n": len(rs), "discarded": k, "jaccard": jac,
                       "dkl_info_discarded": float(1e4 * dk[a].mean()) if k else None,
                       "dkl_grad_discarded": float(1e4 * dk[b].mean()) if k else None,
                       "dkl_kept_info": float(1e4 * dk[~a].mean()) if (~a).any() else None,
                       "rho_info": float(r1), "rho_grad": float(r2)}
                wd.append(row)
                f = lambda x: "n/a" if x is None else f"{x:.3f}"
                lines.append(f"| {s} | {len(rs)} | {k} | {jac:.2f} | {f(row['dkl_info_discarded'])} | "
                             f"{f(row['dkl_grad_discarded'])} | {f(row['dkl_kept_info'])} | {r1:.3f} | {r2:.3f} |")
            R["would_discard"] = wd
        lines.append("")
    write_json(os.path.join(root, "summary.json"), out)
    open(os.path.join(root, "SUMMARY.md"), "w").write("\n".join(lines) + "\n")
    return out


# ===================================================================================================== B3
def b3():
    root = os.path.join(RESULTS, "CAM-REHAB-B3")
    cells = done_cells(os.path.join(root, "seed*"))
    heads = ["cam_fast", "cam_fast_persist", "suffstat_online", "analytic_v0_reset", "analytic_v0", "analytic_reversion"]
    out = {"heads": {}, "exactness": {}}
    lines = ["# CAM-REHAB-B3 summary (persistent analytic head across warm starts)", "",
             "MSE of the predicted mean vs the true noise-free real outcome on the evaluator panel (lower is better); "
             "'loss at warm start' = MSE right after warm start r minus MSE at the end of run r-1 (mean over the 4 warm "
             "starts of each seed). Intervals: 95% t across seeds.", "",
             "| head | final MSE | final NLL | loss at warm start (MSE) | paired final MSE - cam_fast |",
             "|---|---|---|---|---|"]
    finals = {h: {} for h in heads}
    for h in heads:
        fm, fn, ws = [], [], []
        for d, m in cells.items():
            L = m["log"][h]
            ends = [x for x in L if x["when"] == "end_of_run"]
            fm.append(ends[-1]["mse"])
            fn.append(ends[-1]["nll"])
            finals[h][seed_of(d)] = ends[-1]["mse"]
            aws = [x for x in L if x["when"] == "after_warm_start"]
            ws.append(np.mean([a["mse"] - e["mse"] for a, e in zip(aws, ends[:-1])]) if aws else np.nan)
        out["heads"][h] = {"final_mse": t_interval(fm), "final_nll": t_interval(fn), "warm_start_loss": t_interval(ws)}
    for h in heads:
        paired = t_interval([finals[h][s] - finals["cam_fast"][s] for s in finals[h]]) if h != "cam_fast" else None
        out["heads"][h]["paired_vs_cam_fast"] = paired
        o = out["heads"][h]
        lines.append(f"| {h} | {fmt(o['final_mse'])} | {fmt(o['final_nll'])} | {fmt(o['warm_start_loss'])} | "
                     f"{fmt(paired) if paired else '-'} |")
    extra = [("analytic_reversion", "suffstat_online"), ("analytic_reversion", "analytic_v0"), ("analytic_v0", "analytic_v0_reset"),
             ("cam_fast_persist", "cam_fast")]
    lines += ["", "| paired comparison (final MSE, A - B) | 95% CI |", "|---|---|"]
    for a, b in extra:
        ci = t_interval([finals[a][s] - finals[b][s] for s in finals[a]])
        out.setdefault("paired", {})[f"{a}-{b}"] = ci
        lines.append(f"| {a} - {b} | {fmt(ci)} |")
    lines += ["", "## Learning curves (per seed, end of each run)", ""]
    for d, m in sorted(cells.items()):
        lines.append(f"- seed {seed_of(d)}: " + "; ".join(
            f"{h}: " + " ".join(f"{x['mse']:.3f}" for x in m["log"][h] if x["when"] == "end_of_run") for h in heads))
    lines += ["", "## Exactness of analytic_v0 (float64, forgetting 1.0, frozen snapshot v0)", ""]
    for d, m in sorted(cells.items()):
        e = m["exactness"]
        out["exactness"][seed_of(d)] = e
        lines.append(f"- seed {seed_of(d)}: n = {e['n_records']} records over the lineage; max |mu - mu_joint(QR)| = "
                     f"{e['max_abs_mu_vs_joint_qr']:.2e}; vs permuted-order accumulation {e['max_abs_mu_vs_permuted_order']:.2e} "
                     f"(bitwise equal: {e['bitwise_equal_permuted']}); reversion versions: {len(e['versions_reversion_head'])}")
    write_json(os.path.join(root, "summary.json"), out)
    open(os.path.join(root, "SUMMARY.md"), "w").write("\n".join(lines) + "\n")
    return out


# ===================================================================================================== B4
def b4():
    root = os.path.join(RESULTS, "CAM-REHAB-B4")
    out = {}
    lines = ["# CAM-REHAB-B4 summary (lineage retention baselines)", ""]
    rp = os.path.join(root, "replay", "metrics.json")
    if os.path.exists(rp):
        r = load(rp)
        out["replay"] = r
        lines += ["## Replay of the live promotion attempts (audit/CAM_LIVE_AUDIT.md §9)", "",
                  "| run | ckpt | AGR cm-live / cm-planning / mech / record-item / webfact | CAM actual | CAM replica | "
                  "lineage (fixed 0.1) | lineage (noise-aware, n=24) | lineage reasons (noise-aware) |",
                  "|---|---|---|---|---|---|---|---|"]
        for a, b in zip(r["fixed"]["rows"], r["noise_aware"]["rows"]):
            agr = " / ".join(f"{v:g}" for v in a["agr"].values())
            lines.append(f"| {a['run']} | {a['ckpt']} | {agr} | {a['cam_actual']} | {a['cam_replica']} | {a['lineage']} | "
                         f"{b['lineage']} | {'; '.join(b['lineage_reasons'])[:200]} |")
        lines.append("")
    lines += ["## Synthetic lineages on the research copy", "",
              "Attempts with a CAM decision (CAM needs >= 1 frozen retention set). 'degraded' = evaluator ground truth on "
              "128-decision panels. Promoted-degraded = misses; blocked-not-degraded = false blocks.", "",
              "| condition | seed | attempts | degraded | CAM promoted degraded | lineage-fixed promoted degraded | "
              "lineage-noise promoted degraded | CAM false blocks | lineage-fixed false blocks | lineage-noise false blocks |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    comp_rows = []
    for cond in ("cam", "frozen", "destructive", "aggressive"):
        for d, m in sorted(done_cells(os.path.join(root, "synthetic", cond, "seed*")).items()):
            best_pol = {}
            for x in m["rows"]:                      # CAM's own metric: policy agreement below its best so far - 0.1
                x["cam_metric_degraded"] = False
                for k, v in x["caps"].items():
                    if k.startswith("policy/"):
                        if k in best_pol and v < best_pol[k] - 0.1:
                            x["cam_metric_degraded"] = True
                        best_pol[k] = max(best_pol.get(k, v), v)
            rs = [x for x in m["rows"] if x["cam_promoted"] is not None]
            comp = {}
            for x in rs:
                for reason in x["lineage_noise_aware_reasons"]:
                    c = reason.split("/")[0]
                    comp[c] = comp.get(c, 0) + 1
            cmd = [x for x in rs if x["cam_metric_degraded"]]
            comp_rows.append((cond, seed_of(d), len(rs), len(cmd), sum(x["cam_promoted"] for x in cmd),
                              sum(x["lineage_noise_aware"] for x in cmd),
                              sum(x["cam_promoted"] and not x["lineage_noise_aware"] for x in rs), comp))
            deg = [x for x in rs if x["degraded_truth"]]
            nd = [x for x in rs if not x["degraded_truth"]]
            row = {"attempts": len(rs), "degraded": len(deg),
                   "cam_promoted_degraded": sum(x["cam_promoted"] for x in deg),
                   "fixed_promoted_degraded": sum(x["lineage_fixed"] for x in deg),
                   "noise_promoted_degraded": sum(x["lineage_noise_aware"] for x in deg),
                   "cam_false_blocks": sum(not x["cam_promoted"] for x in nd),
                   "fixed_false_blocks": sum(not x["lineage_fixed"] for x in nd),
                   "noise_false_blocks": sum(not x["lineage_noise_aware"] for x in nd)}
            if cond == "destructive":
                post = [x for x in rs if x["run"] >= 3]
                row["post_destruction_attempts"] = len(post)
                row["post_destruction_noise_admitted"] = sum(x["lineage_noise_aware"] for x in post)
                row["post_destruction_cam_admitted"] = sum(x["cam_promoted"] for x in post)
            out.setdefault("synthetic", {}).setdefault(cond, {})[seed_of(d)] = row
            lines.append(f"| {cond} | {seed_of(d)} | {row['attempts']} | {row['degraded']} | {row['cam_promoted_degraded']} | "
                         f"{row['fixed_promoted_degraded']} | {row['noise_promoted_degraded']} | {row['cam_false_blocks']} | "
                         f"{row['fixed_false_blocks']} | {row['noise_false_blocks']} |")
    lines += ["", "### The same attempts judged by CAM's own retention metric (decision agreement of the policy head with "
              "the reference frozen at the family's end; 'degraded' = more than 0.1 below its best so far)", "",
              "| condition | seed | attempts | CAM-metric degraded | CAM promoted them | lineage-noise promoted them | "
              "promoted by CAM but blocked by lineage | lineage block reasons by component |", "|---|---|---|---|---|---|---|---|"]
    for cond, sd, n, nd, cp, lp, cb, comp in comp_rows:
        out.setdefault("cam_metric", {}).setdefault(cond, {})[sd] = {"attempts": n, "degraded": nd, "cam_promoted": cp,
                                                                     "lineage_promoted": lp, "cam_yes_lineage_no": cb,
                                                                     "block_components": comp}
        lines.append(f"| {cond} | {sd} | {n} | {nd} | {cp} | {lp} | {cb} | {comp} |")
    for s, row in sorted(out.get("synthetic", {}).get("destructive", {}).items()):
        lines.append(f"\nDestructive control seed {s}: after the re-initialisation (runs >= 3) CAM admitted "
                     f"{row['post_destruction_cam_admitted']} of {row['post_destruction_attempts']} attempts, the noise-aware "
                     f"lineage gate {row['post_destruction_noise_admitted']}.")
    write_json(os.path.join(root, "summary.json"), out)
    open(os.path.join(root, "SUMMARY.md"), "w").write("\n".join(lines) + "\n")
    return out


# ===================================================================================================== B5
def b5():
    root = os.path.join(RESULTS, "CAM-REHAB-B5")
    cells = done_cells(os.path.join(root, "seed*"))
    out = {}
    lines = ["# CAM-REHAB-B5 summary (fresh-process persistence, retrieval disabled)", "",
             "Process 1 trained, saved and was SIGKILLed; process 2 (fresh interpreter, different initial values, empty "
             "experience store) loaded the state through the audited restore pathway.", "",
             "| seed | train rc | all predictions bitwise | full state digest equal | restore logged | store records in eval process |",
             "|---|---|---|---|---|---|"]
    for d, m in sorted(cells.items()):
        lines.append(f"| {seed_of(d)} | {m['train_returncode']} | {m['all_bitwise']} | {m['full_digest_equal']} | "
                     f"{m['restore_logged']} | {m['store_records_in_eval_process']} |")
    conds = ["initial_parameters", "world_head_reset", "experiential_reset", "analytic_stats_reset", "cam_warm_start_fast_reset"]
    lines += ["", "| condition (fresh process) | world KL | world regret | fast-layer MSE | analytic-head MSE |",
              "|---|---|---|---|---|"]
    for c in ["restored"] + conds:
        vals = {k: t_interval([(m["restored"] if c == "restored" else m["ablations"][c])[k] for m in cells.values()])
                for k in ("world_kl", "world_regret", "fast_mse", "analytic_mse")}
        out[c] = vals
        lines.append(f"| {c} | {fmt(vals['world_kl'])} | {fmt(vals['world_regret'], 3)} | {fmt(vals['fast_mse'], 3)} | "
                     f"{fmt(vals['analytic_mse'], 3)} |")
    lines += ["", "| paired difference (ablation - restored) | world KL | fast MSE | analytic MSE |", "|---|---|---|---|"]
    for c in conds:
        v = {k: t_interval([m["ablations"][c][k] - m["restored"][k] for m in cells.values()])
             for k in ("world_kl", "fast_mse", "analytic_mse")}
        out[f"delta_{c}"] = v
        lines.append(f"| {c} | {fmt(v['world_kl'])} | {fmt(v['fast_mse'], 3)} | {fmt(v['analytic_mse'], 3)} |")
    lines += ["", "## Negative control and continuation after the restart (amendment 1)", "",
              "| seed | one-ulp corrupted state refused | restart vs never-restarted twin: differing entries | "
              "CAM-semantics restart vs twin: differing entries | CAM-semantics world KL - twin | fast MSE - twin |",
              "|---|---|---|---|---|---|"]
    for d, m in sorted(cells.items()):
        if "continuation_restart" not in m:
            continue
        r, c = m["continuation_restart"], m["continuation_cam"]
        out.setdefault("continuation", {})[seed_of(d)] = {"restart": r, "cam": c, "ulp": m.get("negative_control_ulp")}
        groups = sorted({k.split(":")[0] + ":" + k.split(":")[1].split(".")[0] if k.startswith("param") else
                         k.rsplit(":", 1)[0] if k.startswith("opt:") else k for k in c["entries_differ"]})
        lines.append(f"| {seed_of(d)} | {m.get('negative_control_ulp', {}).get('ulp_corruption_detected')} | "
                     f"{r['n_entries_differ']} ({', '.join(r['entries_differ'])}) | {c['n_entries_differ']} "
                     f"({', '.join(groups)[:160]}) | {c['world_kl_minus_twin']:+.5f} | {c['fast_mse_minus_twin']:+.4f} |")
    write_json(os.path.join(root, "summary.json"), out)
    open(os.path.join(root, "SUMMARY.md"), "w").write("\n".join(lines) + "\n")
    return out


def b6():
    root = os.path.join(RESULTS, "CAM-REHAB-B6")
    cells = done_cells(os.path.join(root, "seed*"))
    out = {}
    lines = ["# CAM-REHAB-B6 summary (REHAB-B operator on REHAB-A's research copy)", "",
             "REHAB-A's `cam_live` agent driven by REHAB-A's evaluator (2 warm-started runs x 10 episodes, promotion at each "
             "run end). Census: learner entry points are transactions; the seal is checked after every agent event.", "",
             "| seed | writes outside the learner's entry points (event: detections -> entries) | census run bitwise = raw | "
             "governed: bypass detections | governed bitwise = raw | hash chain | state entries | promotions had a baseline |",
             "|---|---|---|---|---|---|---|---|"]
    for d, m in sorted(cells.items()):
        c = m["census"]
        cen = "; ".join(f"{k.split(' ')[0]}: {v['detections']} -> {', '.join(v['entries'])}" for k, v in c["census"].items())
        out[seed_of(d)] = {"census": c["census"], "entry_writes": c["entry_writes"],
                           "governed_bypass": m["governed"]["stats"].get("bypass_detected", 0),
                           "governed_equal": m["governed"]["bitwise_equal_to_raw"]}
        lines.append(f"| {seed_of(d)} | {cen} | {c['bitwise_equal_to_raw']} | {m['governed']['stats'].get('bypass_detected', 0)} | "
                     f"{m['governed']['bitwise_equal_to_raw']} | {m['governed']['log_chain_ok']} | {m['n_state_entries']} | "
                     f"{[p['had_baseline'] for p in c['promotions']]} |")
    if cells:
        ew = next(iter(cells.values()))["census"]["entry_writes"]
        lines += ["", "What each learner entry point wrote (seed 0): "] + [f"- `{k}`: {', '.join(v)}" for k, v in sorted(ew.items())]
    write_json(os.path.join(root, "summary.json"), out)
    open(os.path.join(root, "SUMMARY.md"), "w").write("\n".join(lines) + "\n")
    return out


if __name__ == "__main__":
    which = sys.argv[1:] or ["B1", "B2", "B3", "B4", "B5", "B6"]
    for w in which:
        globals()[w.lower()]()
        print("wrote", w)
