"""REPRO-2 item 8: compare builder-code reruns of run_sanity.py with the builder's runs/, recompute the reported
metrics from the raw R matrices with our own code (final, min task, forgetting mean/max, held-out) and compare with
the builder's clr.metrics.summarize; summarise independent implementations and the descriptor ablation."""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats import fmt
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))
B = os.path.join(R, "results", "baselines_sanity", "runs")
C = os.path.join(R, "reviews", "repro", "code", "REPRO-2", "baselines")


def own(rec):
    # REPORT.md section 5 definition, re-implemented: forgetting = max-previous - final, where max-previous is the best
    # of the task's just-trained score (last within-task curve point) and its scores in every evaluation row BEFORE the
    # final one (so it can be negative); learn = last curve point.
    Rm = np.array(rec["result"]["R"], float); fin = Rm[-1]; T = len(fin)
    diag = np.array([c[-1] for c in rec["result"]["curves"]], float)
    rows = rec["result"]["eval_rows"]
    best = diag.copy()
    for k, t in enumerate(rows[:-1]):
        for i in range(min(t + 1, T)):
            best[i] = max(best[i], Rm[k, i])
    f = (best - fin)[:T - 1]
    return dict(final=float(np.nanmean(fin)), min=float(np.nanmin(fin)), fmean=float(np.nanmean(f)), fmax=float(np.nanmax(f)),
                held=float(np.mean(rec["heldout_scores"])) if rec.get("heldout_scores") else None)


out = {}
for d, tag in ((os.path.join(C, "runs"), "rerun"), (os.path.join(C, "runs_nodesc"), "nodesc")):
    for p in sorted(glob.glob(os.path.join(d, "*", "*.json"))):
        rec = json.load(open(p)); st = os.path.basename(os.path.dirname(p)); lab = rec["learner_label"]; s = rec["seed"]
        m = own(rec)
        if tag == "rerun" and s <= 2:
            th = json.load(open(os.path.join(B, st, os.path.basename(p))))
            m["identical_R"] = rec["result"]["R"] == th["result"]["R"]
            m["identical_held"] = rec.get("heldout_scores") == th.get("heldout_scores")
        out.setdefault((tag, st, lab), {})[s] = m
for p in sorted(glob.glob(os.path.join(C, "indep", "*.json"))):
    r = json.load(open(p))
    m = dict(final=r["final"], min=r["min_task"], fmean=r["forgetting_mean"], fmax=r["forgetting_max"], held=r["heldout"])
    out.setdefault(("indep", r["stream"], r["learner"]), {})[r["seed"]] = m
for key in sorted(out):
    seeds = out[key]
    print(f"\n{key[0]} {key[1]} {key[2]}  seeds {sorted(seeds)}")
    idt = [seeds[s].get("identical_R") for s in sorted(seeds) if "identical_R" in seeds[s]]
    if idt:
        print(f"   identical R to builder (seeds 0-2): {idt}; held-out identical: {[seeds[s].get('identical_held') for s in sorted(seeds) if 'identical_held' in seeds[s]]}")
    for grp, ss in (("s0-2", [0, 1, 2]), ("s3-4", [3, 4]), ("all", [0, 1, 2, 3, 4])):
        ss = [s for s in ss if s in seeds]
        if not ss or (grp == "all" and len(ss) == len([s for s in [0, 1, 2] if s in seeds])):
            continue
        line = "   " + grp + ": " + "; ".join(f"{k} {fmt([seeds[s][k] for s in ss])}" for k in ("final", "min", "fmean", "fmax", "held")
                                           if seeds[ss[0]].get(k) is not None)
        print(line)
        if grp == "s0-2" or grp == "s3-4":
            print("      per-seed final: " + str([round(seeds[s]["final"], 4) for s in ss]) +
                  ("  held: " + str([round(seeds[s]["held"], 4) for s in ss]) if seeds[ss[0]].get("held") is not None else ""))
json.dump({" | ".join(k): v for k, v in out.items()}, open(os.path.join(C, "baselines_summary.json"), "w"), indent=1)
