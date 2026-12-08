"""Paired comparison of H3's published proj='disp' stream runs with the RES-F proj='both' reruns (same seeds, config).
Writes results/RES-F/H3BOTH/SUMMARY.md and summary.json."""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from clr.core import RunResult  # noqa: E402
from clr.metrics import summarize  # noqa: E402

OUT = os.path.join(ROOT, "results", "RES-F", "H3BOTH")
H3 = os.path.join(ROOT, "proposals", "H3", "results", "streams")


def rr(d):
    r = d["result"]
    return RunResult(r["learner"], r["stream"], r["setting"], np.array(r["R"], float), r["eval_rows"], r["curves"],
                     r["resources"], r["wall_s"], r.get("meta", {}))


def phase_jt(d, frac=0.2):
    """just-trained (diagonal) accuracy, early / late 20% of tasks, from the per-task curves' last point."""
    cur = d["result"]["curves"]
    jt = np.array([c[-1] for c in cur])
    k = max(1, int(len(jt) * frac))
    return float(jt[:k].mean()), float(jt[-k:].mean()), jt


def tci(v):
    v = np.asarray([x for x in v if x is not None], float)
    if len(v) < 2:
        return float(v.mean()) if len(v) else None, None
    from scipy.stats import t
    h = t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return float(v.mean()), float(h)


def main():
    rows = []
    for f in sorted(glob.glob(os.path.join(OUT, "*-both__*.json"))):
        if not os.path.exists(f + ".DONE"):
            continue
        b = json.load(open(f))
        s, l, sd = b["stream"], b["base_learner"], b["seed"]
        fd = os.path.join(H3, f"{s}__{l}__{sd}.json")
        if not os.path.exists(fd):
            continue
        d = json.load(open(fd))
        sb, sdp = summarize(rr(b)), summarize(rr(d))
        eb, lb, _ = phase_jt(b)
        ed, ld, _ = phase_jt(d)
        mon = b.get("monitors", [])

        def mfrac(i, key):
            if i >= len(mon) or not mon[i].get("opt"):
                return None
            v = mon[i]["opt"][key]
            return [None if x is None else round(x, 3) for x in v]
        nul = [m.get("nullity") for m in b.get("log", [])]
        sat = next((i for i, n in enumerate(nul) if n and n[-1] == 0), None)
        rows.append({"stream": s, "learner": l, "seed": sd,
                     "acc_final": [sdp["acc_final"], sb["acc_final"]],
                     "worst_final": [sdp["acc_final_min"], sb["acc_final_min"]],
                     "just_trained": [sdp["learning_acc"], sb["learning_acc"]],
                     "jt_early": [ed, eb], "jt_late": [ld, lb],
                     "forgetting_max": [sdp["forgetting_max"], sb["forgetting_max"]],
                     "forgetting_mean": [sdp["forgetting_mean"], sb["forgetting_mean"]],
                     "probe_max_rel": [d.get("audit", {}).get("audit_max_rel"), b.get("audit", {}).get("audit_max_rel")],
                     "routing_acc": [d.get("routing_acc"), b.get("routing_acc")],
                     "both_disp_energy_kept_task1": mfrac(1, "disp_energy_kept_frac"),
                     "both_grad_energy_kept_task1": mfrac(1, "grad_energy_kept_frac"),
                     "both_grad_energy_kept_last": mfrac(len(mon) - 1, "grad_energy_kept_frac"),
                     "both_committed_over_proposed_last": mfrac(len(mon) - 1, "committed_over_proposed_norm"),
                     "head_nullity_sat_task_both": sat, "final_nullity_both": nul[-1] if nul else None,
                     "wall_s_both": b["wall_s"]})
    json.dump(rows, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    lines = ["# RES-F-H3BOTH: H3 100-task streams, projection 'disp' (H3 published) vs 'both' (RES-F rerun)", "",
             "Paired by (stream, learner, seed); identical config except the projection operator. [EMP-ours] for "
             "'both'; 'disp' numbers recomputed here from H3's committed result files with clr.metrics.summarize. "
             "Setting: BOUNDARIES (boundary-aware, labelled). Values: disp -> both.", "",
             "| stream | learner | seed | ACC final | worst task final | just-trained | jt first 20% | jt last 20% | "
             "forgetting max | probe max rel dev | head nullity 0 at task (both) |", "|" + "---|" * 11]
    f = lambda a: f"{a[0]:.3f} -> {a[1]:.3f}" if None not in a else str(a)  # noqa: E731
    for r in rows:
        pr = r["probe_max_rel"]
        lines.append(f"| {r['stream']} | {r['learner']} | {r['seed']} | {f(r['acc_final'])} | {f(r['worst_final'])} | "
                     f"{f(r['just_trained'])} | {f(r['jt_early'])} | {f(r['jt_late'])} | {f(r['forgetting_max'])} | "
                     f"{pr[0]:.1e} -> {pr[1]:.1e} | {r['head_nullity_sat_task_both']} |")
    lines += ["", "## Paired differences (both - disp), mean ± 95% t half-width over seeds", "",
              "| stream | learner | n | d ACC final | d just-trained | d jt last 20% | d forgetting max |",
              "|---|---|---|---|---|---|---|"]
    groups = {}
    for r in rows:
        groups.setdefault((r["stream"], r["learner"]), []).append(r)
    for (s, l), rs in sorted(groups.items()):
        def d(key):
            m, h = tci([x[key][1] - x[key][0] for x in rs])
            return f"{m:+.3f}" + (f" ± {h:.3f}" if h is not None else "")
        lines.append(f"| {s} | {l} | {len(rs)} | {d('acc_final')} | {d('just_trained')} | {d('jt_late')} | "
                     f"{d('forgetting_max')} |")
    lines += ["", "Monitors of 'both' (first seed of each pair; per site = input, hidden, head): gradient energy kept by "
              "the projection at task 1 and at the last task; committed/proposed displacement norm at the last task.", ""]
    for r in rows:
        if r["seed"] == min(x["seed"] for x in groups[(r["stream"], r["learner"])]):
            lines.append(f"- {r['stream']} {r['learner']}: grad kept t1 {r['both_grad_energy_kept_task1']}, last "
                         f"{r['both_grad_energy_kept_last']}; committed/proposed last {r['both_committed_over_proposed_last']}; "
                         f"final nullity {r['final_nullity_both']}")
    open(os.path.join(OUT, "SUMMARY.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
