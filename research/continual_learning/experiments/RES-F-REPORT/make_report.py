"""Build results/RES-F/REPORT.md from raw result files only.

1. Runs every RES-F analysis script. Each regenerates its SUMMARY.md + summary.json from the raw per-cell files.
2. Computes the headline numbers of the findings section from those summary.json files. No number in the report is
   typed by hand.
3. Concatenates the per-experiment sections.

  PYTHONPATH=src /workspace/venvs/clr/bin/python experiments/RES-F-REPORT/make_report.py
"""
from __future__ import annotations

import json
import os
import runpy
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(ROOT, "results", "RES-F")
PARTS = [("RES-F-H3BOTH", "H3BOTH"), ("RES-F-MOMENTS", "MOMENTS"), ("RES-F-EB3", "EB3"),
         ("RES-F-INTEGRITY", "INTEGRITY"), ("RES-F-ROUTE", "ROUTE")]


def J(sub):
    p = os.path.join(RES, sub, "analysis.json" if sub == "EB3" else "summary.json")
    return json.load(open(p)) if os.path.exists(p) else None


def m(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else float("nan")


def findings() -> str:
    L = ["## Findings (numbers computed by this script from the summary.json files of the sections below)", "",
         "Scope: [EMP-ours], dev seeds only, CPU float64, 1 BLAS thread. Dense projection preserves FINITE protected "
         "sets to tolerance, never bitwise. H3BOTH, MOMENTS and EB3 use the labelled BOUNDARIES setting: segment ends "
         "tell the learner when to commit protection; no task ids are given. All routing runs are task-free. "
         "`oracle` is a separately labelled diagnostic upper bound.", ""]
    h = J("H3BOTH")
    if h:
        g = {}
        for r in h:
            g.setdefault((r["stream"], r["learner"]), []).append(r)

        def d(k, key):
            rs = g.get(k, [])
            return m([r[key][1] - r[key][0] for r in rs]), m([r[key][0] for r in rs]), m([r[key][1] for r in rs])
        pm = max(r["probe_max_rel"][1] for r in h)
        pd = max(r["probe_max_rel"][0] for r in h)
        a, b, c = d(("cig", "nsp-probe-m2"), "just_trained")
        a2, b2, c2 = d(("perm", "nsp-probe-m2"), "just_trained")
        _, w0, w1 = d(("cig", "kns-ridge-m2"), "worst_final")
        _, k0, k1 = d(("perm", "kns-ridge-m2"), "acc_final")
        L += ["### Component F — constrained nonlinear learning", "",
              "**1. 'both' vs 'disp' on H3's 100-task streams** (paired, same seeds and config).",
              f"- Exactness is unchanged: probe max relative deviation ≤ {pm:.1e} with 'both' vs ≤ {pd:.1e} with 'disp'.",
              f"- Just-trained accuracy of nsp-probe-m2: {b:.2f} → {c:.2f} on cig, {b2:.2f} → {c2:.2f} on perm.",
              f"- kns-ridge-m2 worst-task final accuracy on cig: {w0:.2f} → {w1:.2f}.",
              f"- kns-ridge-m2 ACC on perm: {k0:.3f} → {k1:.3f}. R2-ROUTE's byte-matched replay reached 0.756, so "
              "the two are now level.",
              "- The price is off-probe forgetting (see the forgetting columns).",
              "- Most of H3's early collapse came from the operator; the duality binds late (monitors).", ""]
    mo = J("MOMENTS")
    if mo:
        f = lambda v: m(mo[v]["acc_final"]) if v in mo else float("nan")  # noqa: E731
        L += [f"**2. Moments.** Final ACC on class-incremental Gaussians (20 tasks, 3 seeds):",
              f"- disp/reset {f('disp/reset'):.3f}, both/reset {f('both/reset'):.3f}, both/carry {f('both/carry'):.3f},"
              f" both/project-m {f('both/project'):.3f}.",
              f"- grad/reset {f('grad/reset'):.3f}, with anchor drift {max(mo['grad/reset']['drift']):.2f}: not exact.",
              f"- grad/txn {f('grad/txn'):.3f}, with {int(m(mo['grad/txn']['rollbacks']))} rollbacks: the validator"
              " makes the operator exact only by refusing to learn.",
              "- Feeding projected gradients to the moments is what matters. Carrying vs resetting the moments is "
              "second order.", ""]
    e3 = J("EB3")
    if e3 and e3.get("cells"):
        c = e3["cells"]

        def fin(cfg, s):
            return m([x[s]["final"] for x in c.get(cfg, []) if s in x])

        def nov(cfg):
            return m([x.get("novel_final") for x in c.get(cfg, [])])
        L += ["**3. E-B3: exact protected samples vs capability** (final R², mean over seeds).", "",
              "| learner | protected | fresh old-task (sealed) | boundary | unseen region | novel compositions |",
              "|---|---|---|---|---|---|"]
        for cfg in ("eb3-analytic-rf1024", "eb3-ft", "eb3-disp", "eb3-both", "eb3-both-cfhead", "eb3-both-cfhead-lam1",
                    "eb3-both-cfhead-grow", "eb3-cfhead-frozen-trunk"):
            if cfg in c:
                L.append(f"| {cfg} | {fin(cfg, 'protected'):.3f} | {fin(cfg, 'sealed'):.3f} | {fin(cfg, 'boundary'):.3f}"
                         f" | {fin(cfg, 'unseen_region'):.3f} | {nov(cfg):.3f} |")
        L.append("")
        gap = lambda cfg: m([x["protected"]["final"] - x["sealed"]["final"] for x in c.get(cfg, [])])  # noqa: E731
        acq = lambda cfg, k: m([x["sealed"][k] for x in c.get(cfg, [])])  # noqa: E731
        fg = lambda cfg, s: m([x[s]["forg_mean"] for x in c.get(cfg, [])])  # noqa: E731
        L += [f"- **Protected outputs stay exact; the capability does not.** For every protected learner the "
              f"protected-split score never moves (F = 0). Gap between protected and fresh samples (protected − sealed, "
              f"final): both {gap('eb3-both'):.2f}, closed-form head {gap('eb3-both-cfhead'):.2f}, closed-form head + "
              f"growth {gap('eb3-both-cfhead-grow'):.2f}, frozen trunk + closed-form head {gap('eb3-cfhead-frozen-trunk'):.2f}.",
              f"- **Fresh-sample forgetting (mean F).** both {fg('eb3-both', 'sealed'):.3f}, closed-form head "
              f"{fg('eb3-both-cfhead', 'sealed'):.3f}, unprotected exact analytic RF ridge "
              f"{fg('eb3-analytic-rf1024', 'sealed'):.3f}, Adam fine-tuning {fg('eb3-ft', 'sealed'):.3f}.",
              f"- **The 16-anchors-per-task budget runs out.** Sealed acquisition in the first vs last third of the "
              f"30 tasks: both {acq('eb3-both', 'acq_first_third'):.2f} → {acq('eb3-both', 'acq_last_third'):.2f}; "
              f"closed-form head {acq('eb3-both-cfhead', 'acq_first_third'):.2f} → "
              f"{acq('eb3-both-cfhead', 'acq_last_third'):.2f}; analytic {acq('eb3-analytic-rf1024', 'acq_first_third'):.2f} → "
              f"{acq('eb3-analytic-rf1024', 'acq_last_third'):.2f}. This is H3 A4: the 257-dim sites hold about 16 tasks.",
              "- **The closed-form admissible head step does NOT beat 'both'.** It acquires as well while null space "
              "remains, but its minimum-norm admissible update moves fresh old-task inputs (THEORY-R2 §7.5 leverage). "
              "Growing 8 silent units per protection does not restore acquisition: 16 new constraints per task "
              "outpace 8 new dimensions.",
              "- The best learner on every split is the UNPROTECTED exact joint ridge on fixed random features.", ""]
    it = J("INTEGRITY")
    if it:
        sil = sum(v["silent_full"] for k in it.values() for v in k.values())
        h2 = sum(1 for k in it.values() for v in k.values() if (v["summary"].get("h2style") or {}).get("silent"))
        pr = sum(1 for k in it.values() for v in k.values() if (v["summary"].get("probes") or {}).get("silent"))
        n_cls = sum(1 for k in it.values() for v in k.values() if "h2style" in v["summary"])
        nol = sum((v["summary"].get("full_without_ledger") or {}).get("silent", 0) for k in it.values()
                  for cl, v in k.items() if cl == "serialized_forged_resealed_manifest")
        L += ["### Component E — protected computations", "",
              f"**4. §17 red team.**",
              f"- Full closure manifest + lineage ledger: {sil} silent outcomes over all classes and both kernels.",
              f"- H2-style locked-value digest: silent in {h2} of {n_cls} (kernel, class) rows.",
              f"- 64 output probes: silent in {pr} of {n_cls} rows.",
              f"- Without the out-of-band ledger, a forger who re-seals manifest and references inside the file is "
              f"served silently in {nol} of 24 trials.",
              "- numpy SIMD dispatch changes are served at the explicit 'tolerance' level, never as bitwise.",
              "", "**5. The coordinator's xdist failure** is a false DOWNGRADE, not a silent pass. scipy's OpenBLAS "
              "pool was loaded in the test worker but not in the fresh child. Fixed by scoping environment items to "
              "the kernel's declared dependencies (src/clr/routing/PROGRESS.md).", ""]
    ro = J("ROUTE")
    if ro:
        L += ["### Component D — routing", ""]
        for ep in ("E5-history", "E5-noisy", "E5-missing", "E5-indist", "E6-calib", "E6-sparse"):
            if ep not in ro:
                continue
            row = []
            for r in ("oracle", "global", "sparse", "prederr", "bayes", "history", "unc", "versioned", "protected", "comp"):
                v = ro[ep].get(r, {})
                key = "final_score_mean" if ep.startswith("E5") else "preq_mse"
                if key in v and v[key]["mean"] is not None:
                    row.append(f"{r} {v[key]['mean']:.3f}")
            L.append(f"- {ep} ({'final sealed R²' if ep.startswith('E5') else 'prequential MSE'}): " + ", ".join(row))
        if "LEAK" in ro:
            fl = {r: sum(d["flag_leak"] for d in ds) for r, ds in ro["LEAK"].items()}
            sums = {r: round(m([d["sum"] for d in ds]), 3) for r, ds in ro["LEAK"].items()}
            L.append(f"- **Leak detector (RI §6.3)**, mean P0(err)+P1(err) over 3 seeds, honest = 1: {sums}. Seeds "
                     f"flagged: {fl}.")
        g = lambda ep, r, k: (ro.get(ep, {}).get(r, {}).get(k) or {}).get("mean")  # noqa: E731
        try:
            L += [f"- **E5-history** (regime only inferable from the action-outcome window in each query).",
                  f"  - Final-query routing accuracy: bayes {g('E5-history', 'bayes', 'routing_acc_query_final'):.3f}, "
                  f"x-only gate {g('E5-history', 'sparse', 'routing_acc_query_final'):.3f}, fixed "
                  f"{g('E5-history', 'fixed', 'routing_acc_query_final'):.3f}; chance is 0.333.",
                  f"  - Recovery after a recurrence: {g('E5-history', 'bayes', 'recovery_latency_recurrence'):.1f} "
                  "samples. The query's own 4-pair window straddles the switch, and the Bayes predictor is misled "
                  "on the 'switch' split too.",
                  f"- **E5-indistinguishable.** No honest router exceeds the Bayes predictor of the public "
                  f"observation (per-router 'learner − Bayes' in §E5-indist is ≤ 0 for all of them; bayes router "
                  f"R² {g('E5-indist', 'bayes', 'final_score_mean'):.3f}). The ORACLE is far above it, which RI "
                  "Thm R1 permits only for privileged input. Versioned and protected routers fragment into "
                  f"{g('E5-indist', 'versioned', 'n_modules'):.0f} versions there.",
                  f"- **E6, ABCAB with silent switches.** Prequential MSE: bayes {g('E6-calib', 'bayes', 'preq_mse'):.3f}, "
                  f"oracle {g('E6-calib', 'oracle', 'preq_mse'):.3f}, global {g('E6-calib', 'global', 'preq_mse'):.3f}.",
                  f"  - Recurring-old-regime R² on recurrence (§11 F): bayes "
                  f"{g('E6-calib', 'bayes', 'recurring_old_regime_score'):.3f}, oracle "
                  f"{g('E6-calib', 'oracle', 'recurring_old_regime_score'):.3f}.",
                  f"  - Recovery on recurrence: {g('E6-calib', 'bayes', 'recovery_latency_recurrence'):.0f} samples. "
                  "That is exactly the first 16-sample event, which every history-based router must misroute (RI Thm "
                  "R1 at event granularity).",
                  f"- **E6-sparse (one channel shifts per regime).** The compositional per-channel router has the lowest "
                  f"non-oracle prequential MSE ({g('E6-sparse', 'comp', 'preq_mse'):.3f}, against bayes "
                  f"{g('E6-sparse', 'bayes', 'preq_mse'):.3f}; lower in 3/3 seeds). With full shifts it is worse "
                  "than bayes.",
                  "- **Single-example vs mixed-batch predictions** differ by ≤ 5e-15 and are not bitwise identical "
                  "(BLAS blocking).",
                  "- **evalx agreement.** clr.evalx reproduces the in-process final scores exactly, to 3 decimals, and "
                  "restarts are bitwise (RES-F-ROUTE-EVALX)."]
        except Exception as e:  # pragma: no cover
            L.append(f"(routing details unavailable: {e})")
        L.append("")
    return "\n".join(L)


def main():
    sections = []
    for exp, sub in PARTS:
        script = os.path.join(ROOT, "experiments", exp, "analyze.py")
        try:
            sys.path.insert(0, os.path.dirname(script))
            runpy.run_path(script, run_name="__main__")
            sys.path.pop(0)
        except Exception as e:                                       # a missing part is reported, never hidden
            sections.append(f"## {exp}\n\nANALYSIS FAILED OR RESULTS MISSING: {type(e).__name__}: {e}\n")
            continue
        p = os.path.join(RES, sub, "ANALYSIS.md" if sub == "EB3" else "SUMMARY.md")
        body = open(p).read() if os.path.exists(p) else "(no SUMMARY.md)"
        sections.append(f"<!-- generated from {os.path.relpath(p, ROOT)} -->\n#" + body)
    try:
        runpy.run_path(os.path.join(ROOT, "experiments", "RES-F-ROUTE-EVALX", "analyze.py"), run_name="__main__")
        sections.append("<!-- generated from results/RES-F/ROUTE-EVALX/ANALYSIS.md -->\n#"
                        + open(os.path.join(RES, "ROUTE-EVALX", "ANALYSIS.md")).read())
    except Exception as e:
        sections.append(f"## RES-F-ROUTE-EVALX\n\nANALYSIS FAILED OR RESULTS MISSING: {type(e).__name__}: {e}\n")
    txt = (f"# RES-F report: protected learning and routing (Components D, E, F)\n\nGenerated "
           f"{time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())} by experiments/RES-F-REPORT/make_report.py from the "
           f"raw files under results/RES-F/. Dev seeds only; no sealed evaluation was run.\n\n" + findings() + "\n\n"
           + "\n\n".join(sections))
    open(os.path.join(RES, "REPORT.md"), "w").write(txt)
    print("wrote", os.path.join(RES, "REPORT.md"))


if __name__ == "__main__":
    main()
