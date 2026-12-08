"""Aggregate RES-F-ROUTE cells into results/RES-F/ROUTE/SUMMARY.md + summary.json (mean ± 95% t half-width over
dev seeds; per-seed values in summary.json). Compares with the bounds of theory/ROUTING_IMPOSSIBILITY.md."""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
from scipy.stats import t as tdist

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "results", "RES-F", "ROUTE")
sys.path.insert(0, os.path.dirname(__file__))
from run import EPISODES, ROUTER_ORDER  # noqa: E402


def ci(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if not len(v):
        return None, None, []
    h = float(tdist.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None
    return float(v.mean()), h, v.tolist()


def fmt(m, h, d=3):
    if m is None:
        return "–"
    return f"{m:.{d}f}" + (f" ± {h:.{d}f}" if h is not None else "")


def load(pattern):
    out = {}
    for f in glob.glob(os.path.join(OUT, pattern)):
        if not os.path.exists(f + ".DONE"):
            continue
        d = json.load(open(f))
        out.setdefault((d.get("episode", "LEAK"), d["router"]), []).append(d)
    return out


def main():
    cells = load("E*__*__*.json")
    summary = {}
    lines = ["# RES-F-ROUTE summary (dev seeds; mean ± 95% t half-width; [EMP-ours])", "",
             "Learners never receive task labels, boundaries, seeds or mechanism ids; `oracle` is the separately "
             "labelled diagnostic upper bound (true regime supplied by the evaluator). Routing accuracy maps each "
             "learner module (persistent uid) to the regime that supplied most of its committed samples "
             "(evaluator-side).", ""]
    keys = [("final_score_mean", "final sealed R² (mixed batch)"), ("routing_acc_stream", "routing acc (stream, prequential)"),
            ("routing_acc_query_final", "routing acc (final queries)"), ("commit_purity", "commit purity"),
            ("n_modules", "modules"), ("recovery_latency_first", "recovery latency, first appearance (samples)"),
            ("recovery_latency_recurrence", "recovery latency, recurrence"), ("novelty_detect_first", "novelty detected (first 64)"),
            ("false_novelty_recurrence", "false novelty on recurrence"), ("incorrect_reuse_first", "incorrect reuse (first 64)"),
            ("old_to_new_route_drift", "old->new route drift"), ("preq_mse", "prequential MSE"), ("savings", "savings"),
            ("current_regime_score", "current-regime R² (F)"), ("recurring_old_regime_score", "recurring-old-regime R² (F)"),
            ("protected_probe_kept", "protected routing decisions kept"),
            ("single_vs_mixed_max_abs", "single vs mixed max |d|"),
            ("single_vs_mixed_bitwise_frac", "single vs mixed bitwise frac")]
    for ep in EPISODES:
        rows = [(r, cells.get((ep, r), [])) for r in ROUTER_ORDER if (ep, r) in cells]
        if not rows:
            continue
        lines += [f"## {ep}", ""]
        extra = ""
        b = [d.get("bayes_score_mean") for _, ds in rows for d in ds if d.get("bayes_score_mean") is not None]
        if b:
            extra = f" Bayes predictor of the public observation (privileged-free ceiling): {np.mean(b):.3f}."
        kl = [d.get("kl_per_observation") for d in cells.get((ep, "oracle"), []) if d.get("kl_per_observation")]
        if kl:
            K = np.array(kl[0])
            off = K[~np.eye(len(K), dtype=bool)]
            mk = float(off.min())
            extra += (f" Min per-observation KL between regimes (oracle plug-in, seed 0): {mk:.1f} nats ⇒ RI Thm Q3 "
                      f"pair error after W obs ≥ ½e^(−W·KL) ({0.5 * np.exp(-mk):.1e} at W = 1); Cor Q3.1: ≥ π_min "
                      f"misroutings per unannounced switch (the switch sample itself, Thm R1).")
        lines.append(f"Seeds per cell: {max(len(ds) for _, ds in rows)}.{extra}")
        lines.append("")
        cols = [k for k, _ in keys if any(d.get(k) is not None for _, ds in rows for d in ds)]
        lines.append("| router | " + " | ".join(dict(keys)[k] for k in cols) + " |")
        lines.append("|" + "---|" * (len(cols) + 1))
        for r, ds in rows:
            vals = []
            for k in cols:
                m, h, v = ci([d.get(k) for d in ds])
                summary.setdefault(ep, {}).setdefault(r, {})[k] = {"mean": m, "ci95": h, "per_seed": v}
                if k == "single_vs_mixed_max_abs":
                    vals.append("–" if m is None else f"{max(v):.1e}")
                else:
                    vals.append(fmt(m, h, 1 if k in ("n_modules",) or "latency" in k else 3))
            lines.append(f"| {r}{' (ORACLE)' if r == 'oracle' else ''} | " + " | ".join(vals) + " |")
        if ep == "E5-history":
            lines += ["", "Switch split (query from regime r, history window from another regime; every learner — "
                      "including the Bayes predictor — is misled by construction):", ""]
            for r, ds in rows:
                sw = [np.mean([v["learner"] for v in d["switch_split"].values()]) for d in ds if d.get("switch_split")]
                bs = [np.mean([v["bayes"] for v in d["switch_split"].values()]) for d in ds if d.get("switch_split")]
                m, h, _ = ci(sw)
                lines.append(f"- {r}: learner {fmt(m, h)}; Bayes {np.mean(bs):.3f}" if bs else f"- {r}: –")
        if ep == "E5-indist":
            lines += ["", "Indistinguishable control (RI Thm R1): a learner above the Bayes score beyond its CI would "
                      "indicate leaked information.", ""]
            for r, ds in rows:
                diff = [d["final_score_mean"] - d["bayes_score_mean"] for d in ds if d.get("bayes_score_mean") is not None]
                m, h, _ = ci(diff)
                flag = (m is not None and h is not None and m - h > 0)
                lines.append(f"- {r}: learner − Bayes = {fmt(m, h)}{'  **ABOVE BAYES**' if flag else ''}")
        lines.append("")
    # leak detector
    leak = {}
    for f in glob.glob(os.path.join(OUT, "LEAK__*.json")):
        if os.path.exists(f + ".DONE"):
            d = json.load(open(f))
            leak.setdefault(d["router"], []).append(d)
    if leak:
        lines += ["## Leak detector (RI §6.3): P0(err) + P1(err) on regimes with identical history laws", "",
                  "Every learner without privileged information has expected sum exactly 1 (ties count ½); a 95% "
                  "interval entirely below 1 flags leakage. 2000 test episodes per seed.", "",
                  "| router | sum per seed | intervals | flagged |", "|---|---|---|---|"]
        for r in ROUTER_ORDER:
            if r in leak:
                ds = sorted(leak[r], key=lambda d: d["seed"])
                lines.append(f"| {r} | {', '.join(f'{d['sum']:.3f}' for d in ds)} | "
                             f"{'; '.join(f'[{d['sum_95%_interval'][0]:.2f}, {d['sum_95%_interval'][1]:.2f}]' for d in ds)} | "
                             f"{sum(d['flag_leak'] for d in ds)}/{len(ds)} |")
                summary.setdefault("LEAK", {})[r] = ds
        lines.append("")
    nov = {}
    for f in glob.glob(os.path.join(OUT, "NOVELTY__*.json")):
        if os.path.exists(f + ".DONE"):
            d = json.load(open(f))
            nov.setdefault(d["router"], []).append(d)
    if nov:
        lines += ["## Unknown-context detection: E5-history with regime 2 withheld from training", "",
                  "| router | AUROC P(new) novel vs known | P(new) known | P(new) novel | UNKNOWN rate novel | UNKNOWN rate known | modules |",
                  "|---|---|---|---|---|---|---|"]
        for r, ds in nov.items():
            g = lambda k: fmt(*ci([d.get(k) for d in ds])[:2])  # noqa: E731
            lines.append(f"| {r} | {g('auroc_pnew')} | {g('pnew_known_mean')} | {g('pnew_novel_mean')} | "
                         f"{g('unknown_rate_novel')} | {g('unknown_rate_known')} | {g('n_modules')} |")
            summary.setdefault("NOVELTY", {})[r] = ds
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=str)
    open(os.path.join(OUT, "SUMMARY.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
