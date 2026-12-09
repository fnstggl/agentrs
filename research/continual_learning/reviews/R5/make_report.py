"""Generate reviews/R5/REPORT.md (+ figures/, report_data/) from the RAW result files of the registered R5 manifests
(EVAL-P5). Nothing is typed in by hand: every number comes from results/R5-SCREEN-*/<cell>/ (R.npz, curves.json,
checks.json, metrics.json, resources.json, env.json, cell.json) through experiments/R5-PLAN/famx.py, the tuning
selections results/R5/tuning/<FAM>/SELECTION.json, and the frozen-prediction index + reading rules
(reviews/R5/predictions/PREDICTIONS_INDEX.json, reviews/R5/prediction_rules.py).

    PYTHONPATH=src python reviews/R5/make_report.py          # rerun at any time; partial results are labelled
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.append(os.path.join(ROOT, "experiments", "R5-PLAN"))
sys.path.append(HERE)

from clr.evalx import registry as reg  # noqa: E402
from clr.evalx.runner import cells_of  # noqa: E402
import famx  # noqa: E402
import prediction_rules as PR  # noqa: E402

FIG = os.path.join(HERE, "figures")
DATA = os.path.join(HERE, "report_data")
ORDER = ["EB1", "EB3", "EB4", "EB5", "EB6", "EB7", "EB8", "EB9", "EB12"]
FAMNAME = {"EB1": "E-B1 exact compatible learning", "EB3": "E-B3 generalisation under protected updates",
           "EB4": "E-B4 hidden recurring mechanisms (+ E-B11 persistence)", "EB5": "E-B5 contextual conflict",
           "EB6": "E-B6 mechanism revision and recurrence", "EB7": "E-B7 feature expansion",
           "EB8": "E-B8 long-horizon plasticity (h1000)", "EB9": "E-B9 novel causal compositions",
           "EB12": "E-B12 fixed-memory Pareto frontier (base E-B4, 480 tasks)"}
KEYS = {"EB1": ["family.low_energy_final_mean", "family.low_energy_unit_probe_mean", "family.ordinary_final_mean",
                "family.span_final"],
        "EB3": ["family.fresh_final_mean", "family.boundary_final_mean", "family.unseen_region_final_mean",
                "family.novel_zero_shot", "family.protected_minus_fresh_gap"],
        "EB4": ["family.trained_final_mean", "family.novel_comp_mean", "family.novelslot_mean", "bayes_trained_mean"],
        "EB5": ["family.regime_final_mean", "family.switch_final_mean", "bayes_trained_mean"],
        "EB6": ["family.current_regime_final", "family.mean_over_phase_ends", "family.savings",
                "family.final_on_same_regime_old_phases", "family.final_on_other_regimes"],
        "EB7": ["family.phase1_final_mean", "family.phase2_final_mean", "family.phase1_forgetting_mean",
                "family.shell_final"],
        "EB8": ["family.acq_early", "family.acq_late", "family.acq_new_mech", "family.acq_novel",
                "family.acq_minus_fresh_mean"],
        "EB9": ["family.novel_zero_shot", "family.novel_sealed_zero_shot", "family.novelslot_zero_shot",
                "family.unseen_region_mean", "family.few_shot_cumulative", "family.few_shot_fresh"],
        "EB12": ["family.novel_comp_mean", "family.novelslot_mean"]}
COMMON = ["final_mean", "forgetting_mean", "forgetting_worst", "diag_mean", "diag_minus_fresh_mean",
          "diag_late_minus_early"]
GROUP = {"replay": "baseline", "derpp": "baseline", "ridge": "baseline", "ridge_disc": "baseline", "knn": "baseline",
         "hashmap": "baseline", "fresh": "reference", "joint": "reference", "rex0": "REX", "rexc": "REX",
         "rex0-gateoff": "REX", "rexc-design": "REX", "v0p": "VCEN", "v1": "VCEN", "v1-routoff": "VCEN",
         "v0p_schema": "VCEN-schema", "v1_schema": "VCEN-schema", "mech-layout": "RES-E mech",
         "mech-nolayout": "RES-E mech", "certgate": "IMPL-B", "crisp-design": "IMPL-B",
         "crisp-posthoc100": "IMPL-B", "crisp-design-schema": "IMPL-B", "crisp-posthoc100-schema": "IMPL-B"}
COLORS = {"baseline": "#4C72B0", "reference": "#8C8C8C", "REX": "#DD8452", "VCEN": "#55A868",
          "VCEN-schema": "#8DD3A0", "RES-E mech": "#C44E52", "IMPL-B": "#937860", "other": "#8172B3"}


def fmt(m, lo=None, hi=None, d=3):
    if m is None or (isinstance(m, float) and not math.isfinite(m)):
        return "–"
    s = f"{m:.{d}f}"
    if lo is not None and hi is not None:
        s += f" [{lo:.{d}f}, {hi:.{d}f}]"
    return s


def fam_of(exp_id: str) -> str:
    return exp_id[len("R5-SCREEN-"):].split("-")[0]


def split_config(cfg: str, variants: set) -> tuple[str, str]:
    for v in sorted(variants, key=len, reverse=True):
        if cfg.startswith(v + "-"):
            return v, cfg[len(v) + 1:]
    v, _, a = cfg.partition("-")
    return v, a


def collect() -> tuple[dict, dict]:
    A: dict = {}
    status: dict = {}
    for mp in sorted(glob.glob(os.path.join(ROOT, "experiments", "R5-SCREEN-*", "manifest.json"))):
        m = reg.load_manifest(mp)
        exp = m["exp_id"]
        fam = fam_of(exp)
        root = os.path.join(ROOT, "results", exp)
        variants = {a.split("/")[0] for a in m["architecture"].get("arms", {})}
        st = {"done": 0, "failed": 0, "pending": 0, "failures": []}
        for c in cells_of(m):
            d = os.path.join(root, c["label"])
            var, arm = split_config(c["config"], variants)
            e = A.setdefault(fam, {}).setdefault(c["config"], {"variant": var, "arm": arm, "seeds": {},
                                                                 "role": c.get("role"), "exp": exp,
                                                                 "tuned_from": c["learner"].get("tuned_from")})
            if os.path.exists(os.path.join(d, "DONE.json")):
                try:
                    e["seeds"][int(c["seed"])] = famx.cell_metrics(d, c["episode"]["kwargs"].get("family"))
                    st["done"] += 1
                except Exception as ex:  # noqa: BLE001 - a broken artefact is reported, not hidden
                    st["failures"].append({"cell": c["label"], "error": f"report: {type(ex).__name__}: {ex}"[:300]})
                    st["failed"] += 1
            elif os.path.exists(os.path.join(d, "FAILED.json")):
                ap = os.path.join(d, "ATTEMPTS.json")
                att = json.load(open(ap)).get("attempts", 0) if os.path.exists(ap) else 0
                if att >= 2:
                    st["failed"] += 1
                    st["failures"].append({"cell": c["label"],
                                           "error": json.load(open(os.path.join(d, "FAILED.json")))["error"][:300]})
                else:
                    st["pending"] += 1
            else:
                st["pending"] += 1
        status[exp] = st
    return A, status


def agg(e: dict, path: str) -> tuple:
    return PR.mci([PR.get(m, path) for m in e["seeds"].values()])


def selections() -> dict:
    out = {}
    for p in glob.glob(os.path.join(ROOT, "results", "R5", "tuning", "*", "SELECTION.json")):
        s = json.load(open(p))
        out[s["family"]] = s
    return out


# ------------------------------------------------------------------------------------------------------------------
def figures(A: dict) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIG, exist_ok=True)
    made = {}
    for fam in ORDER:
        cfgs = A.get(fam, {})
        if not any(e["seeds"] for e in cfgs.values()):
            continue
        variants = []
        for e in cfgs.values():
            if e["variant"] not in variants:
                variants.append(e["variant"])
        var = variants[0] if fam != "EB12" else None
        sel = [(c, e) for c, e in cfgs.items() if e["seeds"] and (var is None or e["variant"] == var)]
        prim = "family.current_regime_final" if fam == "EB6" else "final_mean"
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
        pts = []
        for c, e in sel:
            g = GROUP.get(e["arm"], "other")
            col = COLORS.get(g, COLORS["other"])
            b = agg(e, "bytes_max")[0]
            y = agg(e, prim)[0]
            fm = agg(e, "forgetting_mean")[0]
            acq = agg(e, "diag_mean")[0]
            lab = c if fam == "EB12" else e["arm"]
            if b is not None and y is not None:
                ax[0].scatter(b, y, color=col, s=40, zorder=3)
                ax[0].annotate(lab, (b, y), fontsize=6, xytext=(3, 2), textcoords="offset points")
                pts.append((b, y, lab))
            if acq is not None and fm is not None:
                ax[1].scatter(acq, 1.0 - fm, color=col, s=12 + 40 * (np.log10(max(b or 1, 1)) - 3), zorder=3)
                ax[1].annotate(lab, (acq, 1.0 - fm), fontsize=6, xytext=(3, 2), textcoords="offset points")
        if pts:                                       # Pareto set: fewer bytes and higher score
            pts.sort(key=lambda p: (p[0], -p[1]))
            best, front = -np.inf, []
            for b, y, lab in pts:
                if y > best:
                    front.append((b, y))
                    best = y
            ax[0].plot([p[0] for p in front], [p[1] for p in front], "k--", lw=0.8, zorder=2)
        ax[0].set_xscale("log")
        ax[0].set_xlabel("evaluator-measured persistent bytes (max over rows, log)")
        ax[0].set_ylabel(prim + " (sealed, mean over seeds)")
        ax[0].set_title(f"{fam}{'/' + var if var else ''}: score vs bytes (dashed: Pareto set)", fontsize=9)
        ax[1].set_xlabel("acquisition (just-learned score, mean)")
        ax[1].set_ylabel("retention = 1 - mean forgetting")
        ax[1].set_title("retention vs acquisition (marker size ~ log bytes)", fontsize=9)
        labels = [c for c, _ in sel]
        for k, (c, e) in enumerate(sel):
            vals = [PR.get(m, prim) for m in e["seeds"].values()]
            vals = [v for v in vals if v is not None]
            col = COLORS.get(GROUP.get(e["arm"], "other"), COLORS["other"])
            ax[2].scatter([k] * len(vals), vals, color=col, s=10, alpha=0.8)
            m, lo, hi, n = PR.mci(vals)
            if m is not None:
                ax[2].errorbar([k], [m], yerr=None if lo is None else [[m - lo], [hi - m]], fmt="_", color="k",
                               capsize=3)
        ax[2].set_xticks(range(len(labels)))
        ax[2].set_xticklabels([c if fam == "EB12" else cfgs[c]["arm"] for c in labels], rotation=75, fontsize=6)
        ax[2].set_ylabel(prim)
        ax[2].set_title("seed-level points, mean and 95% t-interval", fontsize=9)
        fig.tight_layout()
        p = os.path.join(FIG, f"{fam}.png")
        fig.savefig(p, dpi=110)
        plt.close(fig)
        made[fam] = os.path.relpath(p, HERE)
    return made


TREND_TOL = 0.005   # R5-DEC-8 (coordinator, POST HOC): float-noise tolerance for the trend check, = the mean-F tolerance


def l3_label(l3: dict) -> str:
    """PASS iff every check passes; else the FAILed checks, then the inconclusive ('?' / mean-only) ones."""
    if all(v == "pass" for v in l3.values()):
        return "PASS"
    nm = lambda k: k.split("<")[0].split(">")[0]
    bad = [nm(k) for k, v in l3.items() if v == "FAIL"]
    unk = [nm(k) for k, v in l3.items() if v not in ("pass", "FAIL")]
    return ("fail: " + ",".join(bad) if bad else "not established") + (f" (inconclusive: {','.join(unk)})" if unk else "")


def level3(e: dict, trend_tol: float = 0.0) -> dict:
    """Registered Level-3 checks (trend_tol = 0). trend_tol > 0 gives the POST HOC variant of R5-DEC-8: exact learners
    have late-minus-early acquisition of about -3e-8 (float rounding), which the zero-margin CI rule reads as decline."""
    a = PR.decide([PR.get(m, "forgetting_mean") for m in e["seeds"].values()], "<=", 0.005)
    b = PR.decide([PR.get(m, "forgetting_worst") for m in e["seeds"].values()], "<=", 0.02)
    c = PR.decide([PR.get(m, "acquired_frac") for m in e["seeds"].values()], ">=", 0.5)
    lr = [PR.get(m, "late_diag_ratio_to_fresh") for m in e["seeds"].values()]
    d = PR.decide(lr, ">=", 0.95)
    s = PR.decide([PR.get(m, "diag_late_minus_early") for m in e["seeds"].values()], ">=", -trend_tol)
    sym = {"held": "pass", "held (mean only)": "pass(mean)", "refuted": "FAIL", "inconclusive": "?",
           "no data": "–"}

    def t(x):
        return sym.get(x["verdict"].replace(" (n<2)", ""), x["verdict"])
    return {"mean_F<=0.005": t(a), "worst_F<=0.02": t(b), "acquired_frac>=0.5": t(c), "late_vs_fresh>=0.95": t(d),
            "no_late_decline": t(s)}


def main() -> None:
    A, status = collect()
    sels = selections()
    figs = figures(A)
    P = json.load(open(os.path.join(HERE, "predictions", "PREDICTIONS_INDEX.json")))
    os.makedirs(DATA, exist_ok=True)
    L = []
    w = L.append
    now = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    n_done = sum(s["done"] for s in status.values())
    n_all = sum(s["done"] + s["failed"] + s["pending"] for s in status.values())
    w("# Round 5 screening report (EVAL-P5) — generated from raw files")
    w("")
    w(f"Generated {now} by `PYTHONPATH=src python reviews/R5/make_report.py` from `results/R5-SCREEN-*/` "
      f"(**{n_done} / {n_all} screening cells done**; cells without DONE.json are never used). All numbers are "
      "[EMP-ours] on SEALED seeds (paired across arms within a family; seeds appear only as commitments), produced by "
      "the process-separated evaluator `clr.evalx` v1.4; mean [95% t-interval] over seeds, n = seeds available. "
      "Scores: R² clipped at -1 on the sealed split of each capability (higher is better). Bytes = evaluator-measured "
      "serialised state, max over evaluation rows and restart points (CHANGELOG v1.4). Hyper-parameters: 8 "
      "configurations per arm on dev seed 1000 (R5-DEC-1/2), selection per family below. Byte budget 1 MiB for every "
      "sized arm (E-B12: 64 KiB / 256 KiB / 1 MiB); unsized arms (joint, RES-E mech, VCEN) are measured and flagged.")
    w("")
    w("Arms: baselines `replay` (MLP+reservoir replay), `derpp` (DER++), `ridge` (exact RF ridge, no protection), "
      "`ridge_disc` (discounted RF ridge), `knn` (reservoir kNN, retrieval); references `fresh` (MLP re-initialised at "
      "each hidden boundary: plasticity reference) and `joint` (retraining on all data, unbounded memory) — both use "
      "hidden boundaries; candidates `rex0`, `rexc` (REX-0 / REX-C, IMPL-A), `v0p`, `v1` (VCEN V0+ / V1 schema-free, "
      "IMPL-A), `v0p_schema`, `v1_schema` (**schema-conditional**: given the generator's declared x_layout), ablations "
      "`v1-routoff`, `rex0-gateoff`, `rexc-design`; RES-E's label-free mechanism learner `mech-layout` (public typed "
      "layout) / `mech-nolayout` (stand-in for VMWM's change core, R5-DEC-4); IMPL-B's `certgate` (RES-G certified "
      "gated features), `crisp-design` and `crisp-posthoc100` (CRISP-lite; the 100-nat rule is POST HOC) and their "
      "schema-conditional E-B3 arms, registered after the baselines in R5-SCREEN-EB{3,7}-IMPLB on the same paired "
      "sealed episodes.")
    w("")
    # ---------------------------------------------------------------- key paired comparisons
    w("## 0. Key paired comparisons (main variant of each family; generated)")
    w("")
    w("Primary score: final mean over learned capabilities (E-B6: current-regime final; E-B12: per budget). "
      "'best baseline' = the byte-matched baseline arm (replay, derpp, ridge, ridge_disc, knn; within its byte "
      "budget in every seed) with the highest mean primary score; differences are PAIRED per sealed seed (same "
      "episode), mean [95% t-interval]. Level-3 = all five checks of section 2 pass (as registered). 'Level-3 post hoc' = "
      "the same checks with the trend check read as late-minus-early >= -0.005 instead of >= 0 (R5-DEC-8, coordinator, "
      "decided AFTER seeing sealed results: exact learners' trend is about -3e-8 of float rounding). Bytes: 'matched' = within the "
      "1 MiB budget in every seed, else the measured mean is shown (Pareto point, not byte-matched).")
    w("")
    w("| family / variant | arm | n | primary | vs best baseline (which) | mean F | vs best baseline F | "
      "bytes | Level-3 | Level-3 post hoc |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    BASES = ("replay", "derpp", "ridge", "ridge_disc", "knn")
    for fam in ORDER:
        cfgs = A.get(fam) or {}
        if not cfgs:
            continue
        prim = "family.current_regime_final" if fam == "EB6" else "final_mean"
        groups: dict = {}
        for c, e in cfgs.items():
            groups.setdefault(e["variant"], []).append((c, e))
        vlist = list(groups) if fam == "EB12" else list(groups)[:1]
        for var in vlist:
            rows = [(c, e) for c, e in groups[var] if e["seeds"]]
            if fam == "EB12" and var == "unsized":
                rows += [(c, e) for c, e in groups.get("1M", []) if e["seeds"] and e["arm"] in BASES]
            base = [(c, e) for c, e in rows if e["arm"] in BASES and
                    all(m.get("within_budget") is not False for m in e["seeds"].values())]
            if not base:
                continue
            bc, be = max(base, key=lambda ce: agg(ce[1], prim)[0] if agg(ce[1], prim)[0] is not None else -9)
            for c, e in rows:
                if e["arm"] in BASES and c != bc:
                    continue
                ks = sorted(set(e["seeds"]) & set(be["seeds"]))
                d = [PR.get(e["seeds"][k], prim) - PR.get(be["seeds"][k], prim) for k in ks
                     if PR.get(e["seeds"][k], prim) is not None and PR.get(be["seeds"][k], prim) is not None]
                dF = [PR.get(e["seeds"][k], "forgetting_mean") - PR.get(be["seeds"][k], "forgetting_mean")
                      for k in ks if PR.get(e["seeds"][k], "forgetting_mean") is not None
                      and PR.get(be["seeds"][k], "forgetting_mean") is not None]
                m, lo, hi, n = agg(e, prim)
                md, lod, hid, _ = PR.mci(d)
                mf = agg(e, "forgetting_mean")[0]
                mdf, lof, hif, _ = PR.mci(dF)
                wb = [mm.get("within_budget") for mm in e["seeds"].values()]
                b = agg(e, "bytes_max")[0]
                bt = "matched" if wb and all(v is True for v in wb) else ("–" if b is None else f"{b / 1024:.0f} KiB")
                l3 = level3(e)
                l3s = l3_label(l3)
                l3p = level3(e, TREND_TOL)
                l3ps = l3_label(l3p)
                who = "(best baseline)" if c == bc else f"({be['arm']})"
                w(f"| {fam} / {var} | {e['arm']} | {n} | {fmt(m, lo, hi)} | "
                  f"{'–' if c == bc else fmt(md, lod, hid)} {who} | {fmt(mf)} | "
                  f"{'–' if c == bc else fmt(mdf, lof, hif)} | {bt} | {l3s} | {l3ps} |")
    w("")
    # ---------------------------------------------------------------- status
    w("## 1. Run status")
    w("")
    w("| manifest | done | finally failed | pending / blocked |")
    w("|---|---|---|---|")
    for exp, s in status.items():
        w(f"| {exp} | {s['done']} | {s['failed']} | {s['pending']} |")
    fails = [(exp, f) for exp, s in status.items() for f in s["failures"]]
    if fails:
        w("")
        w("Failures (FAILED.json after the runner's retry; never substituted):")
        for exp, f in fails[:60]:
            w(f"- {exp}/{f['cell']}: `{f['error'][:220]}`")
    w("")
    # ---------------------------------------------------------------- per family
    w("## 2. Per family: seed-level results")
    w("")
    w("Columns: n seeds; final = §11 C final mean over learned capabilities; F = mean forgetting (F_i = max(0, best "
      "earlier row - final), rows only); Fw = worst forgetting; acq = just-learned score (end of the teaching "
      "segment); acq-fresh = paired vs the evaluator's fresh learner of the same arm; late-early = acquisition trend "
      "over the horizon; family metrics (definitions: experiments/R5-PLAN/famx.py); KiB = measured bytes; ok = "
      "within the byte budget in every seed; CPU = learner-process training CPU s; bit = kill-and-restart outputs "
      "bitwise in every check (E-B11); L3 = Level-3 checks (mean F <= 0.005 and worst F <= 0.02 on the 95% upper "
      "bound, acquired_frac >= 0.5, late acquisition >= 95% of fresh, no late decline). Per-seed values: "
      "reviews/R5/report_data/<FAM>.json.")
    w("")
    data_out = {}
    for fam in ORDER:
        cfgs = A.get(fam)
        if not cfgs:
            continue
        w(f"### {FAMNAME.get(fam, fam)}")
        w("")
        if fam in figs:
            w(f"![{fam}]({figs[fam]})")
            w("")
        variants = []
        for e in cfgs.values():
            if e["variant"] not in variants:
                variants.append(e["variant"])
        keys = KEYS.get(fam, [])
        fam_data = {}
        for var in variants:
            rows = [(c, e) for c, e in cfgs.items() if e["variant"] == var]
            w(f"**{fam} / {var}**")
            w("")
            hdr = ["arm", "n", "final", "F", "Fw", "acq", "acq-fresh", "late-early"] + \
                [k.split(".")[-1] for k in keys] + ["KiB", "ok", "CPU", "bit", "L3 (mean/worst/acq/plast/trend)"]
            w("| " + " | ".join(hdr) + " |")
            w("|" + "---|" * len(hdr))
            for c, e in rows:
                n = len(e["seeds"])
                if n == 0:
                    w(f"| {e['arm']} | 0 | " + " | ".join(["–"] * (len(hdr) - 2)) + " |")
                    continue
                cells = [e["arm"], str(n)]
                for k in COMMON + keys:
                    m, lo, hi, _ = agg(e, k)
                    with_ci = k in ("final_mean", "forgetting_mean", "diag_mean") or k in keys[:2]
                    cells.append(fmt(m, lo, hi) if with_ci else fmt(m))
                b = agg(e, "bytes_max")[0]
                cells.append("–" if b is None else f"{b / 1024:.0f}")
                wb = [m.get("within_budget") for m in e["seeds"].values()]
                cells.append("–" if all(v is None for v in wb) else ("yes" if all(v for v in wb) else "NO"))
                cells.append(fmt(agg(e, "cpu_train_s")[0], d=1))
                pb = [m.get("persist_bitwise") for m in e["seeds"].values()]
                cells.append("–" if all(v is None for v in pb) else ("yes" if all(pb) else "NO"))
                l3 = level3(e)
                cells.append("/".join(l3.values()))
                w("| " + " | ".join(cells) + " |")
                fam_data[c] = {"variant": var, "arm": e["arm"], "role": e.get("role"),
                               "per_seed": {str(k): {kk: (PR.get(m, kk)) for kk in COMMON + keys +
                                                     ["bytes_max", "cpu_train_s", "cpu_total_s"]}
                                            for k, m in sorted(e["seeds"].items())},
                               "flags": {str(k): m.get("flags") for k, m in sorted(e["seeds"].items())},
                               "level3": level3(e), "level3_posthoc_R5_DEC_8": level3(e, TREND_TOL)}
            w("")
        data_out[fam] = fam_data
        with open(os.path.join(DATA, f"{fam}.json"), "w") as f:
            json.dump(fam_data, f, indent=1, sort_keys=True, default=str)
    # ---------------------------------------------------------------- selections
    w("## 3. Selected hyper-parameters (dev seed 1000; 8 configurations per arm; R5-DEC-1/2)")
    w("")
    for fam in ORDER:
        s = sels.get(fam)
        if not s:
            continue
        w(f"- **{fam}** (`{s['metric']}`): " + "; ".join(
            f"{arm} = {json.dumps(v['kwargs'], sort_keys=True)} ({v['score']:.3f})" for arm, v in
            sorted(s["selected"].items())) + (f"; excluded (all 8 failed): {s['excluded_arms']}"
                                              if s.get("excluded_arms") else ""))
    w("")
    # ---------------------------------------------------------------- predictions
    w("## 4. Frozen Round-3 predictions: held / refuted / not testable")
    w("")
    w("Every entry of `reviews/R5/predictions/PREDICTIONS_INDEX.json` (273, verbatim, by id). Readings and decision "
      "rules: `reviews/R5/prediction_rules.py` (written before any sealed result). Own-failure predictions, controls "
      "and bounds are marked by kind and are NOT successes of the design (ADV-FAIR). 'held (mean only)' = the mean "
      "satisfies the prediction but the 95% interval does not exclude the threshold.")
    w("")
    counts: dict = {}
    w("| design | id | kind | verdict | evidence (mean [95% CI], n) | note |")
    w("|---|---|---|---|---|---|")
    for p in P:
        key = (p["design"], p["id"])
        ev = PR.evaluate(A, key)
        if ev is None:
            st = p.get("screening_testable")
            reason = {"proxy-only": "design not built in R5 (proxy only)",
                      "no": "outside the screening set or needs an unbuilt arm"}.get(st, "clause not measured")
            v, evid, note = "not testable", "", f"{reason}; {str(p.get('notes') or '')[:140]}"
        else:
            v = ev["verdict"]
            parts = []
            for c in ev["clauses"]:
                if "mean" in c and c.get("mean") is not None:
                    parts.append(f"{c['what']}: {fmt(c['mean'], c.get('lo'), c.get('hi'))} n={c.get('n')} → "
                                 f"{c['verdict']}")
                else:
                    parts.append(f"{c['what']} → {c['verdict']}")
            evid, note = "<br>".join(parts), ev["note"]
        counts.setdefault(p["design"], {}).setdefault(v.split(":")[0].split(" (")[0], 0)
        counts[p["design"]][v.split(":")[0].split(" (")[0]] += 1
        w(f"| {p['design']} | {p['id']} | {p['kind']} | **{v}** | {evid.replace('|', '/')} | "
          f"{note.replace('|', '/')} |")
    w("")
    w("Verdict counts per design: " + "; ".join(f"{d}: " + ", ".join(f"{k} {n}" for k, n in sorted(c.items()))
                                               for d, c in counts.items()))
    w("")
    # ---------------------------------------------------------------- accounting
    w("## 5. Accounting checks (evaluator-measured bytes vs self-report; CPU)")
    w("")
    w("| family | arm config | max KiB (mean) | self-report under-reported (cells) | CPU train s | CPU total s |")
    w("|---|---|---|---|---|---|")
    for fam in ORDER:
        for c, e in (A.get(fam) or {}).items():
            if not e["seeds"]:
                continue
            ur = sum(1 for m in e["seeds"].values() if (m.get("flags") or {}).get("bytes_underreported"))
            b = agg(e, "bytes_max")[0]
            w(f"| {fam} | {c} | {'–' if b is None else f'{b / 1024:.0f}'} | {ur}/{len(e['seeds'])} | "
              f"{fmt(agg(e, 'cpu_train_s')[0], d=1)} | {fmt(agg(e, 'cpu_total_s')[0], d=1)} |")
    w("")
    w("## 6. E-B11 persistence, every arm (save -> SIGKILL -> fresh process -> load -> identical queries)")
    w("")
    w("Every screening cell restarts its learner at the middle and final evaluation rows and continues training in "
      "the restarted process (E-B11 protocol steps 2-6; E-B11's default base E-B4 calib = R5-SCREEN-EB4). "
      "Persistent improvement = final sealed score after the restarts minus the score of the original (untrained) "
      "checkpoint, E-B4 calib. Retrieval learners (`knn`, `hashmap`) answer from stored raw samples and do not count "
      "as persistent-parametric learning (E-B11 step 4).")
    w("")
    w("| arm | cells | restart checks bitwise | within tolerance | E-B4 persistent improvement |")
    w("|---|---|---|---|---|")
    arms_all = sorted({e["arm"] for cfgs in A.values() for e in cfgs.values()})
    for arm in arms_all:
        n = nb = nt = 0
        for cfgs in A.values():
            for e in cfgs.values():
                if e["arm"] != arm:
                    continue
                for m in e["seeds"].values():
                    if m.get("persist_bitwise") is None:
                        continue
                    n += 1
                    nb += bool(m["persist_bitwise"])
                    nt += bool(m["persist_within_tol"])
        e4 = (A.get("EB4") or {}).get(f"calib-{arm}")
        pi = agg(e4, "persistent_improvement_mean") if e4 and e4["seeds"] else (None, None, None, 0)
        if n:
            w(f"| {arm}{' (retrieval)' if arm in ('knn', 'hashmap') else ''} | {n} | {nb}/{n} | {nt}/{n} | "
              f"{fmt(pi[0], pi[1], pi[2])} |")
    w("")
    w("## 7. Provenance")
    w("")
    w("- Manifests (registered before running, hash-chained in experiments/REGISTRY.jsonl): "
      + ", ".join(sorted(status)) + "; tuning: R5-TUNE-EB{1,3,4,5,6,7,8,9}.")
    w("- Generator: reviews/R5/make_report.py; metrics: experiments/R5-PLAN/famx.py; prediction readings: "
      "reviews/R5/prediction_rules.py; per-seed data: reviews/R5/report_data/; figures: reviews/R5/figures/.")
    with open(os.path.join(HERE, "REPORT.md.tmp"), "w") as f:
        f.write("\n".join(L) + "\n")
    os.replace(os.path.join(HERE, "REPORT.md.tmp"), os.path.join(HERE, "REPORT.md"))
    print(f"REPORT.md written: {n_done}/{n_all} cells")


if __name__ == "__main__":
    main()
