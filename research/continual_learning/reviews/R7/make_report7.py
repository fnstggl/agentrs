"""Generate reviews/R7/REPORT.md (+ figures/, report_data/) from the RAW result files of the registered R7-EB4
manifests. Nothing is typed in by hand: every number comes from results/R7-CONF-*/<cell>/ (through the R5 metric
extractor experiments/R5-PLAN/famx.py, unchanged), the tuning selection results/R7-EB4/tuning/EB4X/SELECTION.json,
the frozen predictions reviews/R7/PREDICTIONS.json and, for the pooled R6 + R7 row only, results/R6-CONF-EB4/. The
Level-3 checks (registered and R5-DEC-8 post hoc) are the R5 generator's own functions (imported read-only).

    PYTHONPATH=src python reviews/R7/make_report7.py          # rerun at any time; partial results are labelled
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.append(os.path.join(ROOT, "experiments", "R5-PLAN"))
sys.path.append(os.path.join(ROOT, "reviews", "R5"))

from clr.evalx import registry as reg  # noqa: E402
from clr.evalx.runner import MAX_ATTEMPTS, cells_of  # noqa: E402
import famx  # noqa: E402
import prediction_rules as PR  # noqa: E402

_spec = importlib.util.spec_from_file_location("r5_make_report", os.path.join(ROOT, "reviews", "R5", "make_report.py"))
R5 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R5)                  # read-only: level3(), l3_label(), TREND_TOL (R5-DEC-8)

KIB, MIB = 1 << 10, 1 << 20
EQ = 0.02
FIG = os.path.join(HERE, "figures")
DATA = os.path.join(HERE, "report_data")
PRED = os.path.join(HERE, "PREDICTIONS.json")
PREDPH = os.path.join(HERE, "PREDICTIONS_PH.json")
PREDPH2 = os.path.join(HERE, "PREDICTIONS_PH2.json")
MERGE = {"EB4H": "R7-CONF-EB4HPH", "EB4LONG": "R7-CONF-EB4LONGPH"}   # R7-DEC-2: same sealed namespaces, paired
DIAG = os.path.join(ROOT, "experiments", "R7-PLAN", "logs", "diag_routes_dev.txt")
SELPH = os.path.join(ROOT, "results", "R7-EB4", "tuning", "EB4PH", "SELECTION.json")
SEL = os.path.join(ROOT, "results", "R7-EB4", "tuning", "EB4X", "SELECTION.json")
EXPS = {"EB4": "R7-CONF-EB4", "EB4H": "R7-CONF-EB4H", "EB4LONG": "R7-CONF-EB4LONG", "EB4PH": "R7-CONF-EB4PH"}
NAME = {"EB4": "E-B4 calib (2,560 rows; 20 sealed seeds)", "EB4H": "E-B4 hard_cue (cue_noise 0.35; 10 sealed seeds)",
        "EB4LONG": "E-B4 long stream (n_tasks 480, 30,720 rows; 10 sealed seeds)",
        "EB4PH": "POST HOC R7-DEC-1: E-B4 calib, re-tuned routeL / longer-optimised replayL (20 new sealed seeds)"}
GROUP = {"cand-mech-layout": "candidate", "diag-mech-norefit": "diagnostic"}
ARM_ORDER = ["cand-mech-layout", "diag-mech-norefit", "replay", "replayL", "replayLx", "replayLx2-ph", "derppL", "knnL",
             "routeL", "routeL-ph", "pooledL"]
LAYOUT_ARMS = ("replayL", "knnL", "derppL", "routeL", "pooledL")


def fmt(m, lo=None, hi=None, d=3, sign=False):
    if m is None:
        return "–"
    f = (lambda v: f"{v:+.{d}f}") if sign else (lambda v: f"{v:.{d}f}")
    return f(m) if lo is None else f"{f(m)} [{f(lo)}, {f(hi)}]"


def sha_file(p: str) -> str:
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def collect(exp_id: str, fam_id: str = "E-B4") -> tuple[dict, dict, dict]:
    mp = os.path.join(ROOT, "experiments", exp_id, "manifest.json")
    m = reg.load_manifest(mp)
    root = os.path.join(ROOT, "results", exp_id)
    A: dict = {}
    st = {"done": 0, "failed": 0, "pending": 0, "failures": []}
    for c in cells_of(m):
        d = os.path.join(root, c["label"])
        cfg = c["config"]
        arm = cfg.split("-", 1)[1] if cfg[0].isdigit() else cfg
        e = A.setdefault(cfg, {"arm": arm, "group": GROUP.get(cfg, "layout-given" if arm.startswith(LAYOUT_ARMS)
                                                                     else "baseline"),
                               "budget": c["eval"].get("budget_bytes"), "seeds": {}, "role": c.get("role")})
        if os.path.exists(os.path.join(d, "DONE.json")):
            try:
                e["seeds"][int(c["seed"])] = famx.cell_metrics(d, fam_id)
                st["done"] += 1
            except Exception as ex:  # noqa: BLE001 - a broken artefact is reported, not hidden
                st["failures"].append({"cell": c["label"], "error": f"report: {type(ex).__name__}: {ex}"[:300]})
                st["failed"] += 1
        elif os.path.exists(os.path.join(d, "FAILED.json")):
            ap = os.path.join(d, "ATTEMPTS.json")
            att = json.load(open(ap)).get("attempts", 0) if os.path.exists(ap) else 0
            if att >= MAX_ATTEMPTS:
                st["failed"] += 1
                st["failures"].append({"cell": c["label"],
                                       "error": json.load(open(os.path.join(d, "FAILED.json")))["error"][:300]})
            else:
                st["pending"] += 1
        else:
            st["pending"] += 1
    return A, st, m


def agg(e: dict, path: str) -> tuple:
    return PR.mci([PR.get(m, path) for m in e["seeds"].values()])


def category(lo, hi, m) -> str:
    if m is None:
        return "no data"
    if lo is None:
        return "n<2"
    if lo > 0:
        return "advantage"
    if hi < 0:
        return "reversed"
    if lo >= -EQ and hi <= EQ:
        return "tie-equivalent"
    return "tie-inconclusive"


def diffs(ea: dict, eb: dict, path: str = "final_mean") -> list:
    ks = sorted(set(ea["seeds"]) & set(eb["seeds"]))
    out = []
    for k in ks:
        va, vb = PR.get(ea["seeds"][k], path), PR.get(eb["seeds"][k], path)
        if va is not None and vb is not None:
            out.append(va - vb)
    return out


def ttest(d: list) -> dict:
    m, lo, hi, n = PR.mci(d)
    p = None
    if n >= 2:
        from scipy import stats
        sd = float(np.std(d, ddof=1))
        p = 1.0 if sd == 0 and abs(m) == 0 else (0.0 if sd == 0 else float(stats.ttest_1samp(d, 0.0).pvalue))
    return {"mean": m, "lo": lo, "hi": hi, "n": n, "cat": category(lo, hi, m), "p": p, "d": d}


def paired(A: dict, a: str, b: str, path: str = "final_mean") -> dict:
    ea, eb = A.get(a), A.get(b)
    if not ea or not eb:
        return {"mean": None, "lo": None, "hi": None, "n": 0, "cat": "no data", "p": None, "a": a, "b": b}
    return {**ttest(diffs(ea, eb, path)), "a": a, "b": b}


def holm(ps: list) -> list:
    idx = [i for i, p in enumerate(ps) if p is not None]
    order = sorted(idx, key=lambda i: ps[i])
    out = [None] * len(ps)
    run = 0.0
    m = len(idx)
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        out[i] = run
    return out


def judge(DATA_: dict, pred_path: str = PRED) -> list:
    if not os.path.exists(pred_path):
        return []
    P = json.load(open(pred_path))["predictions"]
    rows = []
    for p in P:
        A = DATA_.get(p["family"], {}).get("A", {})
        if p["type"] == "paired_difference":
            r = paired(A, p["a"], p["b"])
            want = p["predicted_category"]
            held = None if r["cat"] in ("no data", "n<2") else (
                r["cat"].startswith("tie") if want == "tie" else r["cat"] == want)
            rows.append({**p, "observed": r["cat"], "res": r, "held": held})
        else:
            e = A.get(p["a"])
            if not e or not e["seeds"]:
                rows.append({**p, "observed": "no data", "held": None})
                continue
            v = [m.get("bytes_max") for m in e["seeds"].values()]
            B = p["budget_bytes"]
            ok = [b is not None and (b <= B if p["op"] == "<=" else b > B) for b in v]
            mx = max(b or 0 for b in v)
            mn = min(b or 0 for b in v)
            rows.append({**p, "observed": f"{sum(ok)}/{len(ok)} seeds {p['op']} {B // MIB} MiB "
                                          f"(min {mn / KIB:.0f}, max {mx / KIB:.0f} KiB)", "held": all(ok)})
    prim_idx = [i for i, r in enumerate(rows) if r.get("primary") and r.get("res")]
    adj = holm([rows[i]["res"].get("p") for i in prim_idx])
    for i, a in zip(prim_idx, adj):
        rows[i]["holm_p"] = a
    return rows


def level3_cols(e: dict) -> tuple[str, str]:
    try:
        return R5.l3_label(R5.level3(e)), R5.l3_label(R5.level3(e, trend_tol=R5.TREND_TOL))
    except Exception as ex:  # noqa: BLE001
        return f"n/a ({type(ex).__name__})", "n/a"


def sort_key(cfg: str) -> tuple:
    arm = cfg.split("-", 1)[1] if cfg[0].isdigit() else cfg
    b = int(cfg.split("M-")[0]) if cfg[0].isdigit() else 0
    return (ARM_ORDER.index(arm) if arm in ARM_ORDER else 99, b)


def figures(DATA_: dict) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIG, exist_ok=True)
    col = {"baseline": "#4C72B0", "layout-given": "#55A868", "candidate": "#C44E52", "diagnostic": "#DD8452",
           "layout-given (post hoc R7-DEC-2)": "#8172B3"}
    made = {}
    for fam, D in DATA_.items():
        A = D["A"]
        rows = []
        for cfg, e in A.items():
            if not e["seeds"]:
                continue
            b = agg(e, "bytes_max")[0]
            m, lo, hi, n = agg(e, "final_mean")
            if b is not None and m is not None:
                rows.append((cfg, e["group"], b, m, lo, hi))
        if not rows:
            continue
        fig, ax = plt.subplots(figsize=(8.5, 5.0))
        for cfg, g, b, m, lo, hi in rows:
            yerr = None if lo is None else [[m - lo], [hi - m]]
            ax.errorbar(b / KIB, max(m, -0.2), yerr=yerr if m > -0.2 else None, fmt="o", color=col[g], ms=6,
                        capsize=2)
            ax.annotate(cfg, (b / KIB, max(m, -0.2)), fontsize=6, xytext=(3, 2), textcoords="offset points")
        ax.set_xscale("log")
        ax.set_ylim(-0.25, 1.0)
        ax.set_xlabel("measured persistent state, KiB (mean over seeds of the max over rows)")
        ax.set_ylabel("final mean R² over learned capabilities (sealed), mean and 95% CI")
        ax.set_title(f"R7 {NAME[fam]} — red candidate, orange diagnostic, green layout-given, blue unstructured; "
                     "scores below -0.2 drawn at -0.2", fontsize=7)
        ax.grid(alpha=0.3)
        p = os.path.join(FIG, f"{fam}.png")
        fig.tight_layout()
        fig.savefig(p, dpi=110)
        plt.close(fig)
        made[fam] = os.path.relpath(p, HERE)
    return made


def dcell(r: dict) -> str:
    if not r or r.get("mean") is None:
        return "–"
    return f"{fmt(r['mean'], r['lo'], r['hi'], sign=True)} **{r['cat']}**"


def pooled_r6_r7(A7: dict, Aph: dict) -> list:
    """Secondary (not a prediction): mech-layout - replayL / knnL / replay over R6's 10 + R7's 20 (+ the post-hoc
    experiment's 20, where the arm exists) calib seeds (same arms, code, selections and budget; disjoint seed
    namespaces, so the paired differences are independent)."""
    try:
        A6, _, _ = collect("R6-CONF-EB4")
    except Exception:  # noqa: BLE001
        return []
    out = []
    none = {"seeds": {}}
    for b in ("2M-replayL", "2M-knnL", "2M-replay"):
        d6 = diffs(A6.get("cand-mech-layout", none), A6.get(b, none))
        d7 = diffs(A7.get("cand-mech-layout", none), A7.get(b, none))
        dph = diffs(Aph.get("cand-mech-layout", none), Aph.get(b, none))
        out.append({"b": b, "r6": ttest(d6), "r7": ttest(d7), "ph": ttest(dph), "pooled": ttest(d6 + d7 + dph)})
    return out


def diag_summary() -> list:
    """EXPLORATORY, POST HOC dev-seed diagnostic (experiments/R7-PLAN/diag_routes_dev.py); read from its log."""
    if not os.path.exists(DIAG):
        return []
    R = [json.loads(x) for x in open(DIAG) if x.startswith("{")]
    if not R:
        return []
    sel = np.array([r["sel"]["score"] for r in R])
    t8 = np.array([r["t0.8"]["score"] for r in R])
    me = np.array([r["mech"] for r in R])
    mixed = np.array([r["sel"]["mixed_routes"] > 0 for r in R])
    nr = np.array([r["sel"]["routes"] for r in R])
    dmin = np.array([r["cue_min_dist"] for r in R])
    d8 = PR.mci(list(t8 - me))
    ds = PR.mci(list(sel - me))
    L = [f"- dev seeds {R[0]['seed']}-{R[-1]['seed']} (n = {len(R)}), in process, dev split; routeL at the registered "
         f"selection (tau {json.load(open(SEL))['selected']['calib/routeL']['kwargs']['tau'] if os.path.exists(SEL) else '?'}) "
         f"ends with {nr.min()}-{nr.max()} routes (median {int(np.median(nr))}) for 6 mechanisms and has a route mixing two "
         f"mechanisms (> 20 % each) on {mixed.sum()} / {len(R)} episodes; mean score {sel.mean():.3f} (with a mixed route "
         f"{sel[mixed].mean() if mixed.any() else float('nan'):.3f}, without {sel[~mixed].mean() if (~mixed).any() else float('nan'):.3f}); "
         f"correlation of the score with the smallest distance between two mechanisms' cue means "
         f"{np.corrcoef(dmin, sel)[0, 1]:.2f}.",
         f"- routeL − mech-layout per dev seed: tau 1.1 {fmt(*ds[:3], sign=True)}; tau 0.8 {fmt(*d8[:3], sign=True)} "
         f"(routeL at tau 0.8 ahead on {(t8 > me).sum()} / {len(R)} seeds; mean scores tau 0.8 {t8.mean():.3f}, "
         f"mech-layout {me.mean():.3f})."]
    return L


def answers(PJ: list) -> list:
    by = {p["id"]: p for p in PJ}
    cat = lambda i: by[i]["observed"] if i in by else "no data"  # noqa: E731
    val = lambda i: by[i]["res"] if i in by and by[i].get("res") else None  # noqa: E731

    def show(i):
        r = val(i)
        return f"{by[i]['a']} − {by[i]['b']} {dcell(r)}" if r else f"{i}: no data"
    L = []
    c1 = [cat(i) for i in ("P-R7-C1", "P-R7-C2", "P-R7-C3", "P-R7-C4")]
    if "no data" in c1:
        L.append("- **Q1 replication:** not yet judgeable.")
    else:
        rep = c1[0] == "advantage"
        allb = all(c == "advantage" for c in c1)
        lost = [n for n, c in zip(("replayL", "knnL", "derppL", "replayLx"), c1) if c != "advantage"]
        L.append(f"- **Q1 replication:** {'replicated' if rep else 'NOT replicated'} against replayL "
                 f"({show('P-R7-C1')}); "
                 + ("an advantage over every layout-given baseline" if allb else
                    f"NOT an advantage over every layout-given baseline (no advantage over: {', '.join(lost)})")
                 + f". knnL: {show('P-R7-C2')}; derppL: {show('P-R7-C3')}; replayLx (more optimisation): "
                   f"{show('P-R7-C4')}.")
    c5, c6 = cat("P-R7-C5"), cat("P-R7-C6")
    if "no data" in (c5, c6):
        L.append("- **Q2 source of the margin:** not yet judgeable.")
    else:
        if c5 == "advantage" and c6 in ("advantage", "tie-equivalent"):
            q2 = "explained by cue-routed per-route exact statistics (routeL reaches mech-layout)"
        elif c5 == "advantage" and c6 == "tie-inconclusive":
            r6_ = val("P-R7-C6")
            q2 = ("by the registered reading (C6 a tie) explained by cue-routed per-route exact statistics, but WEAKLY: "
                  f"C6 is tie-inconclusive, its interval [{r6_['lo']:+.3f}, {r6_['hi']:+.3f}] still admits routeL well "
                  "below mech-layout (routeL's registered selection is fragile: §4b and the post-hoc experiment)")
        elif c6 == "reversed":
            q2 = ("NOT explained by cue-routed per-route exact statistics alone: mech-layout beats routeL, so its own "
                  "machinery (outcome-based version discovery, merges, context model, refits) adds something")
        else:
            q2 = "not resolved (routing does not beat pooling)"
        L.append(f"- **Q2 source of the margin:** {q2}. routeL − pooledL {dcell(val('P-R7-C5'))}; "
                 f"{show('P-R7-C6')}; {show('P-R7-C7')}.")
    c8 = cat("P-R7-C8")
    if c8 != "no data":
        L.append(f"- **Q3 archive-backed refits:** {'needed' if c8 == 'reversed' else 'not needed on E-B4'} "
                 f"({show('P-R7-C8')}).")
    h2 = cat("P-R7-H2")
    if h2 != "no data":
        L.append(f"- **Q4 weak cue:** by the registered reading, outcome-discovered versions {'help' if h2 == 'reversed' else 'do not help detectably'}"
                 f" ({show('P-R7-H2')}; {show('P-R7-H1')}). Caveat: the registered routeL uses tau 1.1, which merges "
                 "mechanisms (§4b), so 'weak cue' and 'route merges' are confounded here; POST HOC R7-DEC-2 reruns routeL "
                 "with tau 0.8 on the same seeds (§2, R7PH2 rows).")
    if cat("P-R7-L3") != "no data":
        L.append(f"- **Q5 long stream:** {show('P-R7-L3')}; {show('P-R7-L4')}; {show('P-R7-L5')}; bytes: "
                 f"{by['P-R7-L1']['observed']} (L1), {by['P-R7-L2']['observed']} (L2).")
    return L


def main() -> None:
    DATA_ = {}
    status = {}
    for fam, exp in EXPS.items():
        if not os.path.exists(os.path.join(ROOT, "experiments", exp, "manifest.json")):
            continue
        A, st, m = collect(exp)
        DATA_[fam] = {"A": A, "m": m}
        status[exp] = st
        if fam in MERGE and os.path.exists(os.path.join(ROOT, "experiments", MERGE[fam], "manifest.json")):
            A2, st2, _ = collect(MERGE[fam])
            for k, v in A2.items():
                v["group"] = "layout-given (post hoc R7-DEC-2)"
                A[k] = v
            status[MERGE[fam]] = st2
    figs = figures(DATA_)
    PJ = judge(DATA_)
    PH = judge(DATA_, PREDPH)
    PH2 = judge(DATA_, PREDPH2)
    os.makedirs(DATA, exist_ok=True)
    L: list = []
    w = L.append
    now = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    n_done = sum(s["done"] for s in status.values())
    n_all = sum(s["done"] + s["failed"] + s["pending"] for s in status.values())
    n_fail = sum(s["failed"] for s in status.values())
    sel = json.load(open(SEL)) if os.path.exists(SEL) else {"selected": {}}
    w("# Round 7 report (R7-EB4): the E-B4 follow-up — generated from raw files")
    w("")
    w(f"Generated {now} by `PYTHONPATH=src python reviews/R7/make_report7.py` from `results/R7-CONF-*/` "
      f"(**{n_done} / {n_all} sealed cells done, {n_fail} failed**; cells without DONE.json are never used). Design, "
      "verdict rule and deviations: `reviews/R7/PLAN.md`; frozen predictions `reviews/R7/PREDICTIONS.json` (sha256 "
      f"`{sha_file(PRED)}`). All numbers are [EMP-ours] on NEW sealed seeds (namespaces R7-EB4-CALIB / -HARDCUE / "
      "-LONG, paired across every arm of an experiment; seeds appear only as commitments), produced by the "
      "process-separated evaluator `clr.evalx` v1.4 driven by `experiments/R7-PLAN/drive7.py`; mean [95% "
      "t-interval] over seeds. Score: final mean R² (clipped at -1) over learned capabilities on the sealed split. "
      "Bytes = evaluator-measured serialised state, max over rows and restart points. Hyper-parameters: R5 / R6 "
      "selections; new arms tuned on dev seeds 1000 / 1001 (D-R7-DEV-1): " +
      "; ".join(f"{k.split('/')[1]} {v['kwargs']} (dev {v['score']:.3f})" for k, v in sorted(sel["selected"].items()))
      + ".")
    w("")
    w("## 1. Answers to the registered questions (PLAN.md §5 reading)")
    w("")
    L.extend(answers(PJ))
    if PH:
        byp = {p["id"]: p for p in PH}
        sh = lambda i: (f"{byp[i]['a']} − {byp[i]['b']} {dcell(byp[i]['res'])}" if byp.get(i, {}).get("res")  # noqa: E731
                        else f"{i}: no data")
        selph = json.load(open(SELPH))["selected"] if os.path.exists(SELPH) else {}
        w("- **POST HOC (R7-DEC-1; PLAN.md §8; selections " + "; ".join(
            f"{k.split('/')[1]} {v['kwargs']}" for k, v in sorted(selph.items())) + "):** "
          f"{sh('P-R7PH-1')}; {sh('P-R7PH-2')}; {sh('P-R7PH-3')}; {sh('P-R7PH-4')}; {sh('P-R7PH-5')}; "
          f"{sh('P-R7PH-6')}.")
    w("")
    w("## 2. Frozen predictions: held / refuted")
    w("")
    w("Held iff the observed category equals the predicted one ('tie' matches either tie subtype). Holm = "
      "Holm-Bonferroni adjusted two-sided paired-t p over the 11 primary predictions (multiplicity column only).")
    w("")
    w("| id | prediction | observed | n | held | Holm p |")
    w("|---|---|---|---|---|---|")
    for r in PJ:
        obs = (f"{dcell(r['res'])}" if r.get("res") else r["observed"])
        hp = r.get("holm_p")
        w(f"| {r['id']}{' (primary)' if r.get('primary') else ''} | {r['statement']} | {obs} | "
          f"{r['res']['n'] if r.get('res') else '–'} | {'–' if r['held'] is None else ('held' if r['held'] else '**REFUTED**')} | "
          f"{'–' if hp is None else (f'{hp:.2g}')} |")
    nh = sum(1 for r in PJ if r["held"] is True)
    nr = sum(1 for r in PJ if r["held"] is False)
    w("")
    w(f"Tally: {nh} held, {nr} refuted, {sum(1 for r in PJ if r['held'] is None)} not yet judgeable.")
    w("")
    if PH:
        w("**POST HOC predictions** (`reviews/R7/PREDICTIONS_PH.json`, sha256 "
          f"`{sha_file(PREDPH)}`; frozen before any R7-*-PH cell ran; Holm over its 3 primary predictions):")
        w("")
        w("| id | prediction | observed | n | held | Holm p |")
        w("|---|---|---|---|---|---|")
        for r in PH:
            hp = r.get("holm_p")
            w(f"| {r['id']}{' (primary)' if r.get('primary') else ''} | {r['statement']} | "
              f"{dcell(r['res']) if r.get('res') else r['observed']} | {r['res']['n'] if r.get('res') else '–'} | "
              f"{'–' if r['held'] is None else ('held' if r['held'] else '**REFUTED**')} | "
              f"{'–' if hp is None else f'{hp:.2g}'} |")
        w("")
        if PH2:
            w("")
            w("**POST HOC R7-DEC-2 predictions** (`reviews/R7/PREDICTIONS_PH2.json`, sha256 "
              f"`{sha_file(PREDPH2)}`; frozen before any R7-CONF-EB4HPH / -EB4LONGPH cell ran; Holm over its 4 primary "
              "predictions):")
            w("")
            w("| id | prediction | observed | n | held | Holm p |")
            w("|---|---|---|---|---|---|")
            for r in PH2:
                hp = r.get("holm_p")
                w(f"| {r['id']}{' (primary)' if r.get('primary') else ''} | {r['statement']} | "
                  f"{dcell(r['res']) if r.get('res') else r['observed']} | {r['res']['n'] if r.get('res') else '–'} | "
                  f"{'–' if r['held'] is None else ('held' if r['held'] else '**REFUTED**')} | "
                  f"{'–' if hp is None else f'{hp:.2g}'} |")
            PH = PH + PH2
            w("")
        w(f"Post-hoc tally (R7-DEC-1 + R7-DEC-2): {sum(1 for r in PH if r['held'] is True)} held, "
          f"{sum(1 for r in PH if r['held'] is False)} refuted, {sum(1 for r in PH if r['held'] is None)} not yet judgeable.")
        w("")
    w("## 3. Per experiment: every arm")
    w("")
    w("Columns: n seeds; primary = final mean R² over learned capabilities (sealed); novel_comp / novelslot = zero-shot "
      "novel compositions / mechanisms in a new slot; bayes = the Bayes-optimal predictor's score on the same items "
      "(the ceiling given the cue noise); F / Fw = mean / worst forgetting; bytes KiB mean / max; ok = within the "
      "cell's budget flag in every seed; CPU = learner training CPU s (mean); bit = kill-and-restart outputs bitwise "
      "in every check (E-B11); Level-3 registered / R5-DEC-8 post hoc.")
    for fam, D in DATA_.items():
        A = D["A"]
        w("")
        w(f"### {NAME[fam]}")
        w("")
        if fam in figs:
            w(f"![{fam}]({figs[fam]})")
            w("")
        w("| config | group | n | primary | novel_comp | novelslot | bayes | F | Fw | bytes KiB (mean / max) | ok | CPU "
          "| bit | Level-3 | Level-3 post hoc |")
        w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for cfg in sorted(A, key=sort_key):
            e = A[cfg]
            if not e["seeds"]:
                w(f"| {cfg} | {e['group']} | 0 | – | – | – | – | – | – | – | – | – | – | – | – |")
                continue
            ms = list(e["seeds"].values())
            n = len(ms)
            bm = agg(e, "bytes_max")[0]
            bx = max(m.get("bytes_max") or 0 for m in ms)
            ok = all(m.get("within_budget") for m in ms)
            bit = all(m.get("persist_bitwise") for m in ms)
            l3, l3p = level3_cols(e)
            w(f"| {cfg} | {e['group']} | {n} | {fmt(*agg(e, 'final_mean')[:3])} | "
              f"{fmt(agg(e, 'family.novel_comp_mean')[0])} | {fmt(agg(e, 'family.novelslot_mean')[0])} | "
              f"{fmt(agg(e, 'bayes_trained_mean')[0])} | {fmt(agg(e, 'forgetting_mean')[0])} | "
              f"{fmt(agg(e, 'forgetting_worst')[0])} | {bm / KIB:.0f} / {bx / KIB:.0f} | {'yes' if ok else 'NO'} | "
              f"{fmt(agg(e, 'cpu_train_s')[0], d=1)} | {'yes' if bit else 'NO'} | {l3} | {l3p} |")
        cand = "cand-mech-layout"
        if cand in A:
            w("")
            w("Paired differences, mean [95% CI] and category (rows: a; columns: a − cand-mech-layout and a − routeL "
              "at the same budget):")
            w("")
            w("| a | − cand-mech-layout | − routeL (same budget) |")
            w("|---|---|---|")
            for cfg in sorted(A, key=sort_key):
                if cfg == cand:
                    continue
                bl = cfg.split("-")[0] if cfg[0].isdigit() else ("16M" if fam == "EB4LONG" else "2M")
                rt = f"{bl}-routeL" if f"{bl}-routeL" in A else f"{bl}-routeL-ph"
                w(f"| {cfg} | {dcell(paired(A, cfg, cand))} | "
                  f"{dcell(paired(A, cfg, rt)) if rt in A and rt != cfg else '–'} |")
        # per-seed table of the primary score (shows seed-level failure modes, e.g. route merges)
        w("")
        w("<details><summary>Per-seed primary scores</summary>")
        w("")
        ks = sorted({k for e in A.values() for k in e["seeds"]})
        w("| config | " + " | ".join(f"s{k}" for k in ks) + " |")
        w("|---|" + "---|" * len(ks))
        for cfg in sorted(A, key=sort_key):
            e = A[cfg]
            w(f"| {cfg} | " + " | ".join(fmt(e["seeds"][k]["final_mean"], d=3) if k in e["seeds"] else "–"
                                       for k in ks) + " |")
        w("")
        w("</details>")
    pool = pooled_r6_r7(DATA_.get("EB4", {}).get("A", {}), DATA_.get("EB4PH", {}).get("A", {}))
    if pool:
        w("")
        w("## 4. Secondary (not a prediction): calib seeds pooled across R6, R7 and the post-hoc experiment")
        w("")
        w("Same arms, code, hyper-parameters and budget (2 MiB) in R6-CONF-EB4 (10 seeds), R7-CONF-EB4 (20) and "
          "R7-CONF-EB4PH (20; replay not run there); disjoint seed namespaces, so the paired differences are independent.")
        w("")
        w("| cand-mech-layout − | R6 (n) | R7 (n) | R7 post hoc (n) | pooled (n) |")
        w("|---|---|---|---|---|")
        for r in pool:
            w(f"| {r['b']} | {dcell(r['r6'])} ({r['r6']['n']}) | {dcell(r['r7'])} ({r['r7']['n']}) | "
              f"{dcell(r['ph'])} ({r['ph']['n']}) | {dcell(r['pooled'])} ({r['pooled']['n']}) |")
    dg = diag_summary()
    if dg:
        w("")
        w("## 4b. EXPLORATORY, POST HOC: why routeL's registered selection fails on some episodes")
        w("")
        w("`experiments/R7-PLAN/diag_routes_dev.py` → `experiments/R7-PLAN/logs/diag_routes_dev.txt` (dev seeds only; "
          "the generator's private assignments and cue means are used for this analysis only, never by a learner):")
        w("")
        L.extend(dg)
    w("")
    w("## 5. Status and failures")
    w("")
    for exp, st in status.items():
        w(f"- {exp}: {st['done']} done, {st['failed']} failed, {st['pending']} pending")
        for f in st["failures"]:
            w(f"  - {f['cell']}: {f['error']}")
    open(os.path.join(HERE, "REPORT.md"), "w").write("\n".join(L) + "\n")
    out = {"generated": now, "status": status,
           "predictions": [{k: v for k, v in r.items() if k != "res"} | ({"res": {k: v for k, v in r["res"].items()
                                                                                   if k != "d"}} if r.get("res") else {})
                           for r in PJ],
           "arms": {fam: {cfg: {"n": len(e["seeds"]), "final_mean": agg(e, "final_mean"),
                                "bytes_max_mean": agg(e, "bytes_max")[0]} for cfg, e in D["A"].items()}
                    for fam, D in DATA_.items()},
           "post_hoc_predictions": [{k: v for k, v in r.items() if k != "res"} | (
               {"res": {k: v for k, v in r["res"].items() if k != "d"}} if r.get("res") else {}) for r in PH],
           "pooled_r6_r7": [{"b": r["b"], **{k: {kk: vv for kk, vv in r[k].items() if kk != "d"}
                                              for k in ("r6", "r7", "ph", "pooled")}} for r in pool]}
    json.dump(out, open(os.path.join(DATA, "report7.json"), "w"), indent=1, default=str)
    print(f"REPORT.md written: {n_done}/{n_all} cells, {nh} held, {nr} refuted")


if __name__ == "__main__":
    main()
