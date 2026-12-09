"""Generate reviews/R6/REPORT.md (+ figures/, report_data/) from the RAW result files of the registered R6-CONFIRM
manifests. Nothing is typed in by hand: every number comes from results/R6-CONF-*/<cell>/ (through the R5 metric
extractor experiments/R5-PLAN/famx.py, unchanged), the tuning selections results/R6-CONFIRM/tuning/*/SELECTION.json,
the frozen predictions reviews/R6/PREDICTIONS.json and the registry experiments/REGISTRY.jsonl. The Level-3 checks
(registered and R5-DEC-8 post hoc) are the R5 generator's own functions (reviews/R5/make_report.py, imported read-only).

    PYTHONPATH=src python reviews/R6/make_report6.py          # rerun at any time; partial results are labelled
"""
from __future__ import annotations

import glob
import hashlib
import importlib.util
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
sys.path.append(os.path.join(ROOT, "reviews", "R5"))

from clr.evalx import registry as reg  # noqa: E402
from clr.evalx.runner import MAX_ATTEMPTS, cells_of  # noqa: E402
import famx  # noqa: E402
import prediction_rules as PR  # noqa: E402

_spec = importlib.util.spec_from_file_location("r5_make_report", os.path.join(ROOT, "reviews", "R5", "make_report.py"))
R5 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R5)                  # read-only: level3(), l3_label(), TREND_TOL (R5-DEC-8)

FIG = os.path.join(HERE, "figures")
DATA = os.path.join(HERE, "report_data")
ORDER = ["EB4", "EB3", "EB7", "EB6"]
FAMNAME = {"EB4": "E-B4 hidden recurring mechanisms (calib)", "EB3": "E-B3 generalisation under protected updates "
           "(calib)", "EB7": "E-B7 feature expansion (zero)", "EB6": "E-B6 mechanism revision and recurrence (calib)"}
SIZED = ("replay", "derpp", "ridge", "ridge_disc", "knn")
LAYOUT = ("ridgeL", "replayL", "knnL")
KIB, MIB = 1 << 10, 1 << 20
EQ = 0.02                                     # equivalence margin (PLAN.md §5)
PRED = os.path.join(HERE, "PREDICTIONS.json")
SCHEMA_COND = {"mech-layout", "crisp-design-schema", "crisp-posthoc100-schema", "v0p_schema"}   # given the x_layout


def fmt(m, lo=None, hi=None, d=3, sign=False):
    if m is None or (isinstance(m, float) and not math.isfinite(m)):
        return "–"
    f = f"{{:{'+' if sign else ''}.{d}f}}"
    s = f.format(m)
    if lo is not None and hi is not None:
        s += f" [{f.format(lo)}, {f.format(hi)}]"
    return s


def blabel(b: int) -> str:
    return f"{b // MIB}M" if b >= MIB else f"{b // KIB}K"


def bbytes(lbl: str) -> int:
    return int(lbl[:-1]) * (MIB if lbl.endswith("M") else KIB)


def sha_file(p: str) -> str:
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# ------------------------------------------------------------------------------------------------------------------
def collect() -> tuple[dict, dict, dict]:
    A: dict = {}
    status: dict = {}
    mans: dict = {}
    for fam in ORDER:
        mp = os.path.join(ROOT, "experiments", f"R6-CONF-{fam}", "manifest.json")
        if not os.path.exists(mp):
            continue
        m = reg.load_manifest(mp)
        mans[fam] = m
        root = os.path.join(ROOT, "results", m["exp_id"])
        st = {"done": 0, "failed": 0, "pending": 0, "failures": []}
        for c in cells_of(m):
            d = os.path.join(root, c["label"])
            cfg = c["config"]
            if cfg.startswith("cand-"):
                arm, bl, grp = cfg[5:], None, "candidate"
            else:
                bl, _, arm = cfg.partition("-")
                grp = "schema-matched" if arm in LAYOUT else "baseline"
            e = A.setdefault(fam, {}).setdefault(cfg, {"arm": arm, "budget": bl, "group": grp, "seeds": {},
                                                        "role": c.get("role")})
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
                if att >= MAX_ATTEMPTS:
                    st["failed"] += 1
                    st["failures"].append({"cell": c["label"],
                                           "error": json.load(open(os.path.join(d, "FAILED.json")))["error"][:300]})
                else:
                    st["pending"] += 1
            else:
                st["pending"] += 1
        status[m["exp_id"]] = st
    return A, status, mans


def prim(fam: str) -> str:
    return "family.current_regime_final" if fam == "EB6" else "final_mean"


def agg(e: dict, path: str) -> tuple:
    return PR.mci([PR.get(m, path) for m in e["seeds"].values()])


def within(e: dict, budget: int) -> tuple[int, int]:
    """(# seeds with measured max state bytes <= budget, # seeds)."""
    v = [m.get("bytes_max") for m in e["seeds"].values()]
    return sum(1 for b in v if b is not None and b <= budget), len(v)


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


def paired(fam: str, A: dict, a: str, b: str, path: str = None) -> dict:
    """Paired difference config a - config b over common sealed seeds."""
    path = path or prim(fam)
    ea, eb = A[fam].get(a), A[fam].get(b)
    if not ea or not eb:
        return {"mean": None, "lo": None, "hi": None, "n": 0, "cat": "no data", "p": None, "a": a, "b": b}
    ks = sorted(set(ea["seeds"]) & set(eb["seeds"]))
    d = [PR.get(ea["seeds"][k], path) - PR.get(eb["seeds"][k], path) for k in ks
         if PR.get(ea["seeds"][k], path) is not None and PR.get(eb["seeds"][k], path) is not None]
    m, lo, hi, n = PR.mci(d)
    p = None
    if n >= 2:
        from scipy import stats
        sd = float(np.std(d, ddof=1))
        p = 1.0 if sd == 0 and abs(m) == 0 else (0.0 if sd == 0 else float(stats.ttest_1samp(d, 0.0).pvalue))
    return {"mean": m, "lo": lo, "hi": hi, "n": n, "cat": category(lo, hi, m), "p": p, "a": a, "b": b, "d": d}


def best(fam: str, A: dict, bl: str, arms: tuple) -> str | None:
    """Max-mean arm among `arms` at budget label `bl`, within budget in every seed (chosen on the sealed results)."""
    B = bbytes(bl)
    cands = []
    for arm in arms:
        e = A[fam].get(f"{bl}-{arm}")
        if not e or not e["seeds"]:
            continue
        w, n = within(e, B)
        if w != n:
            continue
        m = agg(e, prim(fam))[0]
        if m is not None:
            cands.append((m, f"{bl}-{arm}"))
    return max(cands)[1] if cands else None


def resolve(fam: str, A: dict, tok: str, default_bl: str | None = None) -> str | None:
    """Prediction token -> config: 'replay@2M' -> '2M-replay'; 'best_sized@2M' / 'best_schema@2M'; candidate names
    -> 'cand-<name>' when such a cell exists, else '<default budget>-<name>'."""
    if "@" in tok:
        arm, bl = tok.split("@")
        if arm == "best_sized":
            return best(fam, A, bl, SIZED)
        if arm == "best_schema":
            return best(fam, A, bl, LAYOUT)
        return f"{bl}-{arm}"
    if f"cand-{tok}" in A[fam]:
        return f"cand-{tok}"
    return f"{default_bl}-{tok}" if default_bl else None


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


# ------------------------------------------------------------------------------------------------------------------
def matched_of(mans: dict, fam: str, name: str) -> int | None:
    a = mans[fam]["architecture"]["arms"].get(f"cand/{name}")
    return a.get("matched_budget_bytes") if a else None


def verdicts(A: dict, mans: dict) -> list:
    out = []
    for fam in ORDER:
        if fam not in A:
            continue
        arch = mans[fam]["architecture"]
        pc, pl = arch["primary_comparator"], arch["primary_schema_matched_comparator"]
        for cfg, e in A[fam].items():
            if e["group"] != "candidate":
                continue
            name = e["arm"]
            mb = matched_of(mans, fam, name)
            mbl = blabel(mb)
            w_m, n_m = within(e, mb)
            w_1, n_1 = within(e, MIB)
            r1 = paired(fam, A, cfg, f"1M-{pc}")
            rm = paired(fam, A, cfg, f"{mbl}-{pc}")
            bm = best(fam, A, mbl, SIZED)
            rb = paired(fam, A, cfg, bm) if bm else {"cat": "no data", "mean": None, "lo": None, "hi": None}
            if n_m == 0:
                v = "no data"
            elif w_m == n_m and rm["cat"] == "advantage" and rb["cat"] == "advantage":
                v = "advantage confirmed at matched bytes"
            elif rm["cat"] == "reversed":
                v = "reversed"
            elif r1["cat"] == "advantage" and (w_1 < n_1 or w_m < n_m):
                v = "advantage only at unmatched bytes"
            else:
                v = "tie" + (f" ({rm['cat']})" if rm["cat"].startswith("tie") else f" (vs best: {rb['cat']})")
            row = {"fam": fam, "cand": name, "cfg": cfg, "matched": mbl, "within_matched": f"{w_m}/{n_m}",
                   "within_1M": f"{w_1}/{n_1}", "vs_primary_1M": r1, "vs_primary_matched": rm, "best_matched": bm,
                   "vs_best_matched": rb, "verdict": v, "primary": pc, "n": len(e["seeds"])}
            if pl:
                rs = paired(fam, A, cfg, f"{mbl}-{pl}")
                bs = best(fam, A, mbl, LAYOUT)
                rbs = paired(fam, A, cfg, bs) if bs else {"cat": "no data", "mean": None, "lo": None, "hi": None}
                if name not in SCHEMA_COND:
                    sv = "not applicable (schema-free candidate; shown for information)"
                elif rs["n"] == 0:
                    sv = "no data"
                elif rs["cat"] == "advantage" and rbs["cat"] == "advantage":
                    sv = "advantage over schema-matched baselines"
                elif rs["cat"] == "reversed":
                    sv = "reversed by the schema-matched baseline"
                else:
                    sv = f"tie with the schema-matched baseline ({rs['cat']})"
                row.update({"vs_schema_matched": rs, "best_schema": bs, "vs_best_schema": rbs, "schema_verdict": sv,
                            "primary_schema": pl})
            out.append(row)
    return out


def judge_predictions(A: dict, mans: dict) -> list:
    P = json.load(open(PRED))["predictions"]
    rows = []
    for p in P:
        fam = p["family"]
        if fam not in A:
            rows.append({**p, "observed": "no data", "held": None})
            continue
        if p["type"] == "paired_difference":
            bl = p["comparator"].split("@")[1]
            a = resolve(fam, A, p["candidate"], bl)
            b = resolve(fam, A, p["comparator"])
            r = paired(fam, A, a, b) if a and b else {"cat": "no data", "n": 0, "mean": None, "lo": None,
                                                     "hi": None, "p": None}
            want = p["predicted_category"]
            held = None if r["cat"] in ("no data", "n<2") else (
                r["cat"].startswith("tie") if want == "tie" else r["cat"] == want)
            rows.append({**p, "a": a, "b": b, "observed": r["cat"], "res": r, "held": held})
        elif p["type"] == "within_budget":
            obs = []
            for name in p["candidate"].split(","):
                e = A[fam].get(f"cand-{name}")
                mb = matched_of(mans, fam, name)
                if not e or not e["seeds"]:
                    obs.append(f"{name}: no data")
                    continue
                w, n = within(e, mb)
                mx = max(m.get("bytes_max") or 0 for m in e["seeds"].values())
                obs.append(f"{name}: {w}/{n} seeds <= {blabel(mb)} (max {mx / KIB:.0f} KiB)")
            ok = all(" no data" not in o and o.split(": ")[1].split(" ")[0].split("/")[0] ==
                     o.split(": ")[1].split(" ")[0].split("/")[1] for o in obs)
            nodata = any("no data" in o for o in obs)
            rows.append({**p, "observed": "; ".join(obs), "held": None if nodata else (ok == (p["predicted_category"]
                                                                                         == "yes"))})
        elif p["type"] == "l3_meanF":
            e = A[fam].get(f"cand-{p['candidate']}")
            if not e or not e["seeds"]:
                rows.append({**p, "observed": "no data", "held": None})
                continue
            l3 = R5.level3(e)
            v = l3["mean_F<=0.005"]
            mF = agg(e, "forgetting_mean")
            obs = f"mean_F check: {v} (mean F {fmt(*mF[:3])})"
            held = (v == "pass") if p["predicted_category"] == "pass" else (v != "pass")
            rows.append({**p, "observed": obs, "held": held})
    prim_idx = [i for i, r in enumerate(rows) if r.get("primary") is True and r.get("res")]
    adj = holm([rows[i]["res"].get("p") for i in prim_idx])
    for i, a in zip(prim_idx, adj):
        rows[i]["holm_p"] = a
    return rows


# ------------------------------------------------------------------------------------------------------------------
def pareto(fam: str, A: dict) -> list:
    rows = []
    for cfg, e in A[fam].items():
        if not e["seeds"]:
            continue
        b = agg(e, "bytes_max")[0]
        m, lo, hi, n = agg(e, prim(fam))
        if b is None or m is None:
            continue
        rows.append({"cfg": cfg, "group": e["group"], "bytes": b, "m": m, "lo": lo, "hi": hi, "n": n})
    for r in rows:
        r["pareto"] = not any((o["bytes"] <= r["bytes"] and o["m"] >= r["m"]) and
                              (o["bytes"] < r["bytes"] or o["m"] > r["m"]) for o in rows if o is not r)
    return sorted(rows, key=lambda r: r["bytes"])


def figures(A: dict) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIG, exist_ok=True)
    col = {"baseline": "#4C72B0", "schema-matched": "#55A868", "candidate": "#C44E52"}
    made = {}
    for fam in ORDER:
        if fam not in A:
            continue
        rows = pareto(fam, A)
        if not rows:
            continue
        fig, ax = plt.subplots(figsize=(8.5, 5.2))
        for r in rows:
            yerr = None if r["lo"] is None else [[r["m"] - r["lo"]], [r["hi"] - r["m"]]]
            ax.errorbar(r["bytes"] / KIB, r["m"], yerr=yerr, fmt="o", color=col[r["group"]],
                        mfc=col[r["group"]] if r["pareto"] else "white", ms=6, capsize=2)
            ax.annotate(r["cfg"], (r["bytes"] / KIB, r["m"]), fontsize=6, xytext=(3, 2), textcoords="offset points")
        ax.set_xscale("log")
        ax.set_xlabel("measured persistent state, KiB (mean over seeds of the max over rows)")
        ax.set_ylabel("primary score (sealed), mean and 95% CI")
        ax.set_title(f"R6 {FAMNAME[fam]} — filled = Pareto-optimal; blue sized baseline, green schema-matched, "
                     "red candidate", fontsize=8)
        ax.grid(alpha=0.3)
        p = os.path.join(FIG, f"{fam}.png")
        fig.tight_layout()
        fig.savefig(p, dpi=110)
        plt.close(fig)
        made[fam] = os.path.relpath(p, HERE)
    return made


# ------------------------------------------------------------------------------------------------------------------
def dcell(r: dict) -> str:
    if not r or r.get("mean") is None:
        return "–"
    return f"{fmt(r['mean'], r['lo'], r['hi'], sign=True)} **{r['cat']}**"


def main() -> None:
    A, status, mans = collect()
    figs = figures(A)
    os.makedirs(DATA, exist_ok=True)
    V = verdicts(A, mans)
    PJ = judge_predictions(A, mans)
    L: list = []
    w = L.append
    now = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    n_done = sum(s["done"] for s in status.values())
    n_all = sum(s["done"] + s["failed"] + s["pending"] for s in status.values())
    w("# Round 6 confirmation report (R6-CONFIRM) — generated from raw files")
    w("")
    w(f"Generated {now} by `PYTHONPATH=src python reviews/R6/make_report6.py` from `results/R6-CONF-*/` "
      f"(**{n_done} / {n_all} sealed cells done**; cells without DONE.json are never used). Design, verdict rule and "
      "deviations: `reviews/R6/PLAN.md`; frozen predictions `reviews/R6/PREDICTIONS.json` (sha256 "
      f"`{sha_file(PRED)}`). All numbers are [EMP-ours] on 10 NEW sealed seeds per family (namespace "
      "`R6-CONFIRM-<FAM>`, paired across every arm and budget of the family; seeds appear only as commitments), "
      "produced by the process-separated evaluator `clr.evalx` v1.4 (uid isolation) driven by "
      "`experiments/R6-PLAN/drive6.py`; mean [95% t-interval] over seeds. Scores: R² clipped at -1 on the sealed split "
      "(E-B6: current-regime final). Bytes = evaluator-measured serialised state, max over rows and restart points. "
      "Hyper-parameters: R5 selections (dev seed 1000); the new schema-matched baselines: 8 configurations on dev seed "
      "1000 (D-R6-DEV-1). `<budget>-<arm>` = sized baseline at that budget; `cand-<name>` = candidate (R5 cell copied "
      "verbatim; unsized candidates run once).")
    w("")
    # ---------------------------------------------------------------- verdicts
    w("## 1. Verdicts (registered rule, PLAN.md §5)")
    w("")
    w("Paired difference candidate − comparator over the sealed seeds, mean [95% t-interval]; **advantage** lo > 0, "
      "**reversed** hi < 0, **tie-equivalent** inside ±0.02, else **tie-inconclusive**. Primary comparator = R5's best "
      "baseline at 1 MiB, sized at the stated budget; 'best sized' = max-mean sized baseline at the matched budget "
      "(chosen on these sealed results: conservative for the candidate). 'within' = seeds whose measured max bytes are "
      "≤ the budget.")
    w("")
    w("| family | candidate | n | matched budget | within matched / within 1 MiB | vs primary @1M | vs primary @matched "
      "| vs best sized @matched (which) | **verdict** |")
    w("|---|---|---|---|---|---|---|---|---|")
    for r in V:
        w(f"| {r['fam']} | {r['cand']} | {r['n']} | {r['matched']} | {r['within_matched']} / {r['within_1M']} | "
          f"{dcell(r['vs_primary_1M'])} ({r['primary']}) | {dcell(r['vs_primary_matched'])} | "
          f"{dcell(r['vs_best_matched'])} ({r['best_matched']}) | **{r['verdict']}** |")
    w("")
    w("**Schema-matched baselines** (given the same public `x_layout`; PLAN.md §2). E-B6 / E-B7: not applicable "
      "(no declared layout; their candidates are schema-free).")
    w("")
    w("| family | candidate | vs primary schema-matched @matched | vs best schema-matched @matched (which) | "
      "**schema-matched verdict** |")
    w("|---|---|---|---|---|")
    for r in V:
        if "schema_verdict" not in r:
            continue
        w(f"| {r['fam']} | {r['cand']} | {dcell(r['vs_schema_matched'])} ({r['matched']}-{r['primary_schema']}) | "
          f"{dcell(r['vs_best_schema'])} ({r['best_schema']}) | **{r['schema_verdict']}** |")
    w("")
    # ---------------------------------------------------------------- predictions
    w("## 2. Frozen predictions: held / refuted")
    w("")
    w("Judged by the registered reading (PREDICTIONS.json `judging`): held iff the observed category equals the "
      "predicted one ('tie' matches either tie subtype). Holm = Holm-Bonferroni adjusted two-sided paired-t p over the "
      "primary predictions (multiplicity column only; categories use the per-comparison intervals).")
    w("")
    w("| id | prediction | observed | n | held | Holm p |")
    w("|---|---|---|---|---|---|")
    tally = {True: 0, False: 0, None: 0}
    for r in PJ:
        tally[r["held"]] += 1
        obs = r["observed"]
        if r.get("res"):
            obs = f"{r['a']} − {r['b']}: {fmt(r['res']['mean'], r['res']['lo'], r['res']['hi'], sign=True)} " \
                  f"**{r['observed']}**"
        n = r["res"]["n"] if r.get("res") else "–"
        hp = r.get("holm_p")
        w(f"| {r['id']}{' (primary)' if r.get('primary') is True else ''} | {r['statement']} | {obs} | {n} | "
          f"{'–' if r['held'] is None else ('held' if r['held'] else 'REFUTED')} | "
          f"{'–' if hp is None else f'{hp:.2g}'} |")
    w("")
    w(f"Tally: {tally[True]} held, {tally[False]} refuted, {tally[None]} not yet judgeable.")
    w("")
    # ---------------------------------------------------------------- per family tables
    w("## 3. Per family: every arm and budget")
    w("")
    w("Columns: n seeds; primary score; F = mean forgetting, Fw = worst forgetting (§11 C); bytes = mean of the "
      "measured max state (KiB) and the max over seeds; ok = within the cell's budget in every seed (candidates: "
      "their matched budget); CPU = learner training CPU s (mean); bit = kill-and-restart outputs bitwise in every "
      "check (E-B11); Level-3 as registered (mean/worst F, acquired fraction, late acquisition vs fresh, no late "
      "decline) and the R5-DEC-8 post-hoc column (trend ≥ −0.005).")
    for fam in ORDER:
        if fam not in A:
            continue
        w("")
        w(f"### {FAMNAME[fam]}")
        if fam in figs:
            w("")
            w(f"![{fam}]({figs[fam]})")
        w("")
        w("| config | group | n | primary | F | Fw | bytes KiB (mean / max) | ok | CPU | bit | Level-3 | "
          "Level-3 post hoc |")
        w("|---|---|---|---|---|---|---|---|---|---|---|---|")
        dump = {}
        keyf = lambda kv: ({"candidate": 2, "schema-matched": 1, "baseline": 0}[kv[1]["group"]],  # noqa: E731
                           bbytes(kv[1]["budget"]) if kv[1]["budget"] else 0, kv[0])
        for cfg, e in sorted(A[fam].items(), key=keyf):
            if not e["seeds"]:
                w(f"| {cfg} | {e['group']} | 0 | – | – | – | – | – | – | – | – | – |")
                continue
            m, lo, hi, n = agg(e, prim(fam))
            F = agg(e, "forgetting_mean")[0]
            Fw = agg(e, "forgetting_worst")[0]
            bm = agg(e, "bytes_max")[0]
            bx = max(mm.get("bytes_max") or 0 for mm in e["seeds"].values())
            B = bbytes(e["budget"]) if e["budget"] else matched_of(mans, fam, e["arm"])
            wv, wn = within(e, B)
            cpu = agg(e, "cpu_train_s")[0]
            bit = [mm.get("persist_bitwise") for mm in e["seeds"].values()]
            bits = "yes" if bit and all(b is True for b in bit) else ("NO" if any(b is False for b in bit) else "–")
            l3 = R5.l3_label(R5.level3(e))
            l3p = R5.l3_label(R5.level3(e, R5.TREND_TOL))
            w(f"| {cfg} | {e['group']} | {n} | {fmt(m, lo, hi)} | {fmt(F)} | {fmt(Fw)} | "
              f"{'–' if bm is None else f'{bm / KIB:.0f}'} / {bx / KIB:.0f} | {'yes' if wv == wn else f'NO ({wv}/{wn})'}"
              f" | {fmt(cpu, d=1)} | {bits} | {l3} | {l3p} |")
            dump[cfg] = {"group": e["group"], "budget": e["budget"], "role": e["role"],
                         "per_seed": {str(k): {kk: mm.get(kk) for kk in ("final_mean", "forgetting_mean",
                                                                         "forgetting_worst", "bytes_max",
                                                                         "within_budget", "persist_bitwise",
                                                                         "cpu_train_s", "acquired_frac",
                                                                         "diag_late_minus_early",
                                                                         "late_diag_ratio_to_fresh")}
                                      | {"primary": PR.get(mm, prim(fam)), "family": mm.get("family")}
                                      for k, mm in sorted(e["seeds"].items())}}
        with open(os.path.join(DATA, f"{fam}.json.tmp"), "w") as f:
            json.dump(dump, f, indent=1, default=str)
        os.replace(os.path.join(DATA, f"{fam}.json.tmp"), os.path.join(DATA, f"{fam}.json"))
        # paired differences of every candidate vs every arm at its matched budget and at 1 MiB
        cands = [c for c, e in A[fam].items() if e["group"] == "candidate" and e["seeds"]]
        if cands:
            w("")
            w("Paired differences (candidate − arm), mean [95% CI] and category, at 1 MiB and at the candidate's "
              "matched budget:")
            w("")
            w("| candidate | vs | @1M | @matched |")
            w("|---|---|---|---|")
            for c in cands:
                mbl = blabel(matched_of(mans, fam, A[fam][c]["arm"]))
                arms = [a for a in SIZED + LAYOUT if f"1M-{a}" in A[fam] or f"{mbl}-{a}" in A[fam]]
                for a in arms:
                    r1 = paired(fam, A, c, f"1M-{a}")
                    rm = paired(fam, A, c, f"{mbl}-{a}") if mbl != "1M" else r1
                    w(f"| {c} | {a} | {dcell(r1)} | {dcell(rm)} ({mbl}) |")
        # family-specific secondary metrics (R5 KEYS) for the candidates and the primary comparators
        keys = R5.KEYS.get(fam, [])
        if keys:
            w("")
            w("Family metrics (sealed, mean [95% CI]):")
            w("")
            w("| config | " + " | ".join(k.split(".")[-1] for k in keys) + " |")
            w("|---|" + "---|" * len(keys))
            for cfg, e in sorted(A[fam].items(), key=keyf):
                if not e["seeds"]:
                    continue
                w(f"| {cfg} | " + " | ".join(fmt(*agg(e, k)[:3]) for k in keys) + " |")
    # ---------------------------------------------------------------- Pareto
    w("")
    w("## 4. Bytes-vs-score Pareto tables")
    w("")
    w("Every arm × budget and every candidate; sorted by measured bytes; **P** = Pareto-optimal (no other row has ≤ "
      "bytes and ≥ score with one strict).")
    for fam in ORDER:
        if fam not in A:
            continue
        rows = pareto(fam, A)
        w("")
        w(f"**{fam}**")
        w("")
        w("| config | group | bytes KiB | primary | Pareto |")
        w("|---|---|---|---|---|")
        for r in rows:
            w(f"| {r['cfg']} | {r['group']} | {r['bytes'] / KIB:.0f} | {fmt(r['m'], r['lo'], r['hi'])} | "
              f"{'**P**' if r['pareto'] else ''} |")
    # ---------------------------------------------------------------- tuning of layout-given arms
    w("")
    w("## 5. Tuning of the schema-matched baselines (dev seed 1000, 8 configurations each; D-R6-DEV-1)")
    w("")
    for p in sorted(glob.glob(os.path.join(ROOT, "results", "R6-CONFIRM", "tuning", "*", "SELECTION.json"))):
        s = json.load(open(p))
        w(f"- `{os.path.relpath(p, ROOT)}` (sha256 `{sha_file(p)[:16]}`): " + "; ".join(
            f"{a} → {v['config_id']} {json.dumps(v['kwargs'])} (dev C.final_mean {v['score']:.3f})"
            for a, v in sorted(s["selected"].items())))
    # ---------------------------------------------------------------- status
    w("")
    w("## 6. Run status, failures, flags")
    w("")
    w("| manifest | done | finally failed | pending |")
    w("|---|---|---|---|")
    for k, s in status.items():
        w(f"| {k} | {s['done']} | {s['failed']} | {s['pending']} |")
    fails = [f for s in status.values() for f in s["failures"]]
    if fails:
        w("")
        w("Failures (FAILED.json after the runner's retries; never substituted):")
        for f in fails:
            w(f"- {f['cell']}: `{f['error'][:240]}`")
    fl: dict = {}
    for fam in A:
        for cfg, e in A[fam].items():
            for k, mm in e["seeds"].items():
                for f in (mm.get("flags") or {}):
                    if f in ("forgetting_above_L3", "over_budget", "plasticity_below_fresh", "no_acquisition"):
                        continue
                    fl.setdefault(f, []).append(f"{fam}/{cfg}__sealed{k}")
    w("")
    w("Evaluator flags other than the expected performance flags (forgetting_above_L3, over_budget, "
      "plasticity_below_fresh, no_acquisition), per family, with the count of R5 screening cells of the same family "
      "carrying the same flag (R5 comparison computed from results/R5-SCREEN-*/*/metrics.json):")
    w("")
    if not fl:
        w("none")
    for f, v in sorted(fl.items()):
        by: dict = {}
        for x in v:
            by.setdefault(x.split("/")[0], []).append(x)
        for fam, xs in sorted(by.items()):
            arms = sorted({x.split("/")[1].split("__")[0] for x in xs})
            r5n = r5t = 0
            for mp in glob.glob(os.path.join(ROOT, "results", f"R5-SCREEN-{fam}*", "*", "metrics.json")):
                r5t += 1
                try:
                    r5n += bool((json.load(open(mp)).get("flags") or {}).get(f))
                except (OSError, ValueError):
                    pass
            w(f"- `{f}` on {fam}: {len(xs)} R6 cells, arms {', '.join(arms[:8])}{' …' if len(arms) > 8 else ''}; "
              f"R5 {fam}: {r5n} / {r5t} cells")
    # ---------------------------------------------------------------- provenance
    w("")
    w("## 7. Provenance")
    w("")
    regl = [json.loads(x) for x in open(os.path.join(ROOT, "experiments", "REGISTRY.jsonl")) if '"R6-' in x]
    for fam, m in mans.items():
        sha = reg.canonical_sha(m)
        ev = [f"{e['event']} {e['time'][:19]}" for e in regl if e["exp_id"] == m["exp_id"]]
        w(f"- `experiments/{m['exp_id']}/manifest.json` sha256 `{sha[:16]}…` — registry: {', '.join(ev)}")
    for p in sorted(glob.glob(os.path.join(ROOT, "experiments", "R6-TUNE-*", "manifest.json"))):
        m = reg.load_manifest(p)
        ev = [f"{e['event']} {e['time'][:19]}" for e in regl if e["exp_id"] == m["exp_id"]]
        w(f"- `experiments/{m['exp_id']}/manifest.json` sha256 `{reg.canonical_sha(m)[:16]}…` — registry: "
          f"{', '.join(ev)}")
    w(f"- `experiments/R6-PLAN/learners/r6lb.py` sha256 `{sha_file(os.path.join(ROOT, 'experiments', 'R6-PLAN', 'learners', 'r6lb.py'))[:16]}…` "
      "(pinned in the manifests; every cell's `r6_env.json` records it)")
    w("- Level-3 functions and metric extraction: reviews/R5/make_report.py (level3, l3_label, R5-DEC-8 TREND_TOL) and "
      "experiments/R5-PLAN/famx.py, imported unchanged; per-seed values: reviews/R6/report_data/<FAM>.json.")
    with open(os.path.join(HERE, "REPORT.md.tmp"), "w") as f:
        f.write("\n".join(L) + "\n")
    os.replace(os.path.join(HERE, "REPORT.md.tmp"), os.path.join(HERE, "REPORT.md"))
    print(f"REPORT.md written: {n_done}/{n_all} cells")


if __name__ == "__main__":
    main()
