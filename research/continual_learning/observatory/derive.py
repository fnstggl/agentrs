"""Registered derivations: the only way numbers and plotted series reach a page.

Each function takes the loaded collection plus JSON-serialisable arguments and returns a JSON-serialisable value.
Tests re-load all artefacts from disk and re-execute every derivation recorded in site/provenance.json and
site/data/*.json, comparing to what was rendered.
"""
from __future__ import annotations

import math
import re
from collections import OrderedDict

import numpy as np

from . import metrics as M
from .prov import deriv, resolve_pointer


# ------------------------------------------------------------------------------------------------------- helpers
def _cache(coll):
    c = coll.__dict__.get("_cache")
    if c is None:
        c = coll.__dict__["_cache"] = {}
    return c


def status_of(coll, run, tol):
    key = ("status", run.key, tol)
    c = _cache(coll)
    if key not in c:
        c[key] = M.cell_status(run, tol)
    return c[key]


def rowstats_of(coll, run, tol):
    key = ("rows", run.key, tol)
    c = _cache(coll)
    if key not in c:
        c[key] = M.row_stats(run, tol)
    return c[key]


def by_learner(exp) -> "OrderedDict[str, list]":
    out = OrderedDict()
    for r in exp.runs:
        out.setdefault(r.learner, []).append(r)
    return out


def slots(exp) -> dict:
    """learner -> categorical slot (1..4) for the experiment's highlighted comparators (first match per regex)."""
    out, used = {}, set()
    learners = exp.learners()
    for k, pat in enumerate(exp.highlight[:4]):
        for l in learners:
            if l not in used and re.search(pat, l):
                out[l] = len(out) + 1
                used.add(l)
                break
    return out


def score_range(coll, exp) -> tuple:
    key = ("range", exp.id)
    c = _cache(coll)
    if key not in c:
        vals = []
        for r in exp.runs:
            st, _, _ = status_of(coll, r, exp.regress_tol)
            m = (st == M.RET) | (st == M.REG)
            v = np.asarray(r.R, float)[m]
            vals.append(v[np.isfinite(v)])
        v = np.concatenate(vals) if vals else np.array([0.0, 1.0])
        lo, hi = (float(np.min(v)), float(np.max(v))) if len(v) else (0.0, 1.0)
        if "accuracy" in exp.metric:
            lo, hi = min(lo, 0.0), max(hi, 1.0)
        c[key] = (lo, hi)
    return c[key]


def final_stats(coll, run, tol) -> dict:
    key = ("final", run.key, tol)
    c = _cache(coll)
    if key not in c:
        rs = rowstats_of(coll, run, tol)
        last = len(rs["t"]) - 1
        worst = [v for v in rs["F_max"] if v is not None]
        c[key] = {"acc_final": rs["acc"][last], "F_mean_final": rs["F_mean"][last], "F_max_final": rs["F_max"][last],
                  "F_p95_final": rs["F_p95"][last], "F_max_transient": max(worst) if worst else None,
                  "n_reg_final": rs["n_reg"][last], "n_final": rs["n"][last],
                  "learning_acc": M.learning_acc(run), "late_learning_acc": M.late_learning_acc(run),
                  "cohort_acc_final": rs["cohort_acc"][last]}
    return c[key]


RES_KEYS = ("n_params_total", "n_params_active", "persistent_bytes", "stored_samples", "train_flops")


def run_field(coll, run, field, tol):
    if field in RES_KEYS:
        rf = run.resources_final or {}
        v = rf.get(field)
        return float(v) if isinstance(v, (int, float)) else None
    if field == "wall_s":
        if run.src.path.endswith(".npz"):
            return None
        d = coll.reg.json(run.src.path)
        parent = run.ptr.rsplit("/", 1)[0] if run.ptr else ""
        for p in (parent + "/wall_s", parent + "/sec", "/wall_s", "/wall_total_s"):
            try:
                v = resolve_pointer(d, p)
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    return float(v)
            except (KeyError, IndexError, TypeError, ValueError):
                pass
        return None
    if field == "transfer_final":
        tr = transfer_rows(coll, run)
        return tr[-1] if tr else None
    return final_stats(coll, run, tol).get(field)


def transfer_rows(coll, run):
    """Held-out / out-of-distribution / unseen-objective score per evaluated row, from the source field that the
    adapter recorded (mean over finite entries). None when the source has no such field."""
    if not run.src.path.endswith(".json"):
        return None
    d = coll.reg.json(run.src.path)
    for key in ("R_ood", "R_unseen", "heldout_rows"):
        if key in run.extras:
            A = resolve_pointer(d, run.extras[key])
            out = []
            for row in A:
                v = np.asarray([np.nan if x is None else x for x in row], float)
                v = v[np.isfinite(v)]
                out.append(float(v.mean()) if len(v) else None)
            return out
    if "heldout" in run.extras:
        h = resolve_pointer(d, run.extras["heldout"])
        if isinstance(h, list) and h and isinstance(h[0], (int, float)):
            return [float(x) for x in h]
    return None


TRANSFER_LABEL = {"R_ood": "out-of-distribution score (mean over tasks)",
                  "R_unseen": "zero-shot normalised return on unseen objectives",
                  "heldout_rows": "held-out score (mean over tasks)", "heldout": "held-out novel-configuration accuracy"}


def transfer_kind(exp):
    for r in exp.runs:
        for key in ("R_ood", "R_unseen", "heldout_rows", "heldout"):
            if key in r.extras:
                return key
    return None


def _ci(vals):
    m, lo, hi, n = M.mean_ci(vals)
    return {"mean": m, "lo": lo, "hi": hi, "n": n}


# -------------------------------------------------------------------------------------------------- scalar numbers
@deriv("json")
def d_json(coll, path, pointer):
    return resolve_pointer(coll.reg.json(path), pointer)


@deriv("check_value")
def d_check_value(coll, exp, idx):
    c = coll.experiments[exp].checks[idx]
    return resolve_pointer(coll.reg.json(c.src.path), c.ptr)


@deriv("n_experiments")
def d_n_experiments(coll, kind, with_runs=False):
    return sum(1 for e in coll.experiments.values() if e.kind == kind and (not with_runs or e.runs))


@deriv("n_registered")
def d_n_registered(coll, event=None):
    ids = {}
    for r in coll.registry_rows:
        if isinstance(r, dict) and "exp_id" in r:
            ids[r["exp_id"]] = r.get("event")
    return len(ids) if event is None else sum(1 for v in ids.values() if v == event)


@deriv("n_runs")
def d_n_runs(coll, kind=None, exp=None):
    if exp:
        return len(coll.experiments[exp].runs)
    return sum(len(e.runs) for e in coll.experiments.values() if kind is None or e.kind == kind)


@deriv("n_learners")
def d_n_learners(coll, exp):
    return len(coll.experiments[exp].learners())


@deriv("n_seeds")
def d_n_seeds(coll, exp):
    return len({r.seed for r in coll.experiments[exp].runs})


@deriv("n_sources_exp")
def d_n_sources_exp(coll, exp):
    return len(coll.experiments[exp].sources())


@deriv("n_sources_total")
def d_n_sources_total(coll, state=None):
    return sum(1 for s in coll.reg.srcs.values() if state is None or s.state == state)


@deriv("exp_T")
def d_exp_T(coll, exp):
    Ts = sorted({r.T for r in coll.experiments[exp].runs})
    return Ts[-1] if Ts else None


@deriv("max_T")
def d_max_T(coll):
    return max((r.T for r in coll.all_runs()), default=None)


@deriv("n_cells")
def d_n_cells(coll, exp=None):
    runs = coll.experiments[exp].runs if exp else list(coll.all_runs())
    return int(sum(np.isfinite(np.asarray(r.R, float)).sum() for r in runs))


@deriv("n_reg_final")
def d_n_reg_final(coll, exp=None, which="cells"):
    exps = [coll.experiments[exp]] if exp else list(coll.experiments.values())
    tot = 0
    for e in exps:
        for r in e.runs:
            n = final_stats(coll, r, e.regress_tol)["n_reg_final"] or 0
            tot += n if which == "cells" else int(n > 0)
    return tot


@deriv("n_learned_final")
def d_n_learned_final(coll, exp=None):
    exps = [coll.experiments[exp]] if exp else list(coll.experiments.values())
    return int(sum((final_stats(coll, r, e.regress_tol)["n_final"] or 0) for e in exps for r in e.runs))


@deriv("n_checks")
def d_n_checks(coll, passed="any", exp=None, category=None, claimed=None):
    cs = [c for c in coll.all_checks() if (exp is None or c.exp_id == exp) and (category is None or c.category == category)
          and (claimed is None or c.claimed == claimed)]
    if passed == "any":
        return len(cs)
    want = {"true": True, "false": False, "none": None}[passed]
    return sum(1 for c in cs if c.passed is want)


@deriv("check_max")
def d_check_max(coll, exp, category):
    vals = []
    for c in coll.experiments[exp].checks:
        if c.category == category:
            v = resolve_pointer(coll.reg.json(c.src.path), c.ptr)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
                vals.append(abs(float(v)))
    return max(vals) if vals else None


@deriv("n_repro")
def d_n_repro(coll, cls=None):
    return sum(1 for r in coll.repro if cls is None or r["class"] == cls)


@deriv("n_state_files")
def d_n_state_files(coll):
    return len(coll.state_files)


@deriv("state_bytes")
def d_state_bytes(coll, path):
    import os
    return os.path.getsize(os.path.join(coll.root, path))


@deriv("bytes_sum")
def d_bytes_sum(coll, paths):
    import os
    return sum(os.path.getsize(os.path.join(coll.root, p)) for p in paths)


@deriv("learner_stat")
def d_learner_stat(coll, exp, learner, field, stat="mean"):
    e = coll.experiments[exp]
    vals = [run_field(coll, r, field, e.regress_tol) for r in e.runs if r.learner == learner]
    s = _ci(vals)
    return s[stat]


@deriv("exp_sum")
def d_exp_sum(coll, exp, field):
    e = coll.experiments[exp]
    vals = [run_field(coll, r, field, e.regress_tol) for r in e.runs]
    vals = [v for v in vals if v is not None]
    return float(sum(vals)) if vals else None


@deriv("exp_max")
def d_exp_max(coll, exp, field):
    e = coll.experiments[exp]
    vals = [run_field(coll, r, field, e.regress_tol) for r in e.runs]
    vals = [v for v in vals if v is not None]
    return float(max(vals)) if vals else None


@deriv("growth_class")
def d_growth_class(coll, exp, learner, key, out="class"):
    e = coll.experiments[exp]
    per = []
    for r in e.runs:
        if r.learner != learner or not r.resources:
            continue
        xs = [int(t) + 1 for t in r.row_time]
        ys = [res.get(key) for res in r.resources]
        if any(not isinstance(y, (int, float)) for y in ys):
            continue
        per.append((xs, ys))
    g = M.growth_class(per)
    return g.get(out)


@deriv("series_growth_class")
def d_series_growth_class(coll, exp, kind, label, out="class"):
    e = coll.experiments[exp]
    per = [(s.x, s.y) for s in e.series if s.kind == kind and s.label == label]
    return M.growth_class(per).get(out)


@deriv("repro_cell")
def d_repro_cell(coll, idx, col):
    return coll.repro[idx]["cells"][col]


# --------------------------------------------------------------------------------------------------- chart data
@deriv("heatmap")
def d_heatmap(coll, run, tol):
    r = coll.run(run)
    e = coll.experiments[r.exp_id]
    st, F, _ = status_of(coll, r, tol)
    lo, hi = score_range(coll, e)
    R = np.asarray(r.R, float)
    span = hi - lo if hi > lo else 1.0
    nb = 13
    bins = np.clip(np.floor((R - lo) / span * nb), 0, nb - 1)
    chars = "0123456789abc"
    cells = []
    for k in range(R.shape[0]):
        row = []
        for i in range(R.shape[1]):
            s = st[k, i]
            row.append({M.NYL: "N", M.NE: ".", M.REG: "X", M.REV: "V"}.get(int(s)) or chars[int(bins[k, i])])
        cells.append("".join(row))
    counts = {M.STATUS_NAMES[s]: int((st == s).sum()) for s in M.STATUS_NAMES}
    out = {"t": r.extras.get("t_display") or [int(t) + 1 for t in r.row_time],
           "t_label": r.extras.get("time_unit", "tasks trained"), "K": int(R.shape[0]), "T": int(R.shape[1]), "lo": lo, "hi": hi,
           "tol": tol, "cells": cells, "counts": counts, "src": r.src.path, "ptr": r.ptr,
           "transform": r.extras.get("transform")}
    if R.size <= 600:
        out["tips"] = [[[None if not np.isfinite(R[k, i]) else float(R[k, i]),
                         None if not np.isfinite(F[k, i]) else float(F[k, i])] for i in range(R.shape[1])]
                       for k in range(R.shape[0])]
    return out


@deriv("forgetting_curves")
def d_forgetting_curves(coll, exp, stat):
    """Per learner: seed-mean (and 95% t-interval) of a per-row statistic against tasks trained."""
    e = coll.experiments[exp]
    sl = slots(e)
    series, rows = [], []
    for learner, runs in by_learner(e).items():
        per_t = OrderedDict()
        for r in runs:
            rs = rowstats_of(coll, r, e.regress_tol)
            for t, v in zip(rs["t"], rs[stat]):
                per_t.setdefault(t, []).append(v)
        xs, ys, los, his = [], [], [], []
        for t in sorted(per_t):
            c = _ci(per_t[t])
            if c["mean"] is None:
                continue
            xs.append(t)
            ys.append(c["mean"])
            los.append(c["lo"])
            his.append(c["hi"])
            rows.append([learner, t, c["mean"], c["lo"], c["hi"], c["n"]])
        series.append({"name": learner, "x": xs, "y": ys, "lo": los, "hi": his, "slot": sl.get(learner)})
    return {"series": series, "table": {"columns": ["learner", "tasks_trained", "mean", "ci_lo", "ci_hi", "n_seeds"],
                                        "rows": rows}}


def _bin(xs, ys, nbins=50):
    if len(xs) <= nbins * 2:
        return xs, ys
    edges = np.linspace(min(xs), max(xs) + 1, nbins + 1)
    bx, by = [], []
    xa, ya = np.asarray(xs, float), np.asarray([np.nan if v is None else v for v in ys], float)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (xa >= a) & (xa < b) & np.isfinite(ya)
        if m.any():
            bx.append(float(xa[m].mean()))
            by.append(float(ya[m].mean()))
    return bx, by


@deriv("diag_curves")
def d_diag_curves(coll, exp):
    """New-task learning: score right after training task i (source `diag`/curve end), seed mean, binned to at most
    fifty points when T > 100 (bin means)."""
    e = coll.experiments[exp]
    sl = slots(e)
    series, rows = [], []
    for learner, runs in by_learner(e).items():
        ds = [np.asarray([np.nan if x is None else x for x in r.diag], float) for r in runs if r.diag is not None]
        if not ds:
            continue
        L = min(len(d) for d in ds)
        D = np.vstack([d[:L] for d in ds])
        with np.errstate(all="ignore"):
            mean = np.nanmean(D, axis=0)
        xs = list(range(1, L + 1))
        ys = [None if not np.isfinite(v) else float(v) for v in mean]
        bx, by = _bin(xs, ys)
        series.append({"name": learner, "x": bx, "y": by, "slot": sl.get(learner)})
        rows += [[learner, x, y] for x, y in zip(bx, by)]
        fr = [np.asarray([np.nan if x is None else x for x in r.fresh_diag], float) for r in runs
              if r.fresh_diag is not None]
        if fr and sl.get(learner):
            F = np.vstack([f[:L] for f in fr])
            with np.errstate(all="ignore"):
                fm = np.nanmean(F, axis=0)
            fx, fy = _bin(xs, [None if not np.isfinite(v) else float(v) for v in fm])
            series.append({"name": f"fresh learner ({learner})", "x": fx, "y": fy, "slot": None})
            rows += [[f"fresh learner ({learner})", x, y] for x, y in zip(fx, fy)]
    return {"series": series, "table": {"columns": ["learner", "task", "score_after_learning"], "rows": rows}}


@deriv("learner_dots")
def d_learner_dots(coll, exp, field):
    """Seed-level values + mean + 95% t-interval per learner for one field (final stats, resources, wall time)."""
    e = coll.experiments[exp]
    sl = slots(e)
    rows = []
    for learner, runs in by_learner(e).items():
        vals = [run_field(coll, r, field, e.regress_tol) for r in runs]
        seeds = [v for v in vals if v is not None]
        if not seeds:
            continue
        c = _ci(seeds)
        rows.append({"name": learner, "seeds": seeds, "mean": c["mean"], "lo": c["lo"], "hi": c["hi"],
                     "slot": sl.get(learner), "family": runs[0].family,
                     "privileged": runs[0].privileged})
    rows.sort(key=lambda r: (r["mean"] is None, -(r["mean"] or 0)))
    return {"rows": rows, "table": {"columns": ["learner", "family", "mean", "ci_lo", "ci_hi", "n_seeds", "seed_values"],
                                    "rows": [[r["name"], r["family"], r["mean"], r["lo"], r["hi"], len(r["seeds"]),
                                              " ".join(repr(v) for v in r["seeds"])] for r in rows]}}


@deriv("auc_dots")
def d_auc_dots(coll, exp):
    """Mean within-task learning-curve area (trapezoid on [0, 1]) over tasks, per seed."""
    e = coll.experiments[exp]
    sl = slots(e)
    rows = []
    for learner, runs in by_learner(e).items():
        seeds = []
        for r in runs:
            if not r.curves:
                continue
            a = [M.curve_auc(c) for c in r.curves]
            a = [x for x in a if x is not None]
            if a:
                seeds.append(float(np.mean(a)))
        if seeds:
            c = _ci(seeds)
            rows.append({"name": learner, "seeds": seeds, "mean": c["mean"], "lo": c["lo"], "hi": c["hi"],
                         "slot": sl.get(learner)})
    rows.sort(key=lambda r: -(r["mean"] or 0))
    return {"rows": rows, "table": {"columns": ["learner", "mean_auc", "ci_lo", "ci_hi"],
                                    "rows": [[r["name"], r["mean"], r["lo"], r["hi"]] for r in rows]}}


@deriv("fresh_ratio_dots")
def d_fresh_ratio_dots(coll, exp, frac=0.2):
    """Late plasticity relative to a fresh learner: mean just-trained score over the last `frac` of tasks divided by
    the fresh learner's on the same tasks (same seed). Fresh learner = source field `fresh_diag`, else the
    experiment's learner named `fresh`."""
    e = coll.experiments[exp]
    sl = slots(e)
    fresh_runs = {r.seed: r for r in e.runs if r.learner == "fresh"}
    rows = []
    for learner, runs in by_learner(e).items():
        if learner == "fresh":
            continue
        seeds = []
        for r in runs:
            if r.diag is None:
                continue
            ref = r.fresh_diag if r.fresh_diag is not None else (fresh_runs[r.seed].diag if r.seed in fresh_runs
                                                                  and fresh_runs[r.seed].diag is not None else None)
            if ref is None:
                continue
            d = np.asarray([np.nan if x is None else x for x in r.diag], float)
            f = np.asarray([np.nan if x is None else x for x in ref], float)
            L = min(len(d), len(f))
            k = max(1, int(L * frac))
            a, b = np.nanmean(d[L - k:L]), np.nanmean(f[L - k:L])
            if np.isfinite(a) and np.isfinite(b) and abs(b) > 1e-12:
                seeds.append(float(a / b))
        if seeds:
            c = _ci(seeds)
            rows.append({"name": learner, "seeds": seeds, "mean": c["mean"], "lo": c["lo"], "hi": c["hi"],
                         "slot": sl.get(learner)})
    rows.sort(key=lambda r: -(r["mean"] or 0))
    return {"rows": rows, "table": {"columns": ["learner", "late_ratio_vs_fresh", "ci_lo", "ci_hi"],
                                    "rows": [[r["name"], r["mean"], r["lo"], r["hi"]] for r in rows]}}


@deriv("diagnostic_dots")
def d_diagnostic_dots(coll, exp, key):
    """End-of-stream network diagnostics recorded by the source (`diagnostics_end`): mean over hidden layers."""
    e = coll.experiments[exp]
    sl = slots(e)
    rows = []
    for learner, runs in by_learner(e).items():
        seeds = []
        for r in runs:
            if "diagnostics_end" not in r.extras:
                continue
            d = resolve_pointer(coll.reg.json(r.src.path), r.extras["diagnostics_end"])
            v = d.get(key) if isinstance(d, dict) else None
            if isinstance(v, list) and v:
                seeds.append(float(np.mean(v)))
            elif isinstance(v, (int, float)):
                seeds.append(float(v))
        if seeds:
            c = _ci(seeds)
            rows.append({"name": learner, "seeds": seeds, "mean": c["mean"], "lo": c["lo"], "hi": c["hi"],
                         "slot": sl.get(learner)})
    rows.sort(key=lambda r: -(r["mean"] or 0))
    return {"rows": rows, "table": {"columns": ["learner", key, "ci_lo", "ci_hi"],
                                    "rows": [[r["name"], r["mean"], r["lo"], r["hi"]] for r in rows]}}


@deriv("free_capacity")
def d_free_capacity(coll, exp):
    """Remaining free capacity = 1 - locked fraction after each task (source field locked_frac_by_task), seed mean."""
    e = coll.experiments[exp]
    sl = slots(e)
    series, rows = [], []
    for learner, runs in by_learner(e).items():
        arrs = []
        for r in runs:
            if "locked_frac_by_task" in r.extras:
                v = resolve_pointer(coll.reg.json(r.src.path), r.extras["locked_frac_by_task"])
                arrs.append(np.asarray(v, float))
        if not arrs:
            continue
        L = min(len(a) for a in arrs)
        m = 1.0 - np.mean(np.vstack([a[:L] for a in arrs]), axis=0)
        xs, ys = list(range(1, L + 1)), [float(x) for x in m]
        series.append({"name": learner, "x": xs, "y": ys, "slot": sl.get(learner) or (len(series) % 4) + 1})
        rows += [[learner, x, y] for x, y in zip(xs, ys)]
    return {"series": series, "table": {"columns": ["learner", "task", "free_fraction"], "rows": rows}}


@deriv("transfer_curves")
def d_transfer_curves(coll, exp):
    e = coll.experiments[exp]
    sl = slots(e)
    series, rows = [], []
    for learner, runs in by_learner(e).items():
        per_t = OrderedDict()
        for r in runs:
            tr = transfer_rows(coll, r)
            if tr is None:
                continue
            ts = [int(t) + 1 for t in r.row_time]
            for t, v in zip(ts, tr):
                per_t.setdefault(t, []).append(v)
        xs, ys, los, his = [], [], [], []
        for t in sorted(per_t):
            c = _ci(per_t[t])
            if c["mean"] is None:
                continue
            xs.append(t)
            ys.append(c["mean"])
            los.append(c["lo"])
            his.append(c["hi"])
            rows.append([learner, t, c["mean"], c["lo"], c["hi"], c["n"]])
        if xs:
            series.append({"name": learner, "x": xs, "y": ys, "lo": los, "hi": his, "slot": sl.get(learner)})
    return {"series": series, "kind": transfer_kind(e),
            "table": {"columns": ["learner", "tasks_trained", "mean", "ci_lo", "ci_hi", "n_seeds"], "rows": rows}}


@deriv("growth_runs")
def d_growth_runs(coll, exp, key):
    """Resource `key` recorded after each evaluated row, seed mean, against tasks trained."""
    e = coll.experiments[exp]
    sl = slots(e)
    series, rows = [], []
    for learner, runs in by_learner(e).items():
        per_t = OrderedDict()
        for r in runs:
            if not r.resources:
                continue
            for t, res in zip(r.row_time, r.resources):
                v = res.get(key) if isinstance(res, dict) else None
                if isinstance(v, (int, float)):
                    per_t.setdefault(int(t) + 1, []).append(float(v))
        if not per_t:
            continue
        xs = sorted(per_t)
        ys = [float(np.mean(per_t[t])) for t in xs]
        series.append({"name": learner, "x": xs, "y": ys, "slot": sl.get(learner)})
        rows += [[learner, x, y] for x, y in zip(xs, ys)]
    return {"series": series, "table": {"columns": ["learner", "tasks_trained", key], "rows": rows}}


@deriv("series_lines")
def d_series_lines(coll, exp, kind, max_slots=4):
    """Generic measured series (growth / mechanism) grouped by label; seed-mean when x grids agree."""
    e = coll.experiments[exp]
    groups = OrderedDict()
    for s in e.series:
        if s.kind == kind:
            groups.setdefault(s.label, []).append(s)
    series, rows = [], []
    for j, (label, ss) in enumerate(groups.items()):
        xs = ss[0].x
        if all(list(s.x) == list(xs) for s in ss):
            ys = [float(np.mean([s.y[i] for s in ss])) for i in range(len(xs))]
        else:
            xs, ys = ss[0].x, [float(v) for v in ss[0].y]
        series.append({"name": label, "x": list(xs), "y": ys, "slot": (j + 1) if j < max_slots else None,
                       "n": len(ss)})
        rows += [[label, x, y, len(ss)] for x, y in zip(xs, ys)]
    refs = []
    trues = {s.meta.get("true") for s in e.series if s.kind == kind and s.meta.get("true") is not None}
    for t in sorted(trues):
        refs.append({"y": t, "label": "true count"})
    return {"series": series, "refs": refs,
            "table": {"columns": ["label", "x", "y_mean", "n_seeds"], "rows": rows}}


@deriv("xy_series")
def d_xy_series(coll, exp, kind):
    """Scatter of a measured (x, y) series kind, all seeds, one group per label."""
    e = coll.experiments[exp]
    groups = OrderedDict()
    for s in e.series:
        if s.kind == kind:
            groups.setdefault(s.label, []).extend([(x, y, s.seed) for x, y in zip(s.x, s.y)])
    out = []
    for j, (label, pts) in enumerate(groups.items()):
        out.append({"name": label, "slot": j + 1 if j < 3 else None, "pts": [[x, y, sd] for x, y, sd in pts]})
    return {"groups": out, "table": {"columns": ["label", "x", "y", "seed"],
                                     "rows": [[g["name"], p[0], p[1], p[2]] for g in out for p in g["pts"]]}}


@deriv("pareto")
def d_pareto(coll, exp, xf, yf, xb, yb):
    """Seed-mean per learner for two fields; non-dominated set under the stated directions."""
    e = coll.experiments[exp]
    pts = []
    for learner, runs in by_learner(e).items():
        xv = [run_field(coll, r, xf, e.regress_tol) for r in runs]
        yv = [run_field(coll, r, yf, e.regress_tol) for r in runs]
        cx, cy = _ci(xv), _ci(yv)
        if cx["mean"] is None or cy["mean"] is None:
            continue
        pts.append({"name": learner, "x": cx["mean"], "y": cy["mean"], "n": min(cx["n"], cy["n"]),
                    "privileged": runs[0].privileged})
    front = M.pareto_front([p["x"] for p in pts], [p["y"] for p in pts], xb, yb)
    return {"points": pts, "front": front, "x_better": xb, "y_better": yb,
            "table": {"columns": ["learner", xf, yf, "n_seeds", "pareto_optimal"],
                      "rows": [[p["name"], p["x"], p["y"], p["n"], i in front] for i, p in enumerate(pts)]}}


@deriv("ea1_scatter")
def d_ea1_scatter(coll, exp, solvers):
    """E-A1: relative weight error of each incremental solver vs the condition number of A (same row)."""
    e = coll.experiments[exp]
    groups = OrderedDict((s, []) for s in solvers)
    for c in e.checks:
        if c.scope not in groups:
            continue
        d = coll.reg.json(c.src.path)
        row = resolve_pointer(d, c.ptr.rsplit("/", 1)[0])
        v, kappa = row.get(f"{c.scope}_relW"), row.get("kappa_A")
        if isinstance(v, (int, float)) and isinstance(kappa, (int, float)) and v > 0:
            groups[c.scope].append([kappa, v, row.get("seed")])
    out = [{"name": s, "slot": j + 1 if j < 3 else None, "pts": p} for j, (s, p) in enumerate(groups.items())]
    return {"groups": out, "table": {"columns": ["solver", "kappa_A", "relW", "seed"],
                                     "rows": [[g["name"], p[0], p[1], p[2]] for g in out for p in g["pts"]]}}


@deriv("check_category_values")
def d_check_category_values(coll, exp, category):
    """All values of one integrity category in an experiment (absolute values), for the distribution strip."""
    e = coll.experiments[exp]
    rows = []
    for c in e.checks:
        if c.category != category:
            continue
        v = resolve_pointer(coll.reg.json(c.src.path), c.ptr)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            rows.append({"name": c.scope, "v": abs(float(v)), "passed": c.passed})
    return {"rows": rows, "table": {"columns": ["scope", "abs_value", "passed"],
                                    "rows": [[r["name"], r["v"], r["passed"]] for r in rows]}}


@deriv("heat_range")
def d_heat_range(coll, exp):
    e = coll.experiments[exp]
    lo, hi = score_range(coll, e)
    return {"lo": lo, "hi": hi, "metric": e.metric}


@deriv("run_status_count")
def d_run_status_count(coll, run, status, final_only=False):
    r = coll.run(run)
    e = coll.experiments[r.exp_id]
    st, _, _ = status_of(coll, r, e.regress_tol)
    code = {v: k for k, v in M.STATUS_NAMES.items()}[status]
    return int((st[-1] == code).sum()) if final_only else int((st == code).sum())


@deriv("run_res")
def d_run_res(coll, run, key):
    r = coll.run(run)
    rf = r.resources_final or {}
    return rf.get(key)


@deriv("run_extra_json")
def d_run_extra_json(coll, run, extra, sub=None):
    r = coll.run(run)
    v = resolve_pointer(coll.reg.json(r.src.path), r.extras[extra])
    return v.get(sub) if sub is not None and isinstance(v, dict) else v


@deriv("n_series")
def d_n_series(coll, exp):
    return len(coll.experiments[exp].series)


@deriv("xy_series_multi")
def d_xy_series_multi(coll, exp, kinds):
    e = coll.experiments[exp]
    out = []
    for j, k in enumerate(kinds):
        pts = [[x, y, s.seed] for s in e.series if s.kind == k for x, y in zip(s.x, s.y)]
        out.append({"name": k.split(".", 1)[1].replace("_", " "), "slot": j + 1 if j < 3 else None, "pts": pts})
    return {"groups": out, "table": {"columns": ["kind", "x", "y", "seed"],
                                     "rows": [[g["name"], p[0], p[1], p[2]] for g in out for p in g["pts"]]}}


@deriv("check_strip")
def d_check_strip(coll, exps, category):
    """|value| of every check of one category, one row per artefact group (dot strip, no mean)."""
    rows = []
    for ex in exps:
        e = coll.experiments[ex]
        vals = []
        for c in e.checks:
            if c.category != category:
                continue
            v = resolve_pointer(coll.reg.json(c.src.path), c.ptr)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v != 0:
                vals.append(abs(float(v)))
        rows.append({"name": ex, "seeds": vals, "mean": None, "lo": None, "hi": None, "slot": None})
    return {"rows": rows, "table": {"columns": ["group", "abs_value"],
                                    "rows": [[r["name"], v] for r in rows for v in r["seeds"]]}}
