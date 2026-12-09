"""Supplementary Observatory figures (RECOVERY_DIRECTIVE section 18, "additional graphs where scientifically
valuable"), drawn only from run records and the WS-DX registries, with the same honesty rules as G01-G15
(figures.py): a quantity no record carries is NOT MEASURED, never 0 and never estimated.

* S01 throughput: environment ticks, agent-environment transitions and gradient updates per wall-clock second,
  between consecutive records of a run; plus the harness's own steady-state rate (run_end / schedule records).
* S02 training loss components: the loss-like metrics a learner put into its progress records.
* S03 parameter-update magnitudes and model size: update / gradient / parameter norms a learner recorded, and the
  parameter count from checkpoint or run_start records.
* S04 compute vs sample-efficiency Pareto: CPU-hours and transitions to the first verified discovery (censored runs
  shown as such), and the final evaluated competence against CPU-hours and against transitions with the
  non-dominated (Pareto) points marked.
* S05 discovery efficiency per parameter: unique verified discoveries per million parameters, per architecture.
"""
from __future__ import annotations

import math
import re
from collections import OrderedDict, defaultdict

from .dataset import ObservatoryData
from .figspec import SLOTS, STATUS_MEASURED, STATUS_NOT_MEASURED, STATUS_ZERO, FigureSpec, Panel, Series, family_style
from .figures import (MAX_FACETS, NO_DX_RUNS, _final_competence, _num, arch_key, caption_for, dedup_events,
                      empty_caption, facets, family, final_transitions, in_discovery_protocol, is_reference,
                      primary_metrics, run_label, verified_for)
from .stats import seed_ci

SUPPLEMENTARY = OrderedDict([
    ("S01", ("throughput", "Simulator and learner throughput")),
    ("S02", ("training_losses", "Training loss components")),
    ("S03", ("update_magnitudes", "Parameter-update magnitudes and model size")),
    ("S04", ("compute_sample_pareto", "Compute vs sample-efficiency Pareto frontier")),
    ("S05", ("discovery_per_parameter", "Discovery efficiency per parameter")),
])
LOSS_RE = re.compile(r"(loss|entropy|approx_kl|^kl$|_kl$|kl_|clip_frac|explained_var)", re.I)
UPDATE_RE = re.compile(r"((grad|update|param|weight|delta)[_a-z]*(norm|magnitude|rms|l2))|"
                       r"((norm|magnitude)[_a-z]*(grad|update|param|weight))", re.I)


def _counter_points(r) -> list:
    """[(transitions, ticks, updates, wall_s, cpu_s)] from every record that carries counters, in file order."""
    out = []
    for rec in r.records:
        c = rec.get("counters")
        if not isinstance(c, dict) or c.get("wall_clock_seconds") is None:
            continue
        out.append((c.get("agent_environment_transitions"), c.get("environment_ticks"), c.get("gradient_updates"),
                    c.get("wall_clock_seconds"), c.get("cpu_seconds")))
    return out


def _rates(pts: list, idx: int) -> tuple[list, list]:
    """Per-interval rate of counter `idx` per wall-second, at the interval's end transitions. Only intervals in which
    training experience advanced count (an interval spent evaluating a checkpoint adds no training transitions and
    is not a throughput sample)."""
    xs, ys = [], []
    for a, b in zip(pts, pts[1:]):
        dv = None if a[idx] is None or b[idx] is None else b[idx] - a[idx]
        dw = b[3] - a[3]
        if dv is None or dw <= 0 or dv < 0 or b[0] is None or a[0] is None or b[0] <= a[0]:
            continue
        xs.append(max(1, b[0]))
        ys.append(dv / dw)
    return xs, ys


def _steady(r):
    """The harness's own steady-state active transitions per second: run_end, else the last schedule record."""
    if r.end is not None and _num((r.end.get("raw") or {}).get("steady_active_transitions_per_s")):
        return r.end["raw"]["steady_active_transitions_per_s"], "run_end steady_active_transitions_per_s"
    for line in reversed(r.lines):
        if line.get("record_type") == "schedule" and _num(line.get("measured_active_transitions_per_s")):
            return line["measured_active_transitions_per_s"], "schedule measured_active_transitions_per_s"
    return None, None


# ------------------------------------------------------------------------------------------------ S01
def s01(D: ObservatoryData) -> FigureSpec:
    gid, (fn, title) = "S01", SUPPLEMENTARY["S01"]
    runs = [r for r in D.runs if r.header is not None]
    panels, rows = [], []
    for idx, label, key in ((1, "simulator: environment ticks / wall-second", "environment_ticks"),
                            (0, "agent-environment transitions / wall-second", "agent_environment_transitions"),
                            (2, "learner: gradient updates / wall-second", "gradient_updates")):
        series = []
        for r in runs:
            xs, ys = _rates(_counter_points(r), idx)
            if not xs:
                continue
            col, dash = family_style(family(r))
            series.append(Series("line", run_label(r), xs, ys, color=col, dash=dash, width=1.2,
                                 hover=[r.run_id] * len(xs)))
            rows += [{"figure": gid, "run_id": r.run_id, "counter": key, "transitions": x, "per_second": y}
                     for x, y in zip(xs, ys)]
        if series:
            panels.append(Panel(label, "agent-environment transitions (log)", "per wall-second", series, xlog=True))
        else:
            panels.append(Panel(label, status=STATUS_NOT_MEASURED,
                                message=f"No run recorded {key} together with wall-clock time in two or more records."))
    xs, ys, hov = [], [], []
    for r in runs:
        v, src = _steady(r)
        if v is None:
            continue
        xs.append(run_label(r) + f" ({r.experiment_id})"[:60])
        ys.append(v)
        hov.append(f"{r.run_id}: {src}")
        rows.append({"figure": gid, "run_id": r.run_id, "counter": "steady_active_transitions_per_s", "per_second": v})
    if xs:
        panels.append(Panel("harness steady-state active transitions / s (excludes compilation)", "", "per second",
                            [Series("bar", "steady rate", xs, ys, color=SLOTS[0], hover=hov)], categorical_x=True))
    measured = any(not p.empty for p in panels)
    if not runs:
        return FigureSpec(gid, fn, title, STATUS_NOT_MEASURED, [Panel("Throughput", status=STATUS_NOT_MEASURED,
                                                                      message="No run has emitted a run record yet.")],
                          empty_caption("no run records"))
    return FigureSpec(gid, fn, title, STATUS_MEASURED if measured else STATUS_NOT_MEASURED, panels,
                      caption_for(runs, "none (per-interval rates between consecutive records in which training "
                                  "transitions advanced)", "an interval that includes compilation or a checkpoint "
                                  "evaluation is slower; the first interval includes compilation"),
                      rows=rows, notes=["On the fused path the simulator and the learner run in one process, so these "
                                        "are end-to-end rates per counter, not isolated component throughputs."])


# ------------------------------------------------------------------------------------------------ S02 / S03
def _metric_series(runs: list, pattern) -> tuple[dict, dict]:
    """{metric: [(run, xs, ys)]} of numeric training metrics matching `pattern`; {metric: non-finite count}."""
    out, nonfinite = defaultdict(list), defaultdict(int)
    for r in runs:
        pts = defaultdict(lambda: ([], []))
        for a in r.by_type("accounting"):
            x = (a.get("counters") or {}).get("agent_environment_transitions")
            for m, v in (a.get("metrics") or {}).items():
                if not pattern.search(m) or isinstance(v, bool) or not isinstance(v, (int, float)):
                    continue
                if not math.isfinite(v):
                    nonfinite[m] += 1
                    v = None
                if x is not None:
                    pts[m][0].append(max(1, x))
                    pts[m][1].append(v)
        for m, (xs, ys) in pts.items():
            out[m].append((r, xs, ys))
    return out, nonfinite


def _metric_panels(gid: str, ser: dict, nonfinite: dict, k: int) -> tuple[list, list]:
    panels, rows = [], []
    for m in sorted(ser)[:k]:
        s = []
        for r, xs, ys in ser[m]:
            col, dash = family_style(family(r))
            s.append(Series("line", run_label(r), xs, ys, color=col, dash=dash, width=1.2, hover=[r.run_id] * len(xs)))
            rows += [{"figure": gid, "run_id": r.run_id, "metric": m, "transitions": x, "value": y}
                     for x, y in zip(xs, ys)]
        t = m + (f" ({nonfinite[m]} non-finite values recorded, shown as gaps)" if nonfinite.get(m) else "")
        panels.append(Panel(t, "agent-environment transitions (log)", m, s, xlog=True))
    return panels, rows


def s02(D: ObservatoryData) -> FigureSpec:
    gid, (fn, title) = "S02", SUPPLEMENTARY["S02"]
    runs = [r for r in D.runs if r.header is not None]
    ser, nf = _metric_series(runs, LOSS_RE)
    if not ser:
        return FigureSpec(gid, fn, title, STATUS_NOT_MEASURED, [Panel(
            "Loss components", status=STATUS_NOT_MEASURED,
            message="No progress record carries a loss-like training metric (names matching loss, entropy, kl, "
                    "clip_frac, explained_var).")], empty_caption("no training metrics recorded"))
    panels, rows = _metric_panels(gid, ser, nf, 6)
    used = sorted({r.run_id for m in ser for r, _, _ in ser[m]})
    notes = []
    if len(ser) > 6:
        notes.append(f"{len(ser)} loss-like metrics recorded; the first 6 by name are drawn, all are in metrics.json "
                     "and benchmark_curves.csv: " + ", ".join(sorted(ser)))
    return FigureSpec(gid, fn, title, STATUS_MEASURED, panels,
                      caption_for([r for r in runs if r.run_id in used], "none (values as recorded by the learner; "
                                  "each learner defines its own loss terms, so compare within an architecture)"),
                      rows=rows, notes=notes + ["Metrics are the learner's own training statistics from its progress "
                                                "records; the Observatory does not recompute or smooth them."])


def _param_count(r):
    for c in reversed(r.by_type("checkpoint")):
        if _num(c.get("parameter_count")):
            return int(c["parameter_count"]), "checkpoint"
    pc = r.header["architecture"].get("parameter_count")
    return (int(pc), "run_start") if _num(pc) else (None, None)


def s03(D: ObservatoryData) -> FigureSpec:
    gid, (fn, title) = "S03", SUPPLEMENTARY["S03"]
    runs = [r for r in D.runs if r.header is not None]
    ser, nf = _metric_series(runs, UPDATE_RE)
    panels, rows = _metric_panels(gid, ser, nf, 3)
    if not panels:
        panels.append(Panel("Parameter-update magnitudes", status=STATUS_NOT_MEASURED,
                            message="No learner recorded an update, gradient or parameter norm in its progress records "
                                    "(names like update_norm, grad_norm, param_norm). Not estimated."))
    sz = []
    for r in runs:
        ck = [(c["counters"].get("agent_environment_transitions"), c.get("parameter_count"))
              for c in r.by_type("checkpoint") if _num(c.get("parameter_count"))]
        col, dash = family_style(family(r))
        if ck:
            sz.append(Series("step", run_label(r), [max(1, x or 1) for x, _ in ck], [y for _, y in ck], color=col,
                             dash=dash, hover=[f"{r.run_id}: checkpoint parameter_count"] * len(ck)))
        else:
            n, src = _param_count(r)
            T = final_transitions(r)
            if n is not None:
                sz.append(Series("step", run_label(r), [1, max(1, T or 1)], [n, n], color=col, dash=dash,
                                 hover=[f"{r.run_id}: declared at run_start"] * 2))
        rows += [{"figure": gid, "run_id": r.run_id, "parameter_count": _param_count(r)[0],
                  "source": _param_count(r)[1]}]
    if sz:
        panels.append(Panel("Model size (parameter count)", "agent-environment transitions (log)", "parameters", sz,
                            xlog=True))
    else:
        panels.append(Panel("Model size", status=STATUS_NOT_MEASURED,
                            message="No checkpoint or run_start record carries a parameter count."))
    measured = any(not p.empty for p in panels)
    if not runs:
        return FigureSpec(gid, fn, title, STATUS_NOT_MEASURED, panels, empty_caption("no run records"))
    return FigureSpec(gid, fn, title, STATUS_MEASURED if measured else STATUS_NOT_MEASURED, panels,
                      caption_for(runs, "none (values as recorded)"), rows=rows,
                      notes=["A parameter count 'declared at run_start' is constant by construction; growth is shown "
                             "only when checkpoints record parameter_count."])


# ------------------------------------------------------------------------------------------------ S04
def pareto_mask(xs: list, ys: list, maximise_y: bool) -> list:
    """True for points not dominated (lower or equal x and better or equal y, strictly better in one)."""
    out = []
    for i, (x, y) in enumerate(zip(xs, ys)):
        dom = False
        for j, (x2, y2) in enumerate(zip(xs, ys)):
            if i == j:
                continue
            better_y = y2 >= y if maximise_y else y2 <= y
            strict = x2 < x or (y2 > y if maximise_y else y2 < y)
            if x2 <= x and better_y and strict:
                dom = True
                break
        out.append(not dom)
    return out


def _at_transition(r, t, key):
    """`key` counter at the first checkpoint / run_end record with transitions >= t (checkpoint resolution)."""
    for rec in r.records:
        if rec["record_type"] in ("checkpoint", "run_end") and isinstance(rec.get("counters"), dict):
            n = rec["counters"].get("agent_environment_transitions")
            if n is not None and n >= t:
                return rec["counters"].get(key)
    return None


def _cpu_h_at_eval(r, e):
    n = e.get("at_agent_environment_transitions")
    v = _at_transition(r, n, "cpu_seconds") if n is not None else None
    return None if v is None else v / 3600.0


def s04(D: ObservatoryData) -> FigureSpec:
    gid, (fn, title) = "S04", SUPPLEMENTARY["S04"]
    panels, rows, allruns = [], [], []
    for exp, runs in facets(D)[-2:]:
        runs = [r for r in runs if not is_reference(r)]
        if not runs:
            continue
        allruns += runs
        dx = [r for r in runs if in_discovery_protocol(D, r)]
        ev_x, ev_y, ev_h, cz = [], [], [], []
        for r in dx:
            ev = dedup_events(verified_for(D, r))
            if ev:
                t = ev[0][0]
                c = _at_transition(r, t, "cpu_seconds")
                if c is not None:
                    ev_x.append(c / 3600.0)
                    ev_y.append(t)
                    ev_h.append(f"{r.run_id}: first verified discovery by {t:,} transitions (checkpoint resolution)")
            else:
                cz.append(r)
        if ev_x:
            mask = pareto_mask(ev_x, ev_y, maximise_y=False)
            fr = sorted((x, y) for x, y, m in zip(ev_x, ev_y, mask) if m)
            ser = [Series("scatter", "first verified discovery", ev_x, ev_y, color=SLOTS[0], hover=ev_h),
                   Series("line", "Pareto frontier (non-dominated points)", [x for x, _ in fr], [y for _, y in fr],
                          color="#191919", dash="dash", width=1)]
            cx = [(_at_transition(r, final_transitions(r) or 0, "cpu_seconds"), final_transitions(r)) for r in cz]
            cx = [(c / 3600.0, t) for c, t in cx if c is not None and t is not None]
            if cx:
                ser.append(Series("scatter", "censored (no verified discovery by here)", [c for c, _ in cx],
                                  [t for _, t in cx], color="#9c9c9c"))
            panels.append(Panel(f"{exp}: cost of the first verified discovery", "CPU-hours", "transitions", ser))
            rows += [{"figure": gid, "experiment": exp, "kind": "first_discovery", "cpu_h": x, "transitions": y,
                      "pareto": m} for x, y, m in zip(ev_x, ev_y, mask)]
        elif dx:
            done = ", ".join(f"{run_label(r)}: {final_transitions(r) or 0:,}" for r in cz[:8])
            panels.append(Panel(f"{exp}: cost of the first verified discovery", status=STATUS_ZERO,
                                message=f"0 verified discoveries, so every run is right-censored and no frontier "
                                        f"exists. Censored at: {done}."))
        else:
            panels.append(Panel(f"{exp}: cost of the first verified discovery", status=STATUS_NOT_MEASURED,
                                message=NO_DX_RUNS))
        fin = [(r, _final_competence(r)) for r in runs]
        fin = [(r, e) for r, e in fin if e is not None]
        for m in primary_metrics([e for _, e in fin], 1):
            for xname, xget in (("CPU-hours", lambda r, e: _cpu_h_at_eval(r, e)),
                                ("agent-environment transitions",
                                 lambda r, e: e.get("at_agent_environment_transitions"))):
                pts = [(xget(r, e), e["metrics"].get(m), r) for r, e in fin]
                pts = [(x, y, r) for x, y, r in pts if x is not None and _num(y)]
                if not pts:
                    panels.append(Panel(f"{exp}: final {m} vs {xname}", status=STATUS_NOT_MEASURED,
                                        message=f"No run has both {xname} and {m} at its last competence evaluation."))
                    continue
                mask = pareto_mask([x for x, _, _ in pts], [y for _, y, _ in pts], maximise_y=True)
                ser = []
                for r in sorted({r.run_id: r for _, _, r in pts}.values(), key=lambda q: q.run_id):
                    col, _ = family_style(family(r))
                    q = [(x, y) for x, y, rr in pts if rr is r]
                    ser.append(Series("scatter", run_label(r), [x for x, _ in q], [y for _, y in q], color=col,
                                      hover=[f"{r.run_id} ({arch_key(r)}) status {r.status}"] * len(q)))
                fr = sorted((x, y) for (x, y, _), mk in zip(pts, mask) if mk)
                ser.append(Series("line", "Pareto frontier (non-dominated points)", [x for x, _ in fr],
                                  [y for _, y in fr], color="#191919", dash="dash", width=1))
                panels.append(Panel(f"{exp}: final {m} vs {xname}", xname, m, ser,
                                    xlog=xname.startswith("agent")))
                rows += [{"figure": gid, "experiment": exp, "kind": f"final_{m}_vs_{xname}", "run_id": r.run_id,
                          "x": x, "y": y, "pareto": mk} for (x, y, r), mk in zip(pts, mask)]
    if not panels:
        return FigureSpec(gid, fn, title, STATUS_NOT_MEASURED, [Panel("Pareto", status=STATUS_NOT_MEASURED,
                                                                      message="No run has emitted a run record yet.")],
                          empty_caption("no run records"))
    measured = any(not p.empty for p in panels)
    return FigureSpec(gid, fn, title, STATUS_MEASURED if measured else STATUS_ZERO, panels,
                      caption_for(allruns, "none (per-run points; the frontier marks non-dominated points)",
                                  "IN PROGRESS runs are drawn at their latest evaluation"),
                      rows=rows, notes=["CPU-hours are read from the checkpoint record at (or first after) the "
                                        "evaluated transition count; discovery timing has checkpoint resolution."])


# ------------------------------------------------------------------------------------------------ S05
def s05(D: ObservatoryData) -> FigureSpec:
    gid, (fn, title) = "S05", SUPPLEMENTARY["S05"]
    runs = [r for r in D.runs if r.header is not None and not is_reference(r) and in_discovery_protocol(D, r)]
    if not runs:
        return FigureSpec(gid, fn, title, STATUS_ZERO, [Panel("Verified discoveries per million parameters",
                                                              status=STATUS_ZERO,
                                                              message=f"0 verified discoveries. {NO_DX_RUNS}")],
                          empty_caption("no D0-D5 experiment yet"))
    panels, rows, any_disc, missing, zero_params = [], [], False, [], []
    ids = {r.run_id for r in runs}
    for exp, rs in facets(D, lambda r: r.run_id in ids)[-MAX_FACETS:]:
        groups = defaultdict(list)
        for r in rs:
            groups[arch_key(r)].append(r)
        xs, ys, lo, hi, hov, sx, sy = [], [], [], [], [], [], []
        for k, g in sorted(groups.items()):
            vals = []
            for r in g:
                n, _ = _param_count(r)
                ev = dedup_events(verified_for(D, r))
                any_disc |= bool(ev)
                if n is None:
                    missing.append(r.run_id)
                    continue
                if n <= 0:
                    zero_params.append(r.run_id)
                    continue
                vals.append(len(ev) / (n / 1e6))
            if not vals:
                continue
            ci = seed_ci(vals, f"crucible6/observatory/S05/{exp}/{k}")
            xs.append(k)
            ys.append(ci["mean"])
            lo.append(ci["lo"])
            hi.append(ci["hi"])
            hov.append(f"{ci['n_seeds']} run(s); {ci['method']}")
            sx.append(k)
            sy.append(_param_count(g[0])[0])
            rows.append({"figure": gid, "experiment": exp, "architecture": k, "per_million_params": ci["mean"],
                         "lo": ci["lo"], "hi": ci["hi"], "n": ci["n_seeds"], "parameter_count": sy[-1]})
        if xs:
            panels.append(Panel(f"{exp}: unique verified discoveries per million parameters", "", "per 1M params",
                                [Series("bar", "discoveries / 1M params", xs, ys, lo, hi, color=SLOTS[0], hover=hov)],
                                categorical_x=True))
            panels.append(Panel(f"{exp}: parameter count", "", "parameters",
                                [Series("bar", "parameters", sx, sy, color="#9c9c9c")], categorical_x=True))
    if not panels:
        panels.append(Panel("Verified discoveries per million parameters", status=STATUS_NOT_MEASURED,
                            message="No discovery-protocol run records a parameter count."))
    notes = ["0 verified discoveries gives 0 per parameter; it is drawn as 0, not omitted."]
    if missing:
        notes.append(f"Parameter count NOT MEASURED for {len(missing)} run(s), excluded: {', '.join(missing[:10])}")
    if zero_params:
        notes.append(f"{len(zero_params)} run(s) have no learned parameters (parameter count 0, e.g. uniform random "
                     f"controls), so per-parameter efficiency is undefined for them: {', '.join(zero_params[:10])}")
    st = STATUS_MEASURED if any_disc else (STATUS_ZERO if any(not p.empty for p in panels) else STATUS_NOT_MEASURED)
    return FigureSpec(gid, fn, title, st, panels, caption_for(runs, "95% bootstrap over runs (learner seeds)"),
                      rows=rows, notes=notes)


BUILDERS = OrderedDict([("S01", s01), ("S02", s02), ("S03", s03), ("S04", s04), ("S05", s05)])


def build_supplementary(D: ObservatoryData) -> list:
    return [b(D) for b in BUILDERS.values()]


