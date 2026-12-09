"""G01-G15 (directive 26.2) as FigureSpecs built only from telemetry records, the WS-DX registries and the historical
import. No figure invents a value: absent data gives a NOT MEASURED / IN PROGRESS / ZERO panel with the reason.

Conventions used by the builders (the emitter side is documented in docs/OBSERVATORY.md):
* a run's architecture is run_start.architecture (family, name, version); its learner seed is run_start.learner_seed;
* comparisons are faceted by experiment_id, so incompatible experiments are never pooled in one panel;
* discovery timing is the experience at the first verified checkpoint (registry total_training_transitions, else the
  upper end of verification_interval); finer timing is never inferred;
* uncertainty: per-(seed, world) records -> the hierarchical seed x world bootstrap; per-seed values only -> a seed
  bootstrap, stated in the caption; a single seed -> no interval.
"""
from __future__ import annotations

import math
import re
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np

from ..telemetry.schema import REFERENCE_FAMILIES
from .dataset import VERIFIED_LEVELS, ObservatoryData
from .figspec import (SLOTS, STATUS_HISTORICAL, STATUS_IN_PROGRESS, STATUS_MEASURED, STATUS_NOT_MEASURED, STATUS_ZERO,
                      FigureSpec, Panel, Series, family_style)
from .stats import hierarchical_ci, kaplan_meier, seed_ci

FIGURES = OrderedDict([
    ("G01", ("discovery_vs_steps", "Cumulative verified discoveries vs real agent-environment transitions")),
    ("G02", ("discovery_probability", "Discovery probability vs experience (right-censored)")),
    ("G03", ("acquisition_cost", "Discovery acquisition cost across successive mechanism families")),
    ("G04", ("forward_transfer", "Forward-transfer efficiency (fresh / continual acquisition cost)")),
    ("G05", ("discovery_complexity", "Verified discovery dependency depth")),
    ("G06", ("retention_curves", "Retention and catastrophic forgetting")),
    ("G07", ("retention_heatmap", "Capability retention heatmap")),
    ("G08", ("discovery_vs_compute", "Verified discoveries vs computational expenditure")),
    ("G09", ("architecture_ablations", "Architecture and ablation comparison")),
    ("G10", ("learned_skills", "Learned skill repertoire")),
    ("G11", ("skill_hierarchy", "Learned skill hierarchy")),
    ("G12", ("causal_prediction", "Causal prediction and active experimentation")),
    ("G13", ("generalization", "Generalization: zero-shot and after controlled adaptation")),
    ("G14", ("failure_diagnostics", "Exploration and failure diagnostics")),
    ("G15", ("open_ended_progress", "Open-ended learning progress")),
])
MAX_FACETS = 4
NO_DX_RUNS = ("No run under the D0-D5 discovery protocol has reported yet (a run counts when its run_start declares "
              "discovery_protocol, or a WS-DX registry or discovery_ref record names it).")


# ------------------------------------------------------------------------------------------------ run helpers
def arch_key(run) -> str:
    a = run.header["architecture"]
    return f"{a['family']}:{a['name']}@{a['version']}"


def family(run) -> str:
    return run.header["architecture"]["family"]


def final_transitions(run):
    return run.latest_counters().get("agent_environment_transitions")


def first_transitions(run):
    """Experience at the run's first checkpoint (or first accounting record); None when not recorded."""
    for rec in run.records:
        if rec["record_type"] in ("checkpoint", "accounting") and isinstance(rec.get("counters"), dict):
            t = rec["counters"].get("agent_environment_transitions")
            if t:
                return t
    return None


def in_discovery_protocol(D: ObservatoryData, run) -> bool:
    """A run belongs in the discovery figures only when it is part of a D0-D5 discovery experiment: declared in its
    run_start, or named by a WS-DX registry record or one of its own discovery_ref records. Other runs (throughput,
    harness smoke tests, competence experiments) have no discovery measurement, so they are not drawn as zeros."""
    if run.header is None:
        return False
    if run.header.get("discovery_protocol") or run.by_type("discovery_ref"):
        return True
    return any(x.get("learner_id") == run.run_id for x in D.candidates.records + D.verified.records)


def is_reference(run) -> bool:
    return family(run) in REFERENCE_FAMILIES


def discovery_time(rec: dict):
    """Experience at the first verified checkpoint: total_training_transitions, else the upper end of the
    verification interval ([lo, hi] or WS-DX's {after_transitions, by_transitions}); None when unknown."""
    t = rec.get("total_training_transitions")
    vi = rec.get("verification_interval")
    if t is None and isinstance(vi, (list, tuple)) and vi:
        t = vi[-1]
    if t is None and isinstance(vi, dict):
        t = vi.get("by_transitions")
    return t


def verified_for(D: ObservatoryData, run) -> list:
    """Verified D1-D5 registry records of this run, plus verified discovery_ref records of its telemetry that the
    registry does not hold (both are WS-DX outputs; the registry record wins)."""
    reg = [r for r in D.verified_discoveries if r.get("learner_id") == run.run_id]
    have = {r["discovery_id"] for r in reg}
    for r in run.by_type("discovery_ref"):
        if r["store"] == "verified" and r["verification_status"] == "verified" and r["level"] in VERIFIED_LEVELS \
                and r["discovery_id"] not in have:
            vi = r.get("verification_interval")
            reg.append({"discovery_id": r["discovery_id"], "discovery_level": r["level"],
                        "mechanism_fingerprint": r.get("mechanism_fingerprint"), "learner_id": run.run_id,
                        "verification_interval": vi, "total_training_transitions": vi[-1] if vi else None,
                        "parent_discovery_ids": r.get("parent_discovery_ids", []), "_from": "telemetry"})
    return reg


def dedup_events(recs: list, level: str | None = None) -> list:
    """[(t, fingerprint)] of the first verification of each distinct mechanism (by fingerprint; a record without one
    counts by its discovery_id); with `level`, only verifications at that level."""
    first = {}
    for r in recs:
        if level is not None and r.get("discovery_level") != level:
            continue
        t = discovery_time(r)
        if t is None:
            continue
        key = r.get("mechanism_fingerprint") or r["discovery_id"]
        if key not in first or t < first[key]:
            first[key] = t
    return sorted((t, k) for k, t in first.items())


def _n(v) -> str:
    return "NOT MEASURED" if v is None else f"{int(v):,}"


def budget_status(runs: list) -> dict:
    """{arch_key: text}: planned budget(s), the transitions actually completed (min-max over runs) and run status
    counts, so an incomplete comparison shows the completed budget and status (directive section 20)."""
    planned, done, status = defaultdict(set), defaultdict(list), defaultdict(lambda: defaultdict(int))
    for r in runs:
        k = arch_key(r)
        planned[k].add((r.header.get("budget") or {}).get("agent_environment_transitions"))
        done[k].append(final_transitions(r))
        status[k][r.status] += 1
    out = {}
    for k in sorted(planned):
        pl = sorted(x for x in planned[k] if isinstance(x, int))
        pt = ("planned " + "/".join(f"{x:,}" for x in pl)) if pl else "planned budget NOT RECORDED"
        d = [x for x in done[k] if x is not None]
        dt = (f"completed {min(d):,}" + (f"-{max(d):,}" if max(d) != min(d) else "")) if d else \
            "completed NOT MEASURED"
        st = ", ".join(f"{n} {s}" for s, n in sorted(status[k].items()))
        out[k] = f"{k}: {pt}; {dt} transitions ({st})"
    return out


def caption_for(runs: list, intervals: str, extra_censoring: str = "") -> dict:
    by_arch = defaultdict(set)
    evals, conds, phases = set(), set(), set()
    status = defaultdict(int)
    for r in runs:
        k = arch_key(r)
        by_arch[k].add(r.header.get("learner_seed"))
        conds.add(r.header["condition"])
        phases.add(r.header["phase"])
        status[r.status] += 1
        for e in r.by_type("evaluation"):
            ed = e["evaluation_distribution"]
            nw = ed.get("n_worlds")
            evals.add(f"{ed['family']}/{ed['split']} ({'n_worlds NOT RECORDED' if nw is None else f'{nw} worlds'})")
    cens = ", ".join(f"{n} {s}" for s, n in sorted(status.items()))
    return {"conditions": ", ".join(sorted(conds)) or None,
            "architectures": ", ".join(sorted(by_arch)) or None,
            "seeds": ", ".join(f"{k}: {len(v)} seed(s)" for k, v in sorted(by_arch.items())) or None,
            "budgets": "; ".join(budget_status(runs).values()) or None,
            "evaluation": "; ".join(sorted(evals)) or None,
            "intervals": intervals, "censoring": (cens + (f"; {extra_censoring}" if extra_censoring else "")) or None,
            "phase": ", ".join(sorted(phases)) or None}


def empty_caption(reason: str) -> dict:
    return {"conditions": None, "architectures": None, "seeds": None, "budgets": None, "evaluation": None,
            "intervals": None, "censoring": None, "phase": reason}


def facets(D: ObservatoryData, need=None) -> list:
    """[(experiment_id, runs)] for experiments with runs satisfying `need`, latest first, at most MAX_FACETS."""
    out = []
    for exp in D.experiments:
        rs = [r for r in D.runs_for(exp) if r.header is not None and (need is None or need(r))]
        if rs:
            out.append((exp, rs))
    return out[-MAX_FACETS:]


def adapter_tag(r) -> str:
    """' (CAM adapter 5.0, C6-CAM-1)' etc. for a CAM run whose records name its adapter version; '' otherwise."""
    if r.header is None or r.header["architecture"]["family"] != "cam":
        return ""
    from .phase2 import cam_identity
    c = cam_identity(r) or {}
    v = c.get("version")
    if v is None:
        return ""
    d = re.match(r"\s*(C6-[A-Z]+-\d+)", str(c.get("defect") or ""))
    return f" (CAM adapter {v}" + (f", defect {d.group(1)}" if v == "5.0" and d else "") + ")"


def run_label(r) -> str:
    return f"{r.header['condition']}{adapter_tag(r)} s{r.header.get('learner_seed')}"


def _hist(D: ObservatoryData, hid: str):
    for h in D.historical:
        if h.get("id") == hid and "error" not in h:
            return h
    return None


def _hist_caption(h: dict, conds: str, intervals: str) -> dict:
    seeds = ", ".join(f"{a}: {v['n_seeds']}" for a, v in h.get("arms", {}).items()) or None
    return {"conditions": conds, "architectures": h.get("architecture"),
            "seeds": (f"learner seeds per arm: {seeds}" if seeds else None),
            "budgets": h.get("budget"), "evaluation": h.get("evaluation_distribution"), "intervals": intervals,
            "censoring": "none recorded (every agent-episode recorded; validity checks clean)"
            if h.get("category") in ("intake_competence", "transfer") else None,
            "phase": f"HISTORICAL; originally {h.get('original_phase')}; {h.get('experiment_id')}"}


HIER = "95% hierarchical bootstrap over learner seeds x evaluation worlds (evalx.l1a2 streams), recomputed from the " \
       "committed per-(seed, world) arrays"


def _arm_series(h: dict, arms: list, name: str, color: str) -> Series:
    xs, ys, lo, hi, hov = [], [], [], [], []
    for a in arms:
        v = h["arms"].get(a)
        if v is None:
            continue
        xs.append(a)
        ys.append(v["mean"])
        lo.append(v["lo"] if v["n_seeds"] > 1 or a == "wait_only" else None)
        hi.append(v["hi"] if v["n_seeds"] > 1 or a == "wait_only" else None)
        hov.append(f"{v['description']}<br>mean {v['mean']:.2f} [{v['lo']:.2f}, {v['hi']:.2f}]; "
                   f"{v['n_seeds']} seed(s) x {v['n_worlds']} worlds")
    return Series("bar", name, xs, ys, lo, hi, color=color, hover=hov)


# ------------------------------------------------------------------------------------------------ G01
def g01(D: ObservatoryData) -> FigureSpec:
    gid, (fn, title) = "G01", FIGURES["G01"]
    fs = facets(D, lambda r: not is_reference(r) and in_discovery_protocol(D, r))
    nver = len(D.verified_discoveries)
    if not fs:
        reg = ("the verified registry holds 0 verified D1-D5 records" if D.verified.present
               else "no WS-DX verified registry exists yet")
        msg = f"0 verified discoveries. {NO_DX_RUNS} Registry: {reg}."
        return FigureSpec(gid, fn, title, STATUS_ZERO, [Panel("All experiments", "agent-environment transitions",
                                                              "unique verified discoveries", status=STATUS_ZERO,
                                                              message=msg)],
                          empty_caption("no D0-D5 experiment yet"), rows=[{"figure": gid, "verified": 0}])
    panels, rows, allruns, any_disc = [], [], [], False
    for exp, runs in fs:
        allruns += runs
        series = []
        by_arch = defaultdict(list)
        for r in runs:
            ev = dedup_events(verified_for(D, r))
            T = final_transitions(r)
            x0 = first_transitions(r) or (ev[0][0] if ev else T) or 1
            xs, ys = [max(1, min(x0, ev[0][0]) if ev else x0)], [0]
            for i, (t, _) in enumerate(ev, 1):
                xs.append(max(1, t))
                ys.append(i)
            if T:
                xs.append(max(T, xs[-1]))
                ys.append(ys[-1])
            any_disc |= bool(ev)
            col, dash = family_style(family(r))
            series.append(Series("step", run_label(r), xs, ys, color=col, dash=dash, width=1, opacity=0.35,
                                 show_legend=False, hover=[f"{r.run_id}"] * len(xs)))
            by_arch[arch_key(r)].append((ev, T, r))
            rows += [{"figure": gid, "experiment": exp, "run_id": r.run_id, "transitions": t, "cumulative": i}
                     for i, (t, _) in enumerate(ev, 1)]
        for k, lst in sorted(by_arch.items()):
            tmax = max([T for _, T, _ in lst if T] or [1])
            tmin = max(1, min([first_transitions(r) or tmax for _, _, r in lst] + [t for ev, _, _ in lst for t, _ in ev]))
            grid = sorted(set([tmin] + [t for ev, _, _ in lst for t, _ in ev] + [tmax]))
            ys, lo, hi = [], [], []
            for g in grid:
                vals = [sum(1 for t, _ in ev if t <= g) if (T or 0) >= g else None for ev, T, _ in lst]
                ci = seed_ci(vals, f"crucible6/observatory/G01/{exp}/{k}/{g}")
                ys.append(ci["mean"])
                lo.append(ci["lo"])
                hi.append(ci["hi"])
            col, dash = family_style(lst[0][2].header["architecture"]["family"])
            series.append(Series("step", f"{k} mean ({len(lst)} seeds)", grid, ys, lo, hi, color=col, dash=dash))
        panels.append(Panel(f"{exp}", "real agent-environment transitions (log)", "unique verified discoveries",
                            series, xlog=True, status=STATUS_MEASURED))
    lv_x, lv = [], defaultdict(list)
    for lvl in VERIFIED_LEVELS:
        lv_x.append(lvl)
        for exp, runs in fs:
            for r in runs:
                lv[arch_key(r)].append((lvl, len(dedup_events(verified_for(D, r), lvl))))
    lev_series = []
    for i, (k, pairs) in enumerate(sorted(lv.items())):
        tot = defaultdict(int)
        for lvl, n in pairs:
            tot[lvl] += n
        lev_series.append(Series("bar", k, lv_x, [tot[x] for x in lv_x], color=family_style(k.split(":")[0])[0]))
    panels.append(Panel("By level (unique mechanisms first verified at each level, all facets)", "level",
                        "count", lev_series, categorical_x=True))
    status = STATUS_MEASURED if any_disc else STATUS_ZERO
    cap = caption_for(allruns, "per-architecture mean over learner seeds; 95% bootstrap over seeds (discovery counts "
                      "are per learner)", "curves end at each run's last recorded transition count")
    return FigureSpec(gid, fn, title, status, panels, cap, rows=rows,
                      notes=[f"{nver} verified discoveries in the WS-DX registry; aggregate counts deduplicate by "
                             "mechanism fingerprint, so a mechanism progressing through levels counts once."])


# ------------------------------------------------------------------------------------------------ G02
def g02(D: ObservatoryData) -> FigureSpec:
    gid, (fn, title) = "G02", FIGURES["G02"]
    fs = facets(D, lambda r: not is_reference(r) and in_discovery_protocol(D, r))
    if not fs:
        return FigureSpec(gid, fn, title, STATUS_NOT_MEASURED, [Panel("All experiments", status=STATUS_NOT_MEASURED,
                                                                      message=NO_DX_RUNS)],
                          empty_caption("no D0-D5 experiment yet"))
    panels, rows, allruns, n_inprog = [], [], [], 0
    for exp, runs in fs:
        allruns += runs
        by_arch = defaultdict(list)
        for r in runs:
            ev = dedup_events(verified_for(D, r))
            if ev:
                by_arch[arch_key(r)].append((ev[0][0], True, r))
            else:
                T = final_transitions(r)
                if T is None:
                    continue
                n_inprog += r.end is None
                by_arch[arch_key(r)].append((T, False, r))
        series = []
        for k, lst in sorted(by_arch.items()):
            km = kaplan_meier([t for t, _, _ in lst], [o for _, o, _ in lst])
            col, dash = family_style(lst[0][2].header["architecture"]["family"])
            times = [t for t, _, _ in lst]
            x0 = max(1, min([first_transitions(r) or min(times) for _, _, r in lst] + times))
            xs = [x0] + [max(1, t) for t in km["t"][1:]] + [max(times)]
            F, lo, hi = km["F"] + [km["F"][-1]], km["lo"] + [km["lo"][-1]], km["hi"] + [km["hi"][-1]]
            series.append(Series("step", f"{k} ({km['events']}/{km['n']} seeds; censored {km['n'] - km['events']})",
                                 xs, F, lo, hi, color=col, dash=dash))
            if km["censored_at"]:
                F_at = [km["F"][max(i for i, t in enumerate(km["t"]) if t <= c)] for c in km["censored_at"]]
                series.append(Series("scatter", f"{k} censored", [max(1, c) for c in km["censored_at"]], F_at,
                                     color=col, show_legend=False, hover=["right-censored"] * len(F_at)))
            rows += [{"figure": gid, "experiment": exp, "architecture": k, "t": t, "F": f, "lo": lo, "hi": hi}
                     for t, f, lo, hi in zip(km["t"], km["F"], km["lo"], km["hi"])]
        panels.append(Panel(exp, "real agent-environment transitions (log)", "P(first verified discovery by x)",
                            series, xlog=True, ylim=(0, 1.02)))
    cap = caption_for(allruns, "Kaplan-Meier with Greenwood 95% bands (log-log); one time-to-event per learner seed",
                      f"runs without a verified discovery are right-censored at their last transition count "
                      f"({n_inprog} still IN PROGRESS)")
    return FigureSpec(gid, fn, title, STATUS_MEASURED, panels, cap, rows=rows)


# ------------------------------------------------------------------------------------------------ G03 / G04
def _transfer_evals(D: ObservatoryData):
    out = []
    for r in D.runs:
        for e in r.by_type("evaluation"):
            if e["kind"] == "transfer" and "acquisition_transitions" in e["metrics"]:
                out.append((r, e))
    return out


def g03(D: ObservatoryData) -> FigureSpec:
    gid, (fn, title) = "G03", FIGURES["G03"]
    te = _transfer_evals(D)
    if not te:
        return FigureSpec(gid, fn, title, STATUS_NOT_MEASURED, [Panel(
            "Continual vs fresh learners", status=STATUS_NOT_MEASURED,
            message="No continual-learning stream has reported acquisition costs (evaluation kind 'transfer' with "
                    "metric acquisition_transitions). See G04 for the HISTORICAL L4-T transfer result.")],
            empty_caption("no continual-learning experiment yet"))
    caps = []
    groups = defaultdict(lambda: defaultdict(list))
    for r, e in te:
        cap_id = e.get("capability_id") or "?"
        if cap_id not in caps:
            caps.append(cap_id)
        groups[f"{arch_key(r)} [{e.get('condition') or r.header['condition']}]"][cap_id].append(
            (e["metrics"]["acquisition_transitions"], bool(e["metrics"].get("censored"))))
    series, rows = [], []
    for i, (k, d) in enumerate(sorted(groups.items())):
        xs, ys, lo, hi, hov = [], [], [], [], []
        for c in caps:
            vals = [v for v, _ in d.get(c, [])]
            if not vals:
                continue
            ci = seed_ci(vals, f"crucible6/observatory/G03/{k}/{c}")
            nc = sum(1 for _, cz in d[c] if cz)
            xs.append(c)
            ys.append(ci["mean"])
            lo.append(ci["lo"])
            hi.append(ci["hi"])
            hov.append(f"{ci['n_seeds']} seeds; {nc} censored (value = censoring budget, a lower bound)")
            rows.append({"figure": gid, "group": k, "capability": c, "mean": ci["mean"], "lo": ci["lo"],
                         "hi": ci["hi"], "n": ci["n_seeds"], "censored": nc})
        series.append(Series("line", k, xs, ys, lo, hi, color=SLOTS[i % len(SLOTS)], hover=hov))
    cap = caption_for(list({r.run_id: r for r, _ in te}.values()), "95% bootstrap over learner seeds",
                      "censored acquisitions are plotted at their censoring budget (lower bounds)")
    return FigureSpec(gid, fn, title, STATUS_MEASURED, [Panel("Acquisition cost per phase", "mechanism family / phase",
                                                              "additional transitions to acquire", series,
                                                              categorical_x=True)], cap, rows=rows)


def _transfer_summaries(D: ObservatoryData):
    """WS-CL analysis summaries (continual.analysis): kind 'transfer' evaluations carrying the censoring-aware
    forward-transfer estimate (flattened metrics 'forward_transfer.*'); never acquisition units."""
    out = []
    for r in D.runs:
        for e in r.by_type("evaluation"):
            if e["kind"] == "transfer" and ("forward_transfer.group_by" in e["metrics"]
                                            or "forward_transfer.estimable" in e["metrics"]):
                out.append((r, e))
    return out


def _g04_summary_panels(ts: list) -> tuple[list, list]:
    """Panels from WS-CL summaries: per grouping (capability, position) and per quantity (incremental, lifetime),
    one series per condition against the fresh reference; bootstrap CI95 where the design allows one. Not-estimable
    groups (everything censored) are listed in the rows and hover text, never plotted as a ratio."""
    panels, rows = [], []
    for group, xlabel in (("capability", "capability"), ("position", "position in the stream (prior capabilities + 1)")):
        sel = [(r, e) for r, e in ts if (e["metrics"].get("forward_transfer.group_by") or "capability") == group]
        if not sel:
            continue
        for qty, ci_key, ylabel in (("estimate", "ci95", "fresh / condition (restricted-mean cost)"),
                                    ("lifetime", "ci95_lifetime", "fresh / (prior + condition) cost")):
            by = defaultdict(list)
            for r, e in sel:
                by[e.get("condition") or r.header["condition"]].append(e)
            series, reasons = [], set()
            for i, (cond, es) in enumerate(sorted(by.items())):
                xs, ys, lo, hi, hov = [], [], [], [], []
                for e in es:
                    m = e["metrics"]
                    x = e.get("capability_id") or "?"
                    est = m.get(f"forward_transfer.{qty}")
                    ci = m.get(f"forward_transfer.{ci_key}")
                    rows.append({"figure": "G04", "group_by": group, "x": x, "condition": cond, "quantity": qty,
                                 "estimate": est, "ci95": ci, "estimable": m.get("forward_transfer.estimable"),
                                 "zero_shot_share": m.get("forward_transfer.zero_shot_share"),
                                 "censored_share": m.get("forward_transfer.censored_share"),
                                 "note": m.get("forward_transfer.reason") or m.get("forward_transfer.interval_note")})
                    if not m.get("forward_transfer.estimable") or est is None:
                        if m.get("forward_transfer.reason"):
                            reasons.add(str(m.get("forward_transfer.reason")))
                        continue
                    xs.append(x)
                    ys.append(float(est))
                    lo.append(None if not ci else float(ci[0]))
                    hi.append(None if not ci else float(ci[1]))
                    hov.append(f"zero-shot share {m.get('forward_transfer.zero_shot_share')}, censored share "
                               f"{m.get('forward_transfer.censored_share')}; bounds {m.get('forward_transfer.bounds')}"
                               + ("" if ci else f"; no interval: {m.get('forward_transfer.interval_note')}"))
                if xs:
                    has_ci = all(v is not None for v in lo)
                    series.append(Series("scatter", cond, xs, ys, lo if has_ci else None, hi if has_ci else None,
                                         color=SLOTS[i % len(SLOTS)], hover=hov))
            if series:
                panels.append(Panel(f"Forward transfer ({qty}) by {group}", xlabel, ylabel, series,
                                    categorical_x=True, hline=1.0, hline_label="1x"))
            else:
                panels.append(Panel(f"Forward transfer ({qty}) by {group}", status=STATUS_NOT_MEASURED,
                                    message="Not estimable (a ratio of 1 would carry no information). Recorded "
                                            "reason(s): " + ("; ".join(sorted(reasons)) or
                                                              "every unit of both conditions is censored")))
    return panels, rows


def g04(D: ObservatoryData) -> FigureSpec:
    gid, (fn, title) = "G04", FIGURES["G04"]
    panels, rows, status, cap = [], [], STATUS_NOT_MEASURED, empty_caption("no continual-learning experiment yet")
    te = _transfer_evals(D)
    ts = _transfer_summaries(D)
    if ts:
        panels, rows = _g04_summary_panels(ts)
        status = STATUS_MEASURED
        cap = caption_for(list({r.run_id: r for r, _ in te}.values()) or list({r.run_id: r for r, _ in ts}.values()),
                          "crossed two-way cluster bootstrap (world-set replicates shared across conditions, seeds "
                          "per condition), 95% percentile; none with fewer than 2 replicates or seeds",
                          "censoring-aware: ratio of restricted mean acquisition costs over the phase budget, "
                          "zero-shot charged the checkpoint resolution r0 (bounded in [r0/tau, tau/r0]); not "
                          "estimable when every unit is censored")
    elif te:
        by_cond = defaultdict(lambda: defaultdict(list))
        for r, e in te:
            cond = (e.get("condition") or r.header["condition"]).lower()
            by_cond[cond][e.get("capability_id") or "?"].append(
                (e["metrics"]["acquisition_transitions"], bool(e["metrics"].get("censored"))))
        fresh = by_cond.pop("fresh", {})
        series, skipped = [], []
        for i, (cond, d) in enumerate(sorted(by_cond.items())):
            xs, ys = [], []
            for c, vals in d.items():
                fv = fresh.get(c) or []
                if not fv or not vals:
                    continue
                if all(z for _, z in vals) and all(z for _, z in fv):
                    skipped.append(f"{cond} / {c}")             # both censored: the ratio carries no information
                    continue
                if np.mean([v for v, _ in vals]) > 0:
                    xs.append(c)
                    ys.append(float(np.mean([v for v, _ in fv]) / np.mean([v for v, _ in vals])))
                    rows.append({"figure": gid, "condition": cond, "capability": c, "ratio": ys[-1]})
            if xs:
                series.append(Series("line", f"fresh / {cond}", xs, ys, color=SLOTS[i % len(SLOTS)]))
        if series:
            panels.append(Panel("Fresh / continual acquisition cost (ratio of means)", "mechanism family / phase",
                                "ratio", series, categorical_x=True, hline=1.0, hline_label="1x"))
            status = STATUS_MEASURED
        if skipped or not series:
            panels.append(Panel("Forward transfer: not estimable", status=STATUS_NOT_MEASURED,
                                message=("Acquisition censored in both the fresh and the compared condition, so the "
                                         "ratio is 1 by construction and carries no information: "
                                         + ", ".join(skipped)) if skipped else
                                "No fresh-learner reference for the recorded acquisition costs."))
        cap = caption_for(list({r.run_id: r for r, _ in te}.values()), "ratio of seed means (no interval yet)",
                          "cells censored in both conditions are not estimated")
    else:
        panels.append(Panel("Discovery-protocol continual learners", status=STATUS_NOT_MEASURED,
                            message="No continual-learning stream has reported acquisition costs yet."))
    h = _hist(D, "L4-T")
    if h is not None:
        rep = h["reported"]
        fs = (rep.get("few_shot_steps_to_threshold") or {})
        steps = fs.get("agent_steps", {})
        thr = fs.get("threshold")
        ser = [
            Series("scatter", "PT-FT: target steps to threshold (level 1)", ["PT-FT incremental"], [steps.get("ptft")],
                   color=SLOTS[1], hover=["first evaluation point reaching the threshold: 0 = zero-shot already "
                                          "above it (registered few-shot rule; points 0, 2.62M, 5.24M)"]),
            Series("scatter", "PT-FT lifetime: level-0 source + target", ["PT-FT lifetime"],
                   [50135040 + (steps.get("ptft") or 0)], color=SLOTS[1], dash="dash",
                   hover=["50,135,040 source agent-steps on level 0 + target steps"]),
            Series("scatter", "SCRATCH: not reached by 5.24M (censored)", ["SCRATCH (fresh, 5.24M budget)"],
                   [5242880], color="#7a7a7a", hover=["right-censored: threshold not reached at 5,242,880 (lower "
                                                      "bound)"]),
            Series("scatter", "L1REF fresh: crossing in (5.24M, 50.1M]", ["L1REF (fresh, 50.1M budget)"], [50135040],
                   lo=[5242880], hi=[50135040], color=SLOTS[2],
                   hover=["L1REF mean -0.04 at 5.24M and 46.3 at 50.1M (seeds 20, 21): first crossing lies in "
                          "this interval; checkpoint resolution only"]),
        ]
        panels.append(Panel(f"HISTORICAL L4-T: agent-steps to reach ep_net_chem {thr} on level 1", "",
                            "agent-steps", ser, categorical_x=True, status=STATUS_HISTORICAL))
        rows.append({"figure": gid, "historical": "L4-T", "threshold": thr, "few_shot_agent_steps": steps,
                     "l1ref": rep.get("l1ref")})
        if status == STATUS_NOT_MEASURED:
            status = STATUS_HISTORICAL
            cap = _hist_caption(h, "PT-FT vs SCRATCH vs L1REF (fresh level-1 training)",
                                "checkpoint-resolution intervals (evaluation points only); no bootstrap")
    return FigureSpec(gid, fn, title, status, panels, cap, rows=rows,
                      notes=["The incremental ratio fresh/continual is unbounded when the continual learner is "
                             "already above threshold at zero target steps; lifetime expenditure is shown beside "
                             "it as required."] if h else [])


# ------------------------------------------------------------------------------------------------ G05
def depth_of(recs: list) -> dict:
    byid = {r["discovery_id"]: r for r in recs}
    memo = {}

    def d(i, seen=()):
        if i in memo:
            return memo[i]
        if i in seen or i not in byid:
            return 0
        ps = byid[i].get("parent_discovery_ids") or []
        memo[i] = 1 + max([d(p, seen + (i,)) for p in ps] or [0])
        return memo[i]
    return {i: d(i) for i in byid}


def g05(D: ObservatoryData) -> FigureSpec:
    gid, (fn, title) = "G05", FIGURES["G05"]
    recs = []
    for r in D.runs:
        recs += [(r, x) for x in verified_for(D, r)]
    if not recs:
        st = STATUS_ZERO
        msg = "0 verified discoveries, so no dependency depth. " + (NO_DX_RUNS if not D.runs else "")
        return FigureSpec(gid, fn, title, st, [Panel("Dependency depth", status=st, message=msg)],
                          empty_caption("no verified discoveries"),
                          rows=[{"figure": gid, "verified": 0, "compositional_D4": 0, "generative_D5": 0}])
    depth = depth_of([x for _, x in recs])
    by_arch = defaultdict(lambda: ([], [], []))
    for r, x in recs:
        t = discovery_time(x)
        if t is None:
            continue
        xs, ys, hv = by_arch[arch_key(r)]
        xs.append(t)
        ys.append(depth[x["discovery_id"]])
        hv.append(f"{x['discovery_id']} ({x.get('discovery_level')}); parents {x.get('parent_discovery_ids') or []}")
    series = []
    for k, (xs, ys, hv) in sorted(by_arch.items()):
        col, _ = family_style(k.split(":")[0])
        series.append(Series("scatter", k, xs, ys, color=col, hover=hv))
    counts = {"D4": sum(1 for _, x in recs if x.get("discovery_level") == "D4"),
              "D5": sum(1 for _, x in recs if x.get("discovery_level") == "D5")}
    rows = [{"figure": gid, "discovery_id": x["discovery_id"], "depth": depth[x["discovery_id"]],
             "transitions": discovery_time(x)} for _, x in recs]
    rows.append({"figure": gid, "compositional_D4": counts["D4"], "generative_D5": counts["D5"],
                 "cross_domain": "NOT MEASURED", "new_affordances": "NOT MEASURED"})
    cap = caption_for(list({r.run_id: r for r, _ in recs}.values()), "none (counts and depths per discovery)")
    return FigureSpec(gid, fn, title, STATUS_MEASURED, [Panel("Dependency depth of verified discoveries",
                                                              "real agent-environment transitions (log)",
                                                              "dependency depth", series, xlog=True)], cap, rows=rows,
                      notes=["Depth comes from the registry's parent_discovery_ids (empirical dependencies recorded "
                             "by WS-DX), never from chronological order."])


# ------------------------------------------------------------------------------------------------ G06 / G07
def _retention(D: ObservatoryData):
    out = defaultdict(list)                      # (run, capability) -> [(t, competence, acquired)]
    runs = {}
    for r in D.runs:
        for e in r.by_type("evaluation"):
            if e["kind"] == "retention" and e.get("capability_id") and "competence" in e["metrics"]:
                out[(r.run_id, e["capability_id"])].append((e.get("at_agent_environment_transitions"),
                                                            e["metrics"]["competence"],
                                                            e["metrics"].get("acquired")))
                runs[r.run_id] = r
    return out, runs


def g06(D: ObservatoryData) -> FigureSpec:
    gid, (fn, title) = "G06", FIGURES["G06"]
    ret, runs = _retention(D)
    if not ret:
        return FigureSpec(gid, fn, title, STATUS_NOT_MEASURED, [Panel(
            "Retention", status=STATUS_NOT_MEASURED,
            message="No retention evaluations (evaluation kind 'retention' with capability_id and metric competence) "
                    "have been recorded. No continual-learning experiment has run.")],
            empty_caption("no continual-learning experiment yet"))
    abs_s, rel_s, rows = [], [], []
    worst = {}
    for i, ((rid, cap_id), pts) in enumerate(sorted(ret.items())):
        pts = sorted((t, c, a) for t, c, a in pts if t is not None)
        r = runs[rid]
        col, dash = family_style(family(r))
        name = f"{run_label(r)} / {cap_id}"
        abs_s.append(Series("line", name, [t for t, _, _ in pts], [c for _, c, _ in pts], color=col, dash=dash,
                            width=1.2))
        acq = next((c for _, c, a in pts if a is not False and c is not None), None)
        if acq:
            rel = [None if c is None else c / acq for _, c, _ in pts]
            rel_s.append(Series("line", name, [t for t, _, _ in pts], rel, color=col, dash=dash, width=1.2))
            vals = [v for v in rel if v is not None]
            worst[name] = min(vals) if vals else None
            bwt = None if pts[-1][1] is None else pts[-1][1] - acq
            rows.append({"figure": gid, "run_id": rid, "capability": cap_id, "competence_at_acquisition": acq,
                         "final": pts[-1][1], "backward_transfer": bwt, "worst_relative": worst[name]})
    panels = [Panel("Absolute competence", "agent-environment transitions", "competence", abs_s),
              Panel("Relative retention (competence / at acquisition)", "agent-environment transitions", "ratio",
                    rel_s, hline=1.0) if rel_s else
              Panel("Relative retention (competence / at acquisition)", status=STATUS_NOT_MEASURED,
                    message="No capability was recorded as acquired (or its competence at acquisition is 0), so "
                            "relative retention is undefined; absolute competence is shown.")]
    cap = caption_for(list(runs.values()), "per-capability trajectories (no pooling); intervals NOT MEASURED until "
                      "several seeds per condition exist")
    return FigureSpec(gid, fn, title, STATUS_MEASURED, panels, cap, rows=rows)


def g07(D: ObservatoryData) -> FigureSpec:
    gid, (fn, title) = "G07", FIGURES["G07"]
    ret, runs = _retention(D)
    if not ret:
        return FigureSpec(gid, fn, title, STATUS_NOT_MEASURED, [Panel(
            "Capability x checkpoint", status=STATUS_NOT_MEASURED,
            message="No retention evaluations recorded; no verified capabilities to track.")],
            empty_caption("no continual-learning experiment yet"))
    panels, rows = [], []
    for rid in list(dict.fromkeys(k[0] for k in ret))[-MAX_FACETS:]:
        caps = sorted({c for (r_, c) in ret if r_ == rid})
        ts = sorted({t for (r_, c), pts in ret.items() if r_ == rid for t, _, _ in pts if t is not None})
        z, lab = [], []
        for c in caps:
            m = {t: (v, a) for t, v, a in ret[(rid, c)]}
            zr, lr = [], []
            for t in ts:
                if t not in m:
                    zr.append(None)
                    lr.append("n/a")
                elif m[t][1] is False:
                    zr.append(None)
                    lr.append("not acq.")
                else:
                    zr.append(m[t][0])
                    lr.append("" if m[t][0] is not None else "n/a")
                rows.append({"figure": gid, "run_id": rid, "capability": c, "transitions": t,
                             "competence": zr[-1], "label": lr[-1] or "measured"})
            z.append(zr)
            lab.append(lr)
        panels.append(Panel(f"{run_label(runs[rid])} ({rid})", "checkpoint (transitions)", "capability",
                            [Series("heatmap", "competence", [f"{t:,}" for t in ts], caps, z=z, zlabels=lab)]))
    cap = caption_for(list(runs.values()), "none (independently evaluated competence per cell)",
                      "'n/a' = measurement unavailable; 'not acq.' = capability not yet acquired; a low measured "
                      "value after acquisition = forgetting")
    return FigureSpec(gid, fn, title, STATUS_MEASURED, panels, cap, rows=rows)


# ------------------------------------------------------------------------------------------------ G08
RESOURCES = (("wall_clock_seconds", "wall-clock hours", 3600.0), ("cpu_seconds", "CPU-hours", 3600.0),
             ("gpu_seconds", "GPU-hours (not interchangeable with CPU-hours)", 3600.0),
             ("training_flops", "estimated training FLOPs", 1.0), ("peak_memory_bytes", "peak memory (GB)", 1e9))


def g08(D: ObservatoryData) -> FigureSpec:
    gid, (fn, title) = "G08", FIGURES["G08"]
    runs = [r for r in D.runs if not is_reference(r) and in_discovery_protocol(D, r)]
    if not runs:
        return FigureSpec(gid, fn, title, STATUS_ZERO, [Panel("Compute", status=STATUS_ZERO,
                                                              message=f"0 verified discoveries. {NO_DX_RUNS}")],
                          empty_caption("no D0-D5 experiment yet"))
    panels, rows, any_disc = [], [], False
    for key, label, scale in RESOURCES:
        series = []
        for r in runs:
            ev = dedup_events(verified_for(D, r))
            pts = [(rec["counters"].get(key), rec["counters"].get("agent_environment_transitions"))
                   for rec in r.records if rec["record_type"] in ("checkpoint", "run_end")
                   and isinstance(rec.get("counters"), dict)]
            pts = [(c / scale, n) for c, n in pts if c is not None and n is not None]
            if not pts:
                continue
            xs = [c for c, _ in pts]
            ys = [sum(1 for t, _ in ev if t <= n) for _, n in pts]
            any_disc |= bool(ev)
            col, dash = family_style(family(r))
            series.append(Series("step", run_label(r), xs, ys, color=col, dash=dash, width=1.2))
            rows += [{"figure": gid, "resource": key, "run_id": r.run_id, "value": x, "verified": y}
                     for x, y in zip(xs, ys)]
        if series:
            panels.append(Panel(f"vs {label}", label, "unique verified discoveries", series))
        else:
            panels.append(Panel(f"vs {label}", status=STATUS_NOT_MEASURED,
                                message=f"{key} is null (NOT MEASURED) in every run's checkpoint counters."))
    cap = caption_for(runs, "per-run trajectories; matched-compute comparisons read across runs at equal x")
    return FigureSpec(gid, fn, title, STATUS_MEASURED if any_disc else STATUS_ZERO, panels, cap, rows=rows)


# ------------------------------------------------------------------------------------------------ G09
# Architectures the directive asks to compare (G01 / G09). One with no run record is shown as NOT MEASURED.
EXPECTED_FAMILIES = OrderedDict([("cam", "CAM"), ("cam_ablation", "CAM ablations / variants"),
                                 ("ppo_rnn", "recurrent PPO"), ("curiosity", "curiosity-based PPO (ICM / RND)"),
                                 ("world_model", "model-based (world model)"), ("dreamer", "Dreamer-style"),
                                 ("random", "random exploration (control)"), ("frozen", "frozen policy (control)")])
# Primary competence metrics, in order: WS-EXP Phase 2 headline metrics on held-out worlds (flattened by the loader),
# then the v5 harness's per-episode metrics, then generic names.
METRIC_PREFERENCE = ("headline.heldout.caused", "headline.heldout.return", "ep_return", "ep_chem_net", "score",
                     "competence")
# Book-keeping leaves of nested evaluation metrics that are not competence measures (counts, sizes, consistency checks)
# and per-mechanism-type detail: kept in benchmark_curves.csv and metrics.json, not offered as primary metrics.
NON_PRIMARY = re.compile(r"(\.by_mtype\.|\.checks\.|(^|\.)(n_worlds|agent_episodes|ticks|episodes_per_world|"
                         r"first_episodes|n_episodes)$)")


def _final_competence(r):
    ev = [e for e in r.by_type("evaluation") if e["kind"] == "competence"]
    return ev[-1] if ev else None


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def display_metric(m: str) -> bool:
    return not NON_PRIMARY.search(m)


def primary_metrics(evals: list, k: int = 2) -> list:
    have = sorted({m for e in evals for m, v in e["metrics"].items() if _num(v) and display_metric(m)})
    pref = [m for m in METRIC_PREFERENCE if m in have]
    return (pref + [m for m in have if m not in pref])[:k]


def per_world_values(e: dict, m: str) -> dict:
    """{world_id: value} of metric `m` from an evaluation's per_world records: the metric itself, or for a WS-EXP
    headline metric "headline.<set>.<name>" the per-world `name` of the worlds of that set (world ids "<set>|...")."""
    pw = e.get("per_world") or []
    direct = {w.get("world_id"): (w.get("metrics") or {}).get(m) for w in pw}
    if any(_num(v) for v in direct.values()):
        return direct
    parts = m.split(".")
    if len(parts) == 3 and parts[0] == "headline":
        return {w.get("world_id"): (w.get("metrics") or {}).get(parts[2]) for w in pw
                if str(w.get("world_id", "")).startswith(parts[1] + "|")}
    return {}


def _eval_targets(e) -> list:
    t = (e.get("raw") or {}).get("targets") or []
    return [int(x) for x in t if isinstance(x, (int, float)) and not isinstance(x, bool)]


def matched_target(groups: dict):
    """The largest budget target at which EVERY group has at least one competence evaluation (from the evaluation
    records' `targets`), or None. Comparisons at it are matched-experience; never interpolated."""
    common = None
    for rs in groups.values():
        have = {t for r in rs for e in r.by_type("evaluation") if e["kind"] == "competence" for t in _eval_targets(e)}
        common = have if common is None else common & have
    return max(common) if common else None


def _eval_at(r, target):
    ev = [e for e in r.by_type("evaluation") if e["kind"] == "competence" and target in _eval_targets(e)]
    return ev[-1] if ev else None


def group_label(r) -> str:
    """Short display label of a run's comparison group: name@version-tail [condition] (full key in hovers)."""
    a = r.header["architecture"]
    v = str(a["version"]).rsplit("/", 1)[-1]
    return f"{a['name']}@{v} [{r.header['condition']}]{adapter_tag(r)}"


def coverage(D: ObservatoryData) -> list:
    """One row per (experiment, architecture) with run records, then one NOT MEASURED row per expected family that
    has none: runs, seeds, planned budget, completed transitions, statuses, evaluations, verified discoveries."""
    rows, seen = [], set()
    for exp in D.experiments:
        by = defaultdict(list)
        for r in D.runs_for(exp):
            if r.header is not None:
                by[arch_key(r)].append(r)
        for k, rs in sorted(by.items()):
            fam = family(rs[0])
            seen.add(fam)
            done = [final_transitions(r) for r in rs if final_transitions(r) is not None]
            planned = sorted({(r.header.get("budget") or {}).get("agent_environment_transitions") for r in rs} - {None})
            st = defaultdict(int)
            for r in rs:
                st[r.status] += 1
            dx = [r for r in rs if in_discovery_protocol(D, r)]
            rows.append({"experiment": exp, "architecture": k, "family": fam,
                         "conditions": ", ".join(sorted({r.header["condition"] for r in rs})),
                         "runs": len(rs), "seeds": len({r.header.get("learner_seed") for r in rs}),
                         "planned_budget": "/".join(f"{x:,}" for x in planned) or None,
                         "completed_min": min(done) if done else None, "completed_max": max(done) if done else None,
                         "status": ", ".join(f"{n} {s}" for s, n in sorted(st.items())),
                         "in_progress": st.get("IN PROGRESS", 0),
                         "evaluations": sum(len(r.by_type("evaluation")) for r in rs),
                         "verified_discoveries": sum(len(dedup_events(verified_for(D, r))) for r in dx) if dx else None,
                         "measured": True})
    for fam, label in EXPECTED_FAMILIES.items():
        if fam not in seen:
            rows.append({"experiment": None, "architecture": f"{fam} ({label})", "family": fam, "conditions": None,
                         "runs": 0, "seeds": 0, "planned_budget": None, "completed_min": None, "completed_max": None,
                         "status": "NOT MEASURED (no run record)", "in_progress": 0, "evaluations": 0,
                         "verified_discoveries": None, "measured": False})
    return rows


def g09(D: ObservatoryData) -> FigureSpec:
    gid, (fn, title) = "G09", FIGURES["G09"]
    panels, rows, status, cap = [], [], STATUS_NOT_MEASURED, empty_caption("no D0-D5 experiment yet")
    fs = facets(D, lambda r: _final_competence(r) is not None)
    allruns, waiting, p2_notes = [], [], []
    from . import phase2 as P2
    p2_exps = set(P2.experiments(D))
    for exp, runs in fs:
        every = [r for r in D.runs_for(exp) if r.header is not None]      # incl. runs with no evaluation yet
        allruns += every
        if exp in p2_exps:              # nested set metrics: the pilot's own statistics, sets side by side
            pp, pr, pn = P2.g09_panels(D, exp)
            panels += pp
            rows += pr
            p2_notes.extend(n for n in pn if n not in p2_notes)
            status = STATUS_MEASURED
            continue
        groups = defaultdict(list)
        for r in runs:
            groups[group_label(r)].append(r)
        have = set(groups)
        for k in sorted({group_label(r) for r in every} - have):
            rs = [r for r in every if group_label(r) == k]
            waiting.append(f"{exp}: {k}: no competence evaluation yet ({len(rs)} run(s): "
                           + ", ".join(f"{r.status}, {final_transitions(r) or 0:,} transitions" for r in rs) + ")")
        tstar = matched_target(groups)
        bs = budget_status(every)
        running = sum(1 for r in every if r.end is None)
        for m in primary_metrics([_final_competence(r) for r in runs]):
            xs, ys, lo, hi, hov = [], [], [], [], []
            for k, rs in sorted(groups.items()):
                evs = [e for e in ((_eval_at(r, tstar) if tstar is not None else _final_competence(r)) for r in rs)
                       if e is not None]
                wsets = [per_world_values(e, m) for e in evs]
                common = sorted(set.intersection(*[set(k for k, v in w.items() if _num(v)) for w in wsets]))\
                    if wsets and all(wsets) else []
                if common:
                    ci = hierarchical_ci([[w[c] for c in common] for w in wsets],
                                         f"crucible6/observatory/G09/{exp}/{k}/{m}")
                    ci["method"] = f"{ci['method']} over {len(common)} per-world records"
                else:
                    ci = seed_ci([e["metrics"].get(m) for e in evs], f"crucible6/observatory/G09/{exp}/{k}/{m}")
                if ci["mean"] is None:
                    continue
                at = sorted({e.get("at_agent_environment_transitions") for e in evs} - {None})
                xs.append(k)
                ys.append(ci["mean"])
                lo.append(ci["lo"])
                hi.append(ci["hi"])
                hov.append(f"{arch_key(rs[0])}: {ci['n_seeds']} seed(s); {ci['method']}; evaluated at "
                           f"{', '.join(f'{x:,}' for x in at)} transitions; {bs.get(arch_key(rs[0]), '')}")
                rows.append({"figure": gid, "experiment": exp, "metric": m, "group": k,
                             "matched_budget": tstar, "evaluated_at": at, "completed": bs.get(arch_key(rs[0])),
                             **{kk: ci.get(kk) for kk in ("mean", "lo", "hi", "n_seeds", "n_worlds", "method")}})
            where = (f"at matched budget {tstar:,} transitions" if tstar is not None else
                     "final evaluation of each run (NO common budget: not experience-matched)")
            prog = f" [IN PROGRESS: {running} of {len(every)} runs running]" if running else ""
            panels.append(Panel(f"{exp}: {m} {where}{prog}", "", m,
                                [Series("bar", m, xs, ys, lo, hi, color=SLOTS[0], hover=hov)], categorical_x=True))
        latest = [(_final_competence(r), r) for r in runs]
        if tstar is not None and any((e.get("at_agent_environment_transitions") or 0) > tstar for e, _ in latest):
            m = primary_metrics([e for e, _ in latest], 1)[0]
            xs, ys, hov = [], [], []
            for e, r in sorted(latest, key=lambda q: (group_label(q[1]), str(q[1].header.get("learner_seed")))):
                if _num(e["metrics"].get(m)):
                    xs.append(f"{group_label(r)} s{r.header.get('learner_seed')}")
                    ys.append(e["metrics"][m])
                    hov.append(f"{r.run_id}: latest evaluation at {e.get('at_agent_environment_transitions'):,} "
                               f"transitions; status {r.status}")
            panels.append(Panel(f"{exp}: {m} at each run's LATEST evaluation (NOT experience-matched){prog}", "", m,
                                [Series("bar", m, xs, ys, color="#9c9c9c", hover=hov)], categorical_x=True))
        status = STATUS_MEASURED
    cov = coverage(D)
    missing = [c["architecture"] for c in cov if not c["measured"]]
    if fs and missing:
        panels.append(Panel("Architectures not yet tested", status=STATUS_NOT_MEASURED,
                            message="NOT MEASURED (no run record): " + "; ".join(missing)))
    if fs:
        cap = caption_for(allruns, "95% hierarchical bootstrap (seeds x worlds) where per-world records exist, else "
                          "seed bootstrap (stated per bar)")
    for hid, arms, ttl in (("L1-C", ["trained", "random", "frozen", "wait_only"],
                            "HISTORICAL L1-C: intake competence, level 0 (sealed)"),
                           ("L4-T", ["ptft", "scratch", "permft", "shufft", "zs_pt", "frozen", "random", "wait_only"],
                            "HISTORICAL L4-T: level-1 intake after transfer (sealed)")):
        h = _hist(D, hid)
        if h is None:
            continue
        panels.append(Panel(ttl, "arm", "ep_net_chem per agent-episode", [_arm_series(h, arms, "ep_net_chem",
                                                                                        SLOTS[1])],
                            categorical_x=True, status=STATUS_HISTORICAL))
        rows += [{"figure": gid, "historical": hid, "arm": a, **{k: v.get(k) for k in ("mean", "lo", "hi", "n_seeds",
                                                                                         "n_worlds")}}
                 for a, v in h["arms"].items() if a in arms]
        if status == STATUS_NOT_MEASURED:
            status = STATUS_HISTORICAL
            cap = _hist_caption(h, "L1-C arms; L4-T arms (PT-FT, SCRATCH, PERM-FT, SHUF-FT, zero-shot, controls)",
                                HIER)
            cap["phase"] = "HISTORICAL; L1-C and L4-T were registered confirmatory tests (PASS; L4-T review pending)"
        elif status == STATUS_HISTORICAL:
            cap["budgets"] = f"{cap['budgets']} || {hid}: {h.get('budget')}"
            cap["evaluation"] = f"{cap['evaluation']} || {hid}: {h.get('evaluation_distribution')}"
            seeds = sorted({f"{a}: {v['n_seeds']}" for a, v in h["arms"].items() if a in arms})
            cap["seeds"] = f"{cap['seeds']} || {hid} seeds per arm: {', '.join(seeds)}"
    if not panels:
        panels.append(Panel("Architectures", status=STATUS_NOT_MEASURED, message=NO_DX_RUNS))
    measured = sorted({c["architecture"] for c in cov if c["measured"]})
    notes = [f"Architectures with run records: {', '.join(measured) if measured else 'none'}. NOT MEASURED (no run "
             f"record, so no bar is drawn): {', '.join(missing) if missing else 'none'}."]
    if waiting:
        notes.append("Groups without a bar (NOT MEASURED yet): " + "; ".join(waiting) + ".")
    if fs:
        notes.append("Bars compare each group at the largest budget target every group has reached (matched "
                     "experience, from the evaluation records' targets); a panel without one says so. Completed "
                     "budgets and run status per architecture are in each bar's hover and in the caption.")
    if p2_notes:
        notes.append("Phase 2 experiments (nested set metrics): bars are the pilot's own numbers (hierarchical "
                     "bootstrap with its stream labels, equal to results/summary.json) at the largest budget every "
                     "COMPLETED arm reached with all seeds; arms IN PROGRESS are drawn apart at their latest all-seed "
                     "target (NOT experience-matched). Held-out is always beside familiar and novel.")
        notes += p2_notes
    return FigureSpec(gid, fn, title, status, panels, cap, rows=rows, notes=notes)


# ------------------------------------------------------------------------------------------------ G10 / G11
SKILL_METRICS = ("n_candidates", "n_rejected", "n_motor_routines", "n_inconclusive", "useful_events_V")


def g10(D: ObservatoryData) -> FigureSpec:
    gid, (fn, title) = "G10", FIGURES["G10"]
    from . import skills as SK
    runs = SK.runs(D)
    if not runs:
        return FigureSpec(gid, fn, title, STATUS_NOT_MEASURED, [Panel(
            "Validated reusable skills", status=STATUS_NOT_MEASURED,
            message="No skill_stats records. No learner has validated skills (WS-SK is a later phase). Latent "
                    "clusters or repeated action sequences are never counted as skills.")],
            empty_caption("no skill experiment yet"))
    series, rows, extra = [], [], defaultdict(list)
    for r in runs:
        ss = r.by_type("skill_stats")
        col, dash = family_style(family(r))
        series.append(Series("step", run_label(r), [s["at_agent_environment_transitions"] for s in ss],
                             [s["n_validated_skills"] for s in ss], color=col, dash=dash))
        for s in ss:
            for k, v in (s.get("metrics") or {}).items():
                extra[k].append((r, s["at_agent_environment_transitions"], v))
            rows.append({"figure": gid, "run_id": r.run_id, "t": s["at_agent_environment_transitions"],
                         "n_validated_skills": s["n_validated_skills"], **(s.get("metrics") or {})})
    nver = sum(SK.verified_skills(r) or 0 for r in runs)
    panels = [Panel(f"Validated reusable skills: {nver} at the latest evaluation of {len(runs)} run(s) "
                    "(0 is drawn at 0)", "agent-environment transitions of the evaluated checkpoint", "skills",
                    series)]
    for k in ([m for m in SKILL_METRICS if m in extra] + [m for m in sorted(extra) if m not in SKILL_METRICS])[:5]:
        by = defaultdict(lambda: ([], []))
        for r, t, v in extra[k]:
            by[r.run_id][0].append(t)
            by[r.run_id][1].append(v)
        panels.append(Panel(k, "agent-environment transitions", k,
                            [Series("line", rid, xs, ys, color=SLOTS[i % 8]) for i, (rid, (xs, ys)) in
                             enumerate(sorted(by.items()))]))
    inst = [r for r in runs if SK.is_skill_instrument(r)]
    notes = [f"Verified (validated) skills: {nver}; a skill counts only when WS-SK's protocol validates it (latent "
             "clusters or repeated action sequences never count)."]
    if inst:
        notes.append(f"{len(inst)} skill-instrument run(s) (experiments "
                     f"{', '.join(sorted({r.experiment_id or '?' for r in inst}))}): evaluator-side measurements of "
                     "other runs' checkpoints (run_config.evaluated_run_id: "
                     + ", ".join(sorted({str(SK.evaluated_run(r)) for r in inst})) + "). Evidence class "
                     + ", ".join(sorted({str(getattr(r, 'evidence_class', None)) for r in inst}))
                     + " (from the records); never part of the Phase 2 discovery comparisons, the headline counts or "
                       "benchmark_curves.csv.")
    return FigureSpec(gid, fn, title, STATUS_MEASURED, panels, caption_for(runs, "per-run values"), rows=rows,
                      notes=notes)


def g11(D: ObservatoryData) -> FigureSpec:
    gid, (fn, title) = "G11", FIGURES["G11"]
    from . import skills as SK
    skills = []
    for r in SK.runs(D):
        ss = [s for s in r.by_type("skill_stats") if s.get("skills")]
        if ss:
            skills += [dict(s, _run=r.run_id) for s in ss[-1]["skills"]]
    if not skills:
        sr = SK.runs(D)
        nver = sum(SK.verified_skills(r) or 0 for r in sr)
        msg = (f"{nver} validated skills in the latest skill_stats of {len(sr)} run(s): no skill hierarchy to draw."
               if sr else "No learned skills, policies or verified capabilities with recorded reuse, composition or "
                          "dependency evidence exist yet.")
        return FigureSpec(gid, fn, title, STATUS_NOT_MEASURED, [Panel(
            "Skill / mechanism hierarchy", status=STATUS_NOT_MEASURED, message=msg)],
            caption_for(sr, "none") if sr else empty_caption("no skill experiment yet"), svg_only=True)
    return FigureSpec(gid, fn, title, STATUS_MEASURED, [], caption_for(SK.runs(D), "none"),
                      rows=[{"figure": gid, **{k: v for k, v in s.items() if k != "evidence"}} for s in skills],
                      svg_only=True)


# ------------------------------------------------------------------------------------------------ G12
def capability_status_text(D: ObservatoryData) -> str:
    """The D1/D2 capability-scoring status each architecture's latest competence evaluation records (WS-EXP's
    metrics.capability_d1_d2.{status, note}), e.g. UNAVAILABLE with its reason; "" when none is recorded."""
    seen = {}
    for r in D.runs:
        e = _final_competence(r) if r.header is not None else None
        if e is None or "capability_d1_d2.status" not in e["metrics"]:
            continue
        note = e["metrics"].get("capability_d1_d2.note")
        st = e["metrics"]["capability_d1_d2.status"]
        st = "scored (panels below)" if st == "ok" else str(st)
        seen.setdefault(st + (f" ({note})" if note else ""), set()).add(r.header["condition"])
    if not seen:
        return ""
    return " Recorded D1/D2 capability scoring: " + "; ".join(f"{', '.join(sorted(v))}: {k}"
                                                               for k, v in sorted(seen.items())) + "."


def g12(D: ObservatoryData) -> FigureSpec:
    gid, (fn, title) = "G12", FIGURES["G12"]
    panels, rows, status, cap = [], [], STATUS_NOT_MEASURED, empty_caption("no D0-D5 experiment yet")
    runs = [r for r in D.runs if any(e["kind"] in ("prediction", "intervention") for e in r.by_type("evaluation"))]
    for kind in ("prediction", "intervention"):
        series = []
        for r in runs:
            ev = [e for e in r.by_type("evaluation") if e["kind"] == kind]
            if not ev:
                continue
            m = sorted(k for k, v in ev[0]["metrics"].items() if isinstance(v, (int, float)))[:1]
            if not m:
                continue
            col, dash = family_style(family(r))
            series.append(Series("line", f"{run_label(r)} {m[0]}", [e["at_agent_environment_transitions"] for e in ev],
                                 [e["metrics"].get(m[0]) for e in ev], color=col, dash=dash))
            for bname in sorted({b for e in ev for b in (e.get("baselines") or {})}):
                series.append(Series("line", f"{bname} baseline ({run_label(r)})",
                                     [e["at_agent_environment_transitions"] for e in ev],
                                     [(e.get("baselines") or {}).get(bname, {}).get(m[0]) for e in ev],
                                     color="#7a7a7a", dash="dash", width=1))
            rows += [{"figure": gid, "kind": kind, "run_id": r.run_id, "t": e["at_agent_environment_transitions"],
                      **e["metrics"]} for e in ev]
        if series:
            panels.append(Panel(f"{kind} accuracy vs experience", "agent-environment transitions", kind, series,
                                xlog=True))
            status = STATUS_MEASURED
        else:
            panels.append(Panel(f"{kind} accuracy vs experience", status=STATUS_NOT_MEASURED,
                                message=f"No '{kind}' evaluations recorded by any discovery-protocol run."
                                        + capability_status_text(D)))
    cruns = []
    for m, label in (("discrimination", "D1/D2 action-effect prediction: discrimination (capability scoring)"),
                     ("neg_mse", "D1/D2 action-effect prediction: negative MSE (higher is better)")):
        series = []
        for r in D.runs:
            ev = [e for e in r.by_type("evaluation") if e["kind"] == "competence"
                  and _num(e["metrics"].get(f"capability_d1_d2.{m}"))]
            if not ev:
                continue
            if r not in cruns:
                cruns.append(r)
            xs = [max(1, e.get("at_agent_environment_transitions") or 1) for e in ev]
            col, dash = family_style(family(r))
            series.append(Series("line", f"{run_label(r)}", xs, [e["metrics"][f"capability_d1_d2.{m}"] for e in ev],
                                 color=col, dash=dash, hover=[f"{r.run_id}: n_queries "
                                                              f"{e['metrics'].get('capability_d1_d2.n_queries')}"
                                                              for e in ev]))
            for ctl in sorted({k.split(".")[1] for e in ev for k in e["metrics"]
                               if k.startswith("capability_d1_d2.control_") and k.endswith("." + m)}):
                series.append(Series("line", f"{ctl} ({run_label(r)})", xs,
                                     [e["metrics"].get(f"capability_d1_d2.{ctl}.{m}") for e in ev], color="#7a7a7a",
                                     dash="dash", width=1))
            rows += [{"figure": gid, "kind": f"capability_{m}", "run_id": r.run_id, "t": x,
                      "value": e["metrics"][f"capability_d1_d2.{m}"]} for x, e in zip(xs, ev)]
        if series:
            panels.append(Panel(label, "agent-environment transitions (log)", m, series, xlog=True))
            status = STATUS_MEASURED
    runs = runs + [r for r in cruns if r not in runs]
    if runs:
        cap = caption_for(runs, "per-run values; controls (dashed) from the same evaluation records")
    h = _hist(D, "L2-dev")
    if h is not None:
        xs, ys, hov = [], [], []
        for s in h["seeds"]:
            xs.append(f"{s['run']} ({s['arm']})")
            ys.append(s["P_e"])
            hov.append(f"delta vs best control {s['delta_P']:.3f}; worlds positive {s['worlds_positive']}/"
                       f"{s['worlds']}; I = {s['I']}")
        ctrl = h["seeds"][0]["controls"]
        cx = ["persistence", "marginal_conditional", "marginal"]
        rep = h.get("reported_P_e") or {}
        if "knn" in rep:
            cx.append("knn")
        cy = [ctrl.get(c, rep.get(c)) for c in cx]
        if "uniform" in rep:
            cx.append("uniform")
            cy.append(rep["uniform"])
        panels.append(Panel("HISTORICAL L2 development: P_e (higher is better) vs controls", "",
                            "query log-likelihood P_e", [Series("bar", "learners (A1-A4)", xs, ys, color=SLOTS[1],
                                                                hover=hov),
                                                         Series("bar", "controls", cx, cy, color="#9c9c9c")],
                            categorical_x=True, status=STATUS_HISTORICAL))
        rows += [{"figure": gid, "historical": "L2-dev", **{k: v for k, v in s.items() if k != "controls"}}
                 for s in h["seeds"]]
        if status == STATUS_NOT_MEASURED:
            status = STATUS_HISTORICAL
            cap = {"conditions": "from scratch (A1, A2), curriculum (A3, A4) vs persistence / marginal / k-NN / "
                                 "uniform controls", "architectures": h["architecture"],
                   "seeds": "2 learner seeds per arm", "budgets": "development pilots (EL_L2_proposal)",
                   "evaluation": "16 development validation worlds; 4,218 mechanism-decided entries",
                   "intervals": "none in the committed gate (point values); FAIL margin >= 0.46 (D6-83)",
                   "censoring": "none", "phase": "HISTORICAL development data; never evidence for L2 (D6-83)"}
    return FigureSpec(gid, fn, title, status, panels, cap, rows=rows,
                      notes=["Generic dynamics vs mechanism-specific understanding: the L2 heads learned generic "
                             "dynamics (training loss 1.37 -> 0.06) but stayed at or below uniform on "
                             "mechanism-decided entries (D6-83)."] if h else [])


# ------------------------------------------------------------------------------------------------ G13
def g13(D: ObservatoryData) -> FigureSpec:
    gid, (fn, title) = "G13", FIGURES["G13"]
    panels, rows, status, cap = [], [], STATUS_NOT_MEASURED, empty_caption("no D0-D5 experiment yet")
    runs = [r for r in D.runs if any(e["kind"] == "generalization" for e in r.by_type("evaluation"))]
    from . import phase2 as P2
    p2_notes = []
    for exp in P2.experiments(D)[-MAX_FACETS:]:
        pp, pr = P2.g13_panels(D, exp)
        panels += pp
        rows += pr
        p2_notes += [n for n in P2.labels(D, exp) if n not in p2_notes]
        status = STATUS_MEASURED
        if not runs:
            cap = P2.caption(D, exp, P2.stats_for(D, exp), "zero-shot generalisation of frozen checkpoints: "
                             "held-out (test-same) and novel (test-novel) beside familiar (training layouts)")
    if runs:
        groups = defaultdict(list)
        for r in runs:
            for e in r.by_type("evaluation"):
                if e["kind"] != "generalization":
                    continue
                m = sorted(k for k, v in e["metrics"].items() if isinstance(v, (int, float)))[:1]
                if m:
                    groups[(arch_key(r), e["evaluation_distribution"]["family"], e.get("condition") or "zero_shot",
                            m[0])].append(e["metrics"][m[0]])
        xs, ys, lo, hi = [], [], [], []
        for (k, fam, cond, m), vals in sorted(groups.items()):
            ci = seed_ci(vals, f"crucible6/observatory/G13/{k}/{fam}/{cond}")
            xs.append(f"{k} | {fam} | {cond}")
            ys.append(ci["mean"])
            lo.append(ci["lo"])
            hi.append(ci["hi"])
            rows.append({"figure": gid, "arch": k, "distribution": fam, "condition": cond, "metric": m, **ci})
        panels.append(Panel("Generalization by distribution and condition", "", "metric",
                            [Series("bar", "mean", xs, ys, lo, hi, color=SLOTS[0])], categorical_x=True))
        status = STATUS_MEASURED
        cap = caption_for(runs, "95% bootstrap over learner seeds")
    elif not p2_notes:
        panels.append(Panel("Unseen layouts / parameters / materials / compositions / laws",
                            status=STATUS_NOT_MEASURED, message="No 'generalization' evaluations recorded by any "
                                                                "discovery-protocol run."))
    h = _hist(D, "L4-T")
    if h is not None:
        arms = ["zs_pt", "ptft_mid", "ptft", "scratch_mid", "scratch", "random"]
        panels.append(Panel("HISTORICAL L4-T: level-1 worlds, zero-shot vs 2.62M / 5.24M adaptation", "arm",
                            "ep_net_chem", [_arm_series(h, arms, "ep_net_chem", SLOTS[1])], categorical_x=True,
                            status=STATUS_HISTORICAL))
        rows += [{"figure": gid, "historical": "L4-T", "arm": a, "mean": h["arms"][a]["mean"],
                  "lo": h["arms"][a]["lo"], "hi": h["arms"][a]["hi"]} for a in arms if a in h["arms"]]
        if status == STATUS_NOT_MEASURED:
            status = STATUS_HISTORICAL
            cap = _hist_caption(h, "zero-shot (zs_pt) vs adapted 2.62M (ptft_mid) / 5.24M (ptft); fresh SCRATCH at "
                                "the same budgets; random", HIER)
    return FigureSpec(gid, fn, title, status, panels, cap, rows=rows, notes=p2_notes)


# ------------------------------------------------------------------------------------------------ G14
CLASS_MAP = (("insufficient learner capability", "insufficient learner capability"),
             ("INFORMATION", "missing information in the observation"))


def classify(text: str | None) -> str:
    for needle, label in CLASS_MAP:
        if text and needle in text:
            return label
    return "unknown"


def g14(D: ObservatoryData) -> FigureSpec:
    gid, (fn, title) = "G14", FIGURES["G14"]
    panels, rows, status, cap = [], [], STATUS_NOT_MEASURED, empty_caption("no D0-D5 experiment yet")
    runs = [r for r in D.runs if r.header is not None]
    fails = [(r, f) for r in runs for f in r.by_type("failure")]
    if runs:
        series = []
        for r in runs:
            ev = [e for e in r.by_type("evaluation") if isinstance(e["metrics"].get("action_frac"), list)]
            if ev:
                af = ev[-1]["metrics"]["action_frac"]
                col, dash = family_style(family(r))
                series.append(Series("line", run_label(r), list(range(len(af))), af, color=col, dash=dash, width=1))
        if series:
            panels.append(Panel("Action frequencies (last evaluation)", "action id", "fraction", series))
            status = STATUS_MEASURED
        for names, label in ((("ep_len", "sets.heldout.overall.ep_len"),
                              "Survival: ticks per agent-episode (last competence evaluation)"),
                             (("ep_energy_net", "sets.heldout.overall.energy_end"),
                              "Energy per agent-episode (last competence evaluation)"),
                             (("ep_react_ok", "sets.heldout.overall.react_ok"),
                              "Successful interventions (REACT successes) per agent-episode")):
            xs, ys, hov = [], [], []
            for r in runs:
                e = _final_competence(r)
                m = next((n for n in names if e is not None and _num(e["metrics"].get(n))), names[0])
                v = None if e is None else e["metrics"].get(m)
                if _num(v):
                    xs.append(f"{run_label(r)} ({r.experiment_id})"[:60])
                    ys.append(v)
                    hov.append(f"{r.run_id} at {e.get('at_agent_environment_transitions')} transitions; status "
                               f"{r.status}")
                    rows.append({"figure": gid, "run_id": r.run_id, "metric": m, "value": v,
                                 "at": e.get("at_agent_environment_transitions")})
            if xs:
                panels.append(Panel(label, "", " / ".join(names), [Series("bar", label.split(":")[0], xs, ys,
                                                                          color=SLOTS[0], hover=hov)],
                                    categorical_x=True))
                status = STATUS_MEASURED
        kinds = defaultdict(int)
        for _, f in fails:
            kinds[f["kind"]] += 1
        if kinds:
            panels.append(Panel("Recorded failure events (telemetry)", "", "count",
                                [Series("bar", "failures", list(sorted(kinds)), [kinds[k] for k in sorted(kinds)],
                                        color="#dc3c3d")], categorical_x=True))
            status = STATUS_MEASURED
        cap = caption_for(runs, "none (counts and frequencies per run)")
    else:
        panels.append(Panel("Exploration coverage, energy, survival, reward sparsity", status=STATUS_NOT_MEASURED,
                            message=NO_DX_RUNS))
    h = _hist(D, "L4-T")
    if h is not None:
        arms = [("ptft", SLOTS[1]), ("scratch", SLOTS[2]), ("random", "#7a7a7a")]
        ser = [Series("line", a, list(range(len(h["arms"][a]["action_frac"]))), h["arms"][a]["action_frac"],
                      color=c, width=1.2) for a, c in arms if h["arms"].get(a, {}).get("action_frac")]
        panels.append(Panel("HISTORICAL L4-T: action frequencies on sealed level-1 worlds", "action id (22 M1 ids)",
                            "fraction", ser, status=STATUS_HISTORICAL))
        sv = ["ptft", "scratch", "permft", "zs_pt", "random", "wait_only"]
        panels.append(Panel("HISTORICAL L4-T: survival (ticks per agent-episode)", "arm", "ep_len",
                            [Series("bar", "ep_len", [a for a in sv if a in h["arms"]],
                                    [h["arms"][a]["ep_len_mean"] for a in sv if a in h["arms"]], color=SLOTS[1])],
                            categorical_x=True, status=STATUS_HISTORICAL, hline=300.0, hline_label="WAIT-only 300"))
        rows += [{"figure": gid, "historical": "L4-T", "arm": a, "ep_len": h["arms"][a]["ep_len_mean"]}
                 for a in sv if a in h["arms"]]
    failed = [x for x in D.historical if x.get("category") == "failed_attempt"]
    if failed:
        cls = defaultdict(list)
        for x in failed:
            cls[classify(x.get("classification"))].append(x["id"])
        labs = sorted(cls)
        panels.append(Panel("HISTORICAL: unsuccessful attempts by recorded classification (DECISION_LOG)", "",
                            "attempts", [Series("bar", "attempts", labs, [len(cls[k]) for k in labs],
                                                color="#9c9c9c", hover=[", ".join(cls[k]) for k in labs])],
                            categorical_x=True, status=STATUS_HISTORICAL))
        rows += [{"figure": gid, "historical": x["id"], "classification": classify(x.get("classification")),
                  "recorded": x.get("classification")} for x in failed]
        v2 = _hist(D, "L2v2-stage0")
        if v2:
            rows += [{"figure": gid, "historical": "L2v2-stage0", "config": c, **v} for c, v in v2["configs"].items()]
    if not panels:
        panels.append(Panel("Exploration coverage, action frequencies, energy, survival", status=STATUS_NOT_MEASURED,
                            message="No run recorded action frequencies (action_frac), survival (ep_len), energy "
                                    "(ep_energy_net) or failure records."))
    if status == STATUS_NOT_MEASURED and (h is not None or failed):
        status = STATUS_HISTORICAL
        cap = {"conditions": "L4-T arms; failed attempts L1-A2, L2-dev, L2v2, L3, L1-V", "architectures":
               "ppo_rnn (Track A)", "seeds": "L4-T: 5 learner seeds per arm", "budgets": "see each entry",
               "evaluation": "L4-T: 128 sealed level-1 worlds", "intervals": "none (frequencies and counts)",
               "censoring": "none", "phase": "HISTORICAL; classifications are the lead's DECISION_LOG rulings; "
                                             "an attempt without a recorded classification is 'unknown'"}
    return FigureSpec(gid, fn, title, status, panels, cap, rows=rows)


# ------------------------------------------------------------------------------------------------ G15
def trend(ys: list) -> str:
    """continues / saturates / regresses / accelerates from the last 4 increments; 'insufficient data' below 4."""
    if len(ys) < 5:
        return "insufficient data"
    inc = np.diff(np.asarray(ys[-5:], float))
    if inc[-1] < 0:
        return "regresses"
    if inc[-2:].sum() == 0:
        return "saturates"
    if inc[-2:].mean() > inc[:2].mean():
        return "accelerates"
    return "continues"


# Universe (Mode B) epoch statistics for G15: (panel title, [(series key, recorded field)], per-epoch flow?). Series are
# labelled with the epoch record's own field names (crucible6.universe.epoch/1); nothing is reinterpreted.
UNIVERSE_PANELS = (
    ("Live artifacts", [("live_artifacts", "artifacts.live")], False),
    ("Record and marked cells", [("record_cells", "inscriptions.record_cells"),
                                 ("marked_cells", "inscriptions.marked_cells")], False),
    ("Mechanism events per epoch", [("agent_catalysed_reactions", "reactions.agent_catalysed"),
                                    ("bond_units_made", "reactions.bond_units_made"),
                                    ("excitation_firings", "reactions.excitation_firings")], True),
    ("Spontaneous reactions per epoch", [("spontaneous_reactions", "reactions.spontaneous")], True),
    ("Population turnover per epoch", [("births", "population.births"), ("deaths", "population.deaths"),
                                       ("alive_mean", "population.alive_mean")], True),
    ("Energy stocks", [("agent_energy_total", "resources.agent_energy_total"),
                       ("heat_total", "resources.heat_total")], False),
    ("Matter", [("matter_cells_total", "sum of resources.matter_cells")], False),
)
TREND_TOL = 0.02


def quarter_trend(ys: list) -> tuple[str, float | None]:
    """Growth, saturation or regression of a series: mean of the last quarter of its epochs vs the quarter before
    (relative change; |change| < 2% = saturates). Needs at least 8 values; never smoothed into the plot."""
    v = [y for y in ys if y is not None]
    if len(v) < 8:
        return "insufficient data", None
    q = len(v) // 4
    a, b = float(np.mean(v[-2 * q:-q])), float(np.mean(v[-q:]))
    rel = (b - a) / max(abs(a), 1e-12) if a != 0 else (0.0 if b == 0 else math.copysign(1.0, b))
    if abs(rel) < TREND_TOL:
        return "saturates", rel
    return ("grows" if rel > 0 else "regresses"), rel


def universe_panels(universes: list, gid: str, status: str = STATUS_MEASURED) -> tuple[list, list, list]:
    """G15 panels of Universe epoch statistics (growth over ticks, with each series' last-quarter trend in its
    legend), the machine-readable rows and the trend notes."""
    panels, rows, notes = [], [], []
    dashes = ("solid", "dash", "dot")
    for ptitle, keys, flow in UNIVERSE_PANELS:
        series, trends = [], []
        for i, u in enumerate(universes):
            label = u.get("run_id") or Path(u["path"]).parent.parent.name
            for j, (k, lab) in enumerate(keys):
                ys = u.get(k) or []
                if not any(y is not None for y in ys):
                    continue
                tr, rel = quarter_trend(ys)
                tt = tr if rel is None else f"{tr} {rel:+.1%}"
                trends.append(f"{lab}: {tt}")
                name = f"{lab} [{tt}]" + (f" ({label})" if len(universes) > 1 else "")
                series.append(Series("step", name, u["end_tick"], ys, color=SLOTS[(3 * i + j) % len(SLOTS)],
                                     dash=dashes[i % 3], width=1.2,
                                     hover=[f"{label} epoch ending tick {t:,}" for t in u["end_tick"]]))
                rows.append({"figure": gid, "universe": label, "series": k, "epochs": u["epochs"],
                             "first": next((y for y in ys if y is not None), None),
                             "last": next((y for y in reversed(ys) if y is not None), None), "trend": tr,
                             "last_quarter_change": rel})
                notes.append(f"{label} {lab}: {tt}")
        if series:
            t = ptitle + (" (flow per epoch)" if flow else " (stock at epoch end)")
            if len(series) == 1:
                t += f": {trends[0]}"
            panels.append(Panel(t, "universe tick (epoch end)", "count", series, status=status))
    return panels, rows, notes


def g15(D: ObservatoryData) -> FigureSpec:
    gid, (fn, title) = "G15", FIGURES["G15"]
    runs = [r for r in D.runs if not is_reference(r) and in_discovery_protocol(D, r)]
    upan, urows, unotes = universe_panels(getattr(D, "universes", []) or [], gid)
    unote = ([f"Universe epoch trends (last quarter of epochs vs the quarter before; |change| < 2% = saturates): "
              + "; ".join(unotes)] if unotes else [])
    if not runs:
        nver = len(D.verified_discoveries)
        st = STATUS_ZERO if nver == 0 else STATUS_MEASURED
        uids = {u.get("run_id") for u in getattr(D, "universes", []) or []}
        uruns = [r for r in D.runs if r.run_id in uids and r.header is not None]
        cap = caption_for(uruns, "none (per-epoch values as recorded; trend = mean of the last quarter of epochs vs "
                                 "the quarter before)") if uruns else empty_caption(
            "no D0-D5 experiment yet" if not upan else "Universe epochs only; no D0-D5 experiment")
        return FigureSpec(gid, fn, title, st, [Panel("Open-ended progress", status=STATUS_ZERO, message=(
            f"{nver} verified discoveries, 0 functional artifacts (D5), 0 validated reusable capabilities. Endogenous "
            "discovery opportunities: NOT MEASURED. " + NO_DX_RUNS))] + upan, cap,
            rows=[{"figure": gid, "verified": nver, "artifacts_D5": 0, "skills": 0,
                   "opportunities": "NOT MEASURED"}] + urows, notes=unote)
    series, rows, any_disc = [], [], False
    for r in runs:
        ev = dedup_events(verified_for(D, r))
        any_disc |= bool(ev)
        cps = [c["counters"]["agent_environment_transitions"] for c in r.by_type("checkpoint")
               if c["counters"].get("agent_environment_transitions") is not None]
        ys = [sum(1 for t, _ in ev if t <= n) for n in cps]
        col, dash = family_style(family(r))
        series.append(Series("step", run_label(r), cps, ys, color=col, dash=dash, width=1.2))
        rows.append({"figure": gid, "run_id": r.run_id, "verified": len(ev), "trend": trend(ys)})
    panels = [Panel("Verified discoveries over the horizon", "agent-environment transitions (log)", "cumulative",
                    series, xlog=True),
              Panel("Endogenous discovery opportunities", status=STATUS_NOT_MEASURED,
                    message="No emitter measures endogenous discovery opportunities yet.")] + upan
    return FigureSpec(gid, fn, title, STATUS_MEASURED if any_disc else STATUS_ZERO, panels,
                      caption_for(runs, "per-run trajectories; trend = last 4 checkpoint increments"),
                      rows=rows + urows, notes=unote)


BUILDERS = OrderedDict([("G01", g01), ("G02", g02), ("G03", g03), ("G04", g04), ("G05", g05), ("G06", g06),
                        ("G07", g07), ("G08", g08), ("G09", g09), ("G10", g10), ("G11", g11), ("G12", g12),
                        ("G13", g13), ("G14", g14), ("G15", g15)])


def build_all(D: ObservatoryData) -> list:
    """Every figure (G01-G15, then the supplementary S01-S05 of extra_figures); a figure drawn from live runs while
    any of them has no run_end is marked IN PROGRESS (its values are interim) and says how many runs are still
    running."""
    from . import phase2 as P2
    from .extra_figures import build_supplementary
    figs = [b(D) for b in BUILDERS.values()] + build_supplementary(D) + P2.build_phase2(D)
    for f in figs:                      # every figure that draws a Phase 2 experiment carries its binding labels
        if f.gid.startswith("P2-"):
            continue
        for exp in P2.mentions(f, D):
            extra = [n for n in P2.labels(D, exp) if n not in f.notes]
            if extra:
                f.notes += [f"Phase 2 records ({exp}) in this figure:"] + extra
    running = [r for r in D.runs if r.header is not None and r.end is None]
    from . import skills as SK
    skill_runs = SK.runs(D)
    skills_done = bool(skill_runs) and all(r.end is not None for r in skill_runs) and \
        not any(r.by_type("skill_stats") for r in running)
    if running:
        for f in figs:
            if f.gid in ("G10", "G11") and skills_done:
                continue                 # drawn only from skill runs, every one of which has ended
            if f.status in (STATUS_MEASURED, STATUS_ZERO) and any(not p.empty and p.status == STATUS_MEASURED
                                                                  for p in f.panels) or f.status == STATUS_ZERO:
                f.notes.append(f"{len(running)} of {len(D.runs)} run(s) are still IN PROGRESS; values are interim "
                               f"(0 verified discoveries means none so far).")
                f.status = STATUS_IN_PROGRESS
    return figs


def nan_to_none(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x
