"""Analysis of continual streams (docs/CONTINUAL_PROTOCOL.md sections 4-6, 11). EVALUATOR SIDE; regenerable.

    out = analyse(root, "c6-cl-demo-1")        # reads every unit under root, writes records and summaries

Reads each unit's state.json and its phases' harness run records (crucible6.run_record, hash chains verified),
builds per checkpoint the capability table (CRIT-B on E_acq and E_ret, per-world rates), and computes:
* acquisition outcomes per (unit, phase capability) (estimators.acquisition), with lifetime and compute at the event;
* the derived `frozen_weights` condition from the `continual` units (phase-start checkpoints);
* forward transfer per (condition, capability) and per (condition, position) against `fresh` (estimators.transfer)
  with crossed two-way cluster bootstrap intervals;
* retention states and change classes per (unit, capability, checkpoint).
Writes (regenerated on every call; nothing a learner reads):
* <root>/<stream>/<unit>/run_record.jsonl: the STREAM run record (kind retention / transfer evaluations; G03 / G06 /
  G07);
* <root>/analysis/<experiment>/run_record.jsonl: the transfer SUMMARY record (metrics.forward_transfer; G04);
* <root>/analysis/<experiment>/{summary.json, acquisition.csv, retention_matrix.csv, determinism.json}.
"""
from __future__ import annotations

import csv
import io
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..telemetry import RunRecordWriter, not_measured_block
from ..telemetry.loader import read_run_record
from . import estimators as EST
from .capability import atomic_write
from .spec import StreamSpec, capability

STEP_KEYS = ("environment_ticks", "agent_environment_transitions", "inactive_slot_steps", "episodes_completed",
             "terminated", "truncated", "evaluation_transitions", "evaluation_environment_ticks",
             "imagined_model_transitions", "replayed_transitions", "gradient_updates", "learner_updates")
LINEAGE_RESET = ("fresh", "permuted")        # a new learner without the previous weights' learned structure
REFERENCE = "fresh"


# ------------------------------------------------------------------------------------------------ loading
def _add(a: dict | None, b: dict | None) -> dict:
    a, b = a or {}, b or {}
    out = {}
    for k in STEP_KEYS:
        x, y = a.get(k, 0), b.get(k, 0)
        out[k] = None if x is None or y is None else x + y
    return out


def _sum_opt(a, b):
    return None if a is None or b is None else a + b


def load_unit(unit_dir: Path) -> dict | None:
    st_path = unit_dir / "state.json"
    if not st_path.exists():
        return None
    st = json.loads(st_path.read_text())
    phases = []
    for k in range(1, len(st["order"]) + 1):
        ph = st["phases"].get(str(k))
        if not ph or ph.get("status") not in ("completed", "truncated"):
            break
        recs = read_run_record(Path(ph["dir"]) / "run_record.jsonl")
        start = next(r for r in recs if r["record_type"] == "run_start")
        cks = [r for r in recs if r["record_type"] == "checkpoint"]
        evs = {r["checkpoint_id"]: r for r in recs if r["record_type"] == "evaluation"}
        phases.append({"k": k, "capability": ph["capability"], "status": ph["status"], "run_start": start,
                       "checkpoints": cks, "evaluations": evs, "state": ph,
                       "end": next((r for r in recs if r["record_type"] == "run_end"), None)})
        if ph["status"] != "completed":
            break
    return {"dir": unit_dir, "state": st, "phases": phases}


def checkpoint_rows(unit: dict) -> list:
    """One row per checkpoint of the unit in stream order, with stream-cumulative counts and lifetime training CPU /
    FLOPs (prior compute inherited where the operator inherits prior experience)."""
    st = unit["state"]
    rows, cum_run, cum_comp = [], {}, {"cpu": 0.0, "wall": 0.0, "flops": 0.0}
    stream_n0 = 0
    life_cpu0, life_flops0 = 0.0, 0.0
    for ph in unit["phases"]:
        op = ph["state"].get("operator") or {}
        if not op.get("prior_inherited", False):
            life_cpu0, life_flops0 = 0.0, 0.0
        eval_cpu = 0.0
        last = None
        for ck in ph["checkpoints"]:
            ev = ph["evaluations"].get(ck.get("checkpoint_id"))
            comp = ck["compute"]
            train_cpu = (comp.get("cpu_seconds") or 0.0) - eval_cpu
            fl = None
            if comp.get("training_flops") is not None and comp.get("inference_flops") is not None:
                fl = comp["training_flops"] + comp["inference_flops"]
            n = int(ck["agent_environment_transitions"])
            exp = ck["experience"]
            row = {"phase": ph["k"], "phase_capability": ph["capability"], "checkpoint_id": ck.get("checkpoint_id"),
                   "checkpoint_sha256": ck["checkpoint_sha256"], "incremental": n,
                   "lifetime": int(exp["lifetime"]["agent_environment_transitions"]),
                   "prior": int(exp["prior_environmental"]["agent_environment_transitions"]),
                   "stream": stream_n0 + n, "train_cpu_phase": train_cpu,
                   "lifetime_train_cpu": life_cpu0 + train_cpu,
                   "lifetime_flops": None if fl is None else life_flops0 + fl,
                   "experience": exp, "compute": comp, "evaluation": ev,
                   "stream_run": _add(cum_run, exp["run"]),
                   "stream_compute": {"cpu": cum_comp["cpu"] + (comp.get("cpu_seconds") or 0.0),
                                      "wall": cum_comp["wall"] + (comp.get("wall_clock_seconds") or 0.0),
                                      "flops": None if fl is None or cum_comp["flops"] is None
                                      else cum_comp["flops"] + fl},
                   "caps": (ev or {}).get("metrics", {}).get("capabilities", {}) if ev else {}}
            rows.append(row)
            if ev is not None:
                eval_cpu += float(((ev.get("metrics") or {}).get("evaluator_cost") or {}).get("cpu_s") or 0.0)
            last = row
        if last is not None:
            stream_n0 = last["stream"]
            cum_run = last["stream_run"]
            cum_comp = dict(last["stream_compute"])
            life_cpu0 = last["lifetime_train_cpu"]
            life_flops0 = last["lifetime_flops"] if last["lifetime_flops"] is not None else 0.0
    return rows


def discover(root: Path, experiment_id: str) -> list:
    units = []
    for sp in sorted((root / "spec").glob("*.json")):
        d = json.loads(sp.read_text())
        if d["experiment_id"] != experiment_id:
            continue
        spec = StreamSpec.from_dict(d)
        sdir = root / spec.stream_id
        for ud in sorted(p for p in sdir.iterdir() if p.is_dir() and (p / "state.json").exists()):
            u = load_unit(ud)
            if u is None or not u["phases"]:
                continue
            u["spec"] = spec
            u["rows"] = checkpoint_rows(u)
            units.append(u)
    return units


# ------------------------------------------------------------------------------------------------ outcomes
def _met(row, cid, role="acq"):
    c = (row["caps"].get(cid) or {}).get(role)
    return None if c is None else c.get("met")


def acquisitions(unit: dict) -> list:
    """Acquisition outcome of each phase's capability within its phase (a capability already acquired before its
    phase is zero-shot here; its earlier acquisition is in the retention table's lineage)."""
    st, spec = unit["state"], unit["spec"]
    out = []
    for ph in unit["phases"]:
        rows = [r for r in unit["rows"] if r["phase"] == ph["k"]]
        cid = ph["capability"]
        grid = [r["incremental"] for r in rows]
        met = [_met(r, cid) for r in rows]
        a = EST.acquisition(grid, met, spec.budget, completed=ph["status"] == "completed",
                            prior=rows[0]["prior"] if rows else 0, cpu=[r["lifetime_train_cpu"] for r in rows],
                            flops=[r["lifetime_flops"] for r in rows])
        a.update(capability=cid, position=ph["k"], condition=st["condition"], seed=st["seed"],
                 replicate=spec.replicate, stream_id=spec.stream_id, learner=st["learner"],
                 stream_at_event=(rows[a["checkpoint_index"]]["stream"] if a["event"] else None))
        out.append(a)
    return out


def frozen_from_continual(unit: dict) -> list:
    """Derived frozen_weights outcomes: the continual learner's phase-start checkpoint on each phase's capability,
    never updated on it: zero-shot if CRIT-B holds there, else censored at the phase budget."""
    spec = unit["spec"]
    out = []
    for ph in unit["phases"]:
        rows = [r for r in unit["rows"] if r["phase"] == ph["k"]]
        if not rows:
            continue
        m = _met(rows[0], ph["capability"])
        a = EST.acquisition([0, int(spec.budget)], [m, False if m is not None else None], spec.budget,
                            completed=True, prior=rows[0]["prior"],
                            cpu=[rows[0]["lifetime_train_cpu"]] * 2, flops=[rows[0]["lifetime_flops"]] * 2)
        a.update(capability=ph["capability"], position=ph["k"], condition="frozen_weights",
                 seed=unit["state"]["seed"], replicate=spec.replicate, stream_id=spec.stream_id,
                 learner=unit["state"]["learner"], derived_from="continual phase-start checkpoint",
                 stream_at_event=None)
        out.append(a)
    return out


def retention_table(unit: dict) -> list:
    """Per (checkpoint, capability): state (estimators.retention_state), E_ret competence and CRIT-B, change class
    against the acquisition checkpoint, relative retention."""
    cond = unit["state"]["condition"]
    caps = unit["spec"].evaluated
    acq_at = {}                 # capability -> (row index of the acquisition checkpoint) in the current lineage
    out = []
    for i, r in enumerate(unit["rows"]):
        if cond in LINEAGE_RESET and r["incremental"] == 0 and r["phase"] > 1:
            acq_at = {}
        for cid in caps:
            c_acq = (r["caps"].get(cid) or {}).get("acq")
            c_ret = (r["caps"].get(cid) or {}).get("ret")
            measured = c_acq is not None and c_acq.get("met") is not None
            newly = False
            if cid not in acq_at and measured and c_acq["met"]:
                acq_at[cid] = i
                newly = True
            acquired_before = cid in acq_at and not newly
            ret_met = None if c_ret is None else c_ret.get("met")
            state = EST.retention_state(measured or (acquired_before and c_ret is not None), acquired_before, newly,
                                        ret_met)
            ch, rel = None, None
            if cid in acq_at and not newly and c_ret is not None:
                a = unit["rows"][acq_at[cid]]["caps"][cid].get("ret")
                if a is not None:
                    ch = EST.change_class(np.asarray(c_ret["per_world"], dtype=np.float64),
                                          np.asarray(a["per_world"], dtype=np.float64),
                                          c_ret["criterion"].get("excess_ci95_hi_min"),
                                          f"{EST.CHANGE['stream_prefix']}/{unit['spec'].stream_id}/"
                                          f"{cond}-s{unit['state']['seed']}/{cid}/{i}")
                    rel = EST.relative_retention(c_ret.get("excess"), a.get("excess"))
            out.append({"row": i, "phase": r["phase"], "stream": r["stream"], "lifetime": r["lifetime"],
                        "checkpoint_id": r["checkpoint_id"], "capability": cid, "state": state,
                        "acquired": cid in acq_at, "competence_ret": None if c_ret is None else c_ret["competence"],
                        "competence_acq": None if c_acq is None else c_acq["competence"],
                        "met_acq": None if c_acq is None else c_acq["met"], "met_ret": ret_met,
                        "excess_ret": None if c_ret is None else c_ret.get("excess"),
                        "change": ch, "relative_retention": rel})
    return out


# ------------------------------------------------------------------------------------------------ transfer
def _units_by(outcomes: list, key: str) -> dict:
    """{key value: {condition: [(seed, replicate, outcome)]}}"""
    out = defaultdict(lambda: defaultdict(list))
    for a in outcomes:
        out[a[key]][a["condition"]].append((a["seed"], a["replicate"], a))
    return out


def transfer_table(outcomes: list, tau: float, r0: float, key: str, n_boot: int = EST.TRANSFER["bootstrap_resamples"]) \
        -> list:
    rows = []
    for kv, by in sorted(_units_by(outcomes, key).items(), key=lambda kv: str(kv[0])):
        if REFERENCE not in by:
            continue
        for cond in sorted(c for c in by if c != REFERENCE):
            units = {REFERENCE: by[REFERENCE], cond: by[cond]}
            full = EST.transfer([p for _, _, p in by[REFERENCE]], [p for _, _, p in by[cond]], tau, r0)
            stream = f"{EST.TRANSFER['stream_prefix']}/{key}/{kv}/{cond}"
            boots = {}
            for name, f in (("estimate", lambda d: EST.transfer(d[REFERENCE], d[cond], tau, r0).get("estimate")),
                            ("lifetime", lambda d: EST.transfer(d[REFERENCE], d[cond], tau, r0).get("lifetime")),
                            ("difference", lambda d: EST.transfer(d[REFERENCE], d[cond], tau, r0).get("difference"))):
                b = EST.crossed_bootstrap(units, f, f"{stream}/{name}", n=n_boot) if full.get("estimable") or \
                    name == "difference" else {"ci95": None, "interval_note": "not estimable"}
                boots[name] = {k: b.get(k) for k in ("ci95", "interval_note", "n_replicates", "n_seeds",
                                                     "n_resamples_used", "method")}
            rows.append({key: kv, "condition": cond, "reference_condition": REFERENCE, **full, "bootstrap": boots})
    return rows


# ------------------------------------------------------------------------------------------------ records
def _phase_start(unit: dict) -> dict:
    return unit["phases"][0]["run_start"]


def _experience(row: dict, unit: dict) -> dict:
    e = row["experience"]
    first = unit["phases"][0]["checkpoints"][0]["experience"]
    return {"run": row["stream_run"], "current_world": e["current_world"], "lifetime": e["lifetime"],
            "prior_environmental": first["prior_environmental"], "pretraining": e.get("pretraining"),
            "worlds": e.get("worlds", [])}


def _compute(row: dict) -> dict:
    c = dict(row["compute"])
    sc = row["stream_compute"]
    c.update(cpu_seconds=sc["cpu"], wall_clock_seconds=sc["wall"],
             training_flops=None, inference_flops=None, planning_flops=c.get("planning_flops"),
             flops_method="stream record: per-phase FLOPs in the phase records; lifetime training + inference FLOPs "
                          "in metrics.lifetime_flops")
    return c


def write_stream_record(unit: dict, ret: list, outcomes: list) -> Path:
    spec, st = unit["spec"], unit["state"]
    path = unit["dir"] / "run_record.jsonl"
    if path.exists():
        path.unlink()                                            # regenerable analysis output
    rs = _phase_start(unit)
    rid = f"{spec.stream_id}-{st['condition']}-s{st['seed']}"
    w = RunRecordWriter(path, rid)
    rows = unit["rows"]
    try:
        w.write("run_start", architecture=rs["architecture"], learner=rs["learner"], learner_seed=rs["learner_seed"],
                run_config={"stream_id": spec.stream_id, "experiment_id": spec.experiment_id,
                            "condition": st["condition"], "development": spec.development,
                            "world_id": f"cl-stream/{spec.stream_id}", "max_transitions": spec.budget * len(spec.order),
                            "spec": spec.to_dict(), "spec_sha256": spec.sha256(), "kind": "continual stream record"},
                environment={"phases": len(spec.order), "n_world_slots": spec.n_world_slots},
                budget_targets=[spec.budget * k for k in range(1, len(spec.order) + 1)],
                experience_prior=rs["experience_prior"], not_measured=not_measured_block(),
                not_measured_status="NOT_MEASURED", source_commit=rs["source_commit"],
                worktree_dirty=rs["worktree_dirty"], versions=rs.get("versions"), hardware=rs.get("hardware"),
                identity=dict(rs.get("identity") or {}, run_id=rid), experiment_id=spec.experiment_id,
                phase="development" if spec.development else "confirmatory", condition=st["condition"],
                track=rs.get("track", "A"),
                world_distribution={"family": "continual stream " + " > ".join(spec.order), "split": "train",
                                    "n_worlds": spec.n_train_worlds * len(spec.order), "development": True},
                discovery_protocol=False, phase_runs=[p["state"]["run_id"] for p in unit["phases"]])
        by_row = defaultdict(list)
        for x in ret:
            by_row[x["row"]].append(x)
        for i, r in enumerate(rows):
            snap = {"experience": _experience(r, unit), "compute": _compute(r)}
            ckid = f"p{r['phase']}-{r['checkpoint_id']}"
            w.write("checkpoint", agent_environment_transitions=r["stream"], checkpoint_sha256=r["checkpoint_sha256"],
                    checkpoint_id=ckid, lifetime_transitions=r["lifetime"], phase_index=r["phase"], **snap)
            for x in by_row[i]:
                cap = capability(x["capability"])
                c_ret = (r["caps"].get(x["capability"]) or {}).get("ret")
                w.write("evaluation", kind="retention", capability_id=x["capability"], checkpoint_id=ckid,
                        at_agent_environment_transitions=r["stream"], evaluation_transitions=0,
                        evaluation_distribution={"family": x["capability"], "split": "development",
                                                 "role": "E_ret (test-same, fresh instances)",
                                                 "n_worlds": None if c_ret is None else c_ret["n_worlds"]},
                        metrics={"competence": x["competence_ret"], "acquired": bool(x["acquired"]),
                                 "retention_state": x["state"], "criterion_met_ret": x["met_ret"],
                                 "criterion_met_acq": x["met_acq"], "competence_acq": x["competence_acq"],
                                 "excess_ret": x["excess_ret"], "relative_retention": x["relative_retention"],
                                 "change_class": None if x["change"] is None else x["change"]["class"],
                                 "change_delta": None if x["change"] is None else x["change"]["delta"],
                                 "change_ci95": None if x["change"] is None else x["change"]["ci95"],
                                 "lifetime_transitions": r["lifetime"], "phase_index": r["phase"],
                                 "metric": cap.metric, "reward_aligned": cap.reward_aligned(spec.signal)},
                        **snap)
        for a in outcomes:
            r = rows[-1]
            snap = {"experience": _experience(r, unit), "compute": _compute(r)}
            t = a["time"]
            w.write("evaluation", kind="transfer", capability_id=a["capability"], condition=a["condition"],
                    at_agent_environment_transitions=(a["stream_at_event"] if a.get("stream_at_event") is not None
                                                      else r["stream"]),
                    evaluation_transitions=0,
                    evaluation_distribution={"family": a["capability"], "split": "development",
                                             "role": "E_acq (val)", "n_worlds": spec.n_acq_worlds},
                    metrics={"acquisition_transitions": int(min(t, a["budget"]) if (not a["event"] and a["completed"])
                                                            else t),
                             "observed_transitions": int(t), "censored": not bool(a["event"]),
                             "zero_shot": a["status"] == "zero_shot", "status": a["status"],
                             "interval": a["interval"], "lifetime_interval": a["lifetime_interval"],
                             "position": a["position"], "prior_transitions": a["prior"], "budget": a["budget"],
                             "completed": a["completed"], "censored_reason": a["censored_reason"],
                             "lifetime_train_cpu_at_event": a["cpu_at_event"],
                             "lifetime_flops_at_event": a["flops_at_event"],
                             "d3_phase_final": a.get("d3_phase_final"),
                             "estimand": "additional real transitions to CRIT-B (checkpoint interval upper end)"},
                    **snap)
        r = rows[-1]
        w.write("run_end", termination_reason=st["status"], status="completed" if st["status"] == "completed"
                else "budget_exhausted", experience=_experience(r, unit), compute=_compute(r))
    finally:
        w.close()
    return path


def write_summary_record(root: Path, experiment_id: str, units: list, tables: dict) -> Path:
    d = root / "analysis" / experiment_id
    d.mkdir(parents=True, exist_ok=True)
    path = d / "run_record.jsonl"
    if path.exists():
        path.unlink()
    u0 = units[0]
    rs = _phase_start(u0)
    last = u0["rows"][-1]
    snap = {"experience": _experience(last, u0), "compute": _compute(last)}
    rid = f"{experiment_id}-transfer-summary"
    w = RunRecordWriter(path, rid)
    try:
        w.write("run_start", architecture=rs["architecture"], learner=rs["learner"], learner_seed=None,
                run_config={"experiment_id": experiment_id, "kind": "continual transfer summary (analysis)",
                            "development": True, "world_id": "cl-summary"},
                environment={}, budget_targets=[], experience_prior=None, not_measured=not_measured_block(),
                not_measured_status="NOT_MEASURED", source_commit=rs["source_commit"],
                worktree_dirty=rs["worktree_dirty"], experiment_id=experiment_id, phase="development",
                condition="summary", track=rs.get("track", "A"),
                world_distribution={"family": "continual summary", "split": "development"},
                discovery_protocol=False)
        for key in ("capability", "position"):
            for t in tables[key]:
                ft = {k: t.get(k) for k in ("estimate", "estimable", "reason", "lifetime", "difference", "rmst_ref",
                                            "rmst_cond", "tau", "r0", "bounds", "at_ceiling", "at_floor",
                                            "median_ratio", "interval_censoring_bracket", "estimator",
                                            "reference_condition", "n_ref", "n_cond")}
                ft["ci95"] = t["bootstrap"]["estimate"]["ci95"]
                ft["ci95_lifetime"] = t["bootstrap"]["lifetime"]["ci95"]
                ft["ci95_difference"] = t["bootstrap"]["difference"]["ci95"]
                ft["interval_note"] = t["bootstrap"]["estimate"].get("interval_note")
                ft["zero_shot_share"] = (t.get("zero_shot_share_cond") or {}).get("rate")
                ft["censored_share"] = (t.get("censored_share_cond") or {}).get("rate")
                ft["censored_share_reference"] = (t.get("censored_share_ref") or {}).get("rate")
                ft["group_by"] = key
                w.write("evaluation", kind="transfer", capability_id=(t[key] if key == "capability"
                                                                      else f"position {t[key]}"),
                        condition=t["condition"], at_agent_environment_transitions=0, evaluation_transitions=0,
                        evaluation_distribution={"family": str(t[key]), "split": "development",
                                                 "n_worlds": units[0]["spec"].n_acq_worlds},
                        metrics={"forward_transfer": ft}, **snap)
        w.write("run_end", termination_reason="analysis", status="completed", **snap)
    finally:
        w.close()
    return path


# ------------------------------------------------------------------------------------------------ determinism
def determinism(units: list) -> dict:
    """Every condition's phase 1 starts from the same recorded initial state, pool and keys: its checkpoint shas
    must be identical across conditions for the same (stream, seed)."""
    groups = defaultdict(dict)
    for u in units:
        p1 = u["phases"][0]
        groups[(u["spec"].stream_id, u["state"]["seed"])][u["state"]["condition"]] = \
            [c["checkpoint_sha256"] for c in p1["checkpoints"]]
    out = {"checked": 0, "identical": 0, "mismatches": []}
    for (sid, seed), by in sorted(groups.items()):
        if len(by) < 2:
            continue
        ref = next(iter(by.values()))
        out["checked"] += 1
        if all(v == ref for v in by.values()):
            out["identical"] += 1
        else:
            out["mismatches"].append({"stream": sid, "seed": seed, "conditions": sorted(by)})
    return out


# ------------------------------------------------------------------------------------------------ driver
def _csv(rows: list, fields: list) -> bytes:
    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=fields, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k) for k in fields})
    return s.getvalue().encode()


def analyse(root, experiment_id: str, n_boot: int = EST.TRANSFER["bootstrap_resamples"], write: bool = True) -> dict:
    root = Path(root)
    units = discover(root, experiment_id)
    if not units:
        raise ValueError(f"no units of {experiment_id} under {root}")
    budgets = {u["spec"].budget for u in units}
    grids = {tuple(u["spec"].targets()) for u in units}
    if len(budgets) != 1 or len(grids) != 1:
        raise ValueError("units of one experiment must share the phase budget and checkpoint grid")
    tau = float(budgets.pop())
    r0 = resolution(units)
    outcomes, ret_all, per_unit = [], [], []
    for u in units:
        acq = acquisitions(u)
        outcomes += acq
        if u["state"]["condition"] == "continual":
            outcomes += frozen_from_continual(u)
        ret = retention_table(u)
        ret_all += [dict(x, condition=u["state"]["condition"], seed=u["state"]["seed"],
                         stream_id=u["spec"].stream_id, unit=f"{u['spec'].stream_id}/{u['state']['condition']}-s"
                                                             f"{u['state']['seed']}") for x in ret]
        per_unit.append((u, ret, acq))
    from .confirm import load_confirmations
    conf = load_confirmations(root, experiment_id)
    d3 = {(c["stream_id"], c["condition"], c["phase"]): c for c in conf if c.get("which") == "phase_final"}
    for a in outcomes:
        c = d3.get((a["stream_id"], a["condition"], a["position"]))
        a["d3_phase_final"] = None if c is None else c.get("verdict")
    tables = {"capability": transfer_table(outcomes, tau, r0, "capability", n_boot),
              "position": transfer_table(outcomes, tau, r0, "position", n_boot)}
    det = determinism(units)
    counts = defaultdict(int)
    for x in ret_all:
        counts[x["state"]] += 1
    change = defaultdict(int)
    for x in ret_all:
        if x["change"] is not None:
            change[x["change"]["class"]] += 1
    summary = {"experiment_id": experiment_id, "development": True, "tau": tau, "r0": r0, "n_units": len(units),
               "units": sorted({f"{u['spec'].stream_id}/{u['state']['condition']}-s{u['state']['seed']}"
                                for u in units}),
               "acquisition": [{k: v for k, v in a.items()} for a in outcomes],
               "transfer": tables, "retention_state_counts": dict(counts), "change_class_counts": dict(change),
               "determinism_phase1": det, "d3_confirmations": conf,
               "lifetime_accounting": [accounting_check(u) for u in units]}
    if write:
        out = root / "analysis" / experiment_id
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        for u, ret, acq in per_unit:
            extra = [a for a in outcomes if a["condition"] == "frozen_weights" and a["stream_id"] ==
                     u["spec"].stream_id and a["seed"] == u["state"]["seed"]] if u["state"]["condition"] == \
                "continual" else []
            write_stream_record(u, ret, acq + extra)
        write_summary_record(root, experiment_id, units, tables)
        atomic_write(out / "summary.json", json.dumps(summary, indent=1, sort_keys=True, default=str).encode(),
                     mode=0o644)
        atomic_write(out / "acquisition.csv", _csv(outcomes, [
            "stream_id", "condition", "seed", "replicate", "capability", "position", "status", "time", "lower",
            "interval", "lifetime_interval", "prior", "budget", "completed", "censored_reason", "cpu_at_event",
            "flops_at_event"]), mode=0o644)
        atomic_write(out / "retention_matrix.csv", _csv(ret_all, [
            "unit", "stream_id", "condition", "seed", "phase", "stream", "lifetime", "checkpoint_id", "capability",
            "state", "acquired", "met_acq", "met_ret", "competence_acq", "competence_ret", "excess_ret",
            "relative_retention"]), mode=0o644)
        atomic_write(out / "determinism.json", json.dumps(det, indent=1).encode(), mode=0o644)
    return summary


def resolution(units: list) -> float:
    """r0: the smallest POSITIVE incremental checkpoint count realised in the experiment (the grid's resolution: a
    checkpoint is taken at the first chunk boundary at or above a target, so r0 >= the first target)."""
    pos = [r["incremental"] for u in units for r in u["rows"] if r["incremental"] > 0]
    return float(min(pos)) if pos else float(units[0]["spec"].resolution())


def accounting_check(unit: dict) -> dict:
    """Lifetime = prior at stream start + sum of the incremental totals of the phases, for conditions that inherit
    prior experience at every boundary; for lineage-resetting conditions, lifetime = the phase's own incremental."""
    phases = unit["phases"]
    rows = unit["rows"]
    prior0 = rows[0]["prior"] if rows else 0
    finals = [[r for r in rows if r["phase"] == p["k"]][-1] for p in phases]
    inc = [f["incremental"] for f in finals]
    ok, expect = True, []
    life = prior0
    for p, f, n in zip(phases, finals, inc):
        inherited = (p["state"].get("operator") or {}).get("prior_inherited", False)
        start = life if inherited else 0
        life = start + n
        expect.append(life)
        ok &= f["lifetime"] == life and f["prior"] == start
    return {"unit": f"{unit['spec'].stream_id}/{unit['state']['condition']}-s{unit['state']['seed']}", "ok": bool(ok),
            "phase_incremental": inc, "lifetime_at_phase_end": [f["lifetime"] for f in finals],
            "expected": expect, "stream_total": rows[-1]["stream"] if rows else 0,
            "stream_total_equals_sum_incremental": bool(rows and rows[-1]["stream"] == sum(inc))}
