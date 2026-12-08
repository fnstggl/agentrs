"""Adapters for legacy Round-1 artefacts without retention matrices: numerical-integrity checks, growth series,
mechanism-discovery series, summary rows (ICL), persisted learner state files.
"""
from __future__ import annotations

import glob
import os

from ..model import Check, Experiment, Series
from ..prov import ptr, resolve_pointer


def _files(root, pattern):
    return sorted(os.path.relpath(p, root) for p in glob.glob(os.path.join(root, pattern)))


def _exp(coll, id, title, team, report=None, manifest=None, question="", notes=None):
    if id in coll.experiments:
        return coll.experiments[id]
    e = Experiment(id=id, title=title, team=team, kind="legacy", report=report, manifest=manifest, question=question)
    e.notes.append("Legacy Round-1 artefact (not registered under PROTOCOL v1); single team unless the reproduction "
                   "index says otherwise.")
    for n in notes or []:
        e.notes.append(n)
    return coll.add(e)


def load_integrity(coll, reg) -> None:
    root = coll.root
    # E-A1: incremental ridge vs joint reference; pre-registered refutation: ridge_f64 relW above tol_f64
    files = _files(root, "results/E-A1/rows_[0-9].json")
    if files:
        e = _exp(coll, "R1-E-A1", "Incremental ridge versus cumulative joint ridge (numerical exactness)",
                 "coordinator", report="results/E-A1/RESULTS.md", manifest="experiments/E-A1/MANIFEST.md",
                 question="Do incremental sufficient-statistic solvers reproduce the joint ridge solution?")
        for rel in files:
            rows = reg.json(rel)
            for j, r in enumerate(rows):
                for solver in ("ridge_f64", "cholrls_f64", "rlsinv_f64", "ridge_f32", "rlsinv_f32"):
                    if f"{solver}_relW" not in r:
                        continue
                    declared = solver == "ridge_f64"
                    passed = None
                    if declared and r.get(f"{solver}_relW") is not None and r.get("tol_f64") is not None:
                        passed = (not r.get(f"{solver}_failed", False)) and r[f"{solver}_relW"] <= r["tol_f64"]
                    e.checks.append(Check(
                        exp_id=e.id, category="drift", name=f"{solver} relative weight error vs joint",
                        scope=f"{solver}", src=reg.src(rel), ptr=ptr(j, f"{solver}_relW"),
                        criterion=("pre-registered: relW <= tol_f64 (same row)" if declared else
                                   "no pass criterion declared for this solver; value shown"),
                        passed=passed, ptr_flag=ptr(j, f"{solver}_failed")))
    # RET-G determinism: fresh-process verifier verdicts per configuration
    rel = "results/retention/determinism.json"
    if os.path.exists(os.path.join(root, rel)):
        e = _exp(coll, "R1-RETG-determinism", "Bitwise determinism across fresh processes and thread counts", "RET-G",
                 report="results/retention/DETERMINISM.md",
                 question="Are analytic predictions bitwise reproducible in a fresh process under changed threads?")
        d = reg.json(rel)
        for cfg, v in d.get("fresh_process_verifier", {}).items():
            if not isinstance(v, dict) or "verdict" not in v:
                continue
            e.checks.append(Check(exp_id=e.id, category="fresh-process", name="fresh-process max |Δ| vs reference",
                                  scope=cfg, src=reg.src(rel), ptr=ptr("fresh_process_verifier", cfg, "max_abs"),
                                  criterion="source verdict field (RETAINED = bitwise)",
                                  passed=v["verdict"] == "RETAINED",
                                  ptr_flag=ptr("fresh_process_verifier", cfg, "verdict"),
                                  claimed=(cfg == "T1")))
    # H3 restart (fresh-process bitwise), H3 per-run audits are attached in load_run_checks
    rel = "proposals/H3/results/restart.json"
    if os.path.exists(os.path.join(root, rel)):
        e = _exp(coll, "R1-H3-restart", "H3 state reload in a fresh process", "ARCH-H3",
                 report="proposals/H3/PROPOSAL.md")
        for j, r in enumerate(reg.json(rel)):
            e.checks.append(Check(exp_id=e.id, category="fresh-process", name="reload max |Δ|",
                                  scope=f"{r.get('learner')} seed {r.get('seed')}", src=reg.src(rel),
                                  ptr=ptr(j, "max_abs_diff"), criterion="source flag all_bitwise",
                                  passed=bool(r.get("all_bitwise")), ptr_flag=ptr(j, "all_bitwise")))
    # X1 restarts
    files = _files(root, "proposals/X1/proto/results/exp1_*_restart_seed*.json")
    if files:
        e = _exp(coll, "R1-X1-restart", "X1 additive-evidence state reload in a fresh process", "ARCH-X1",
                 report="proposals/X1/PROPOSAL.md")
        for rel in files:
            e.checks.append(Check(exp_id=e.id, category="fresh-process", name="reload max |Δ| prediction",
                                  scope=os.path.basename(rel), src=reg.src(rel), ptr=ptr("max_abs_diff"),
                                  criterion="no pass criterion declared in source; value shown", passed=None))
    # X2 exactness checks
    rel = "proposals/X2/proto/results/check_exact.json"
    if os.path.exists(os.path.join(root, rel)):
        e = _exp(coll, "R1-X2-exact", "X2 LACE exactness, order invariance and restart", "ARCH-X2",
                 report="proposals/X2/PROPOSAL.md")
        for j, r in enumerate(reg.json(rel)):
            for flag, val, cat in (("restart_pred_bitwise_equal", "order_invariance_pred_maxabs", "fresh-process"),
                                   ("order_invariance_counts_equal", "order_invariance_pred_maxabs", "state"),
                                   ("ridge_incremental_vs_batch_stats_bitwise", "ridge_lazy_vs_full_maxabs", "bitwise")):
                if flag in r:
                    e.checks.append(Check(exp_id=e.id, category=cat, name=flag.replace("_", " "),
                                          scope=f"seed {r.get('seed')}", src=reg.src(rel), ptr=ptr(j, val),
                                          criterion=f"source flag {flag}", passed=bool(r[flag]),
                                          ptr_flag=ptr(j, flag)))
    # X3 persistence checks
    files = _files(root, "proposals/X3/proto/results/fml_s*_persistence_check.json")
    if files:
        e = _exp(coll, "R1-X3-persistence", "X3 mechanism-library reload in a fresh process", "ARCH-X3",
                 report="proposals/X3/PROPOSAL.md")
        for rel in files:
            d = reg.json(rel)
            e.checks.append(Check(exp_id=e.id, category="fresh-process", name="fresh-process max |Δ| prediction",
                                  scope=os.path.basename(rel), src=reg.src(rel),
                                  ptr=ptr("fresh_process_max_abs_pred_diff"),
                                  criterion="observatory rule: bitwise iff value == 0",
                                  passed=d.get("fresh_process_max_abs_pred_diff") == 0.0))
            e.checks.append(Check(exp_id=e.id, category="residual", name="batch vs incremental max rel. diff",
                                  scope=os.path.basename(rel), src=reg.src(rel),
                                  ptr=ptr("batch_vs_incremental_max_rel_diff"),
                                  criterion="no pass criterion declared in source; value shown", passed=None))
    # H1 exactness + persistence
    rel = "proposals/H1/results/E0_exactness.json"
    if os.path.exists(os.path.join(root, rel)):
        e = _exp(coll, "R1-H1-exactness", "H1 HDAM exactness against joint ridge and reload", "ARCH-H1",
                 report="proposals/H1/PROPOSAL.md")
        for j, r in enumerate(reg.json(rel)):
            e.checks.append(Check(exp_id=e.id, category="residual", name="relative difference vs joint",
                                  scope=f"{r.get('learner')} seed {r.get('seed')}", src=reg.src(rel),
                                  ptr=ptr(j, "rel_diff_vs_joint"),
                                  criterion="no pass criterion declared in source; value shown", passed=None))
        rel6 = "proposals/H1/results/E6_persistence.json"
        if os.path.exists(os.path.join(root, rel6)):
            for j, r in enumerate(reg.json(rel6).get("results", [])):
                for flag in ("reload_bit_identical", "resume_bit_identical", "batch_composition_bit_identical"):
                    if flag in r:
                        e.checks.append(Check(
                            exp_id=e.id, category="fresh-process" if flag != "batch_composition_bit_identical"
                            else "bitwise", name=flag.replace("_", " "), scope=str(r.get("learner")),
                            src=reg.src(rel6), ptr=ptr("results", j, "max_abs_batch_diff")
                            if flag == "batch_composition_bit_identical" else ptr("results", j, "state_file_bytes"),
                            criterion=f"source flag {flag}", passed=bool(r[flag]),
                            ptr_flag=ptr("results", j, flag),
                            claimed=flag != "batch_composition_bit_identical"))
    # H2 fresh-process persistence
    files = _files(root, "proposals/H2/proto/results/persist_s*.json")
    if files:
        e = _exp(coll, "R1-H2-persist", "H2 Protected Slot Memory reload in a fresh process", "ARCH-H2",
                 report="proposals/H2/PROPOSAL.md")
        for rel in files:
            d = reg.json(rel)
            for part in ("facts", "ci"):
                p1 = d.get(part, {}).get("process1", {}) if isinstance(d.get(part), dict) else {}
                for sub, v in p1.items():
                    if isinstance(v, dict) and "bit_identical" in v and "n" in v:
                        e.checks.append(Check(
                            exp_id=e.id, category="fresh-process", name=f"{part}: {sub} bit-identical count",
                            scope=f"{os.path.basename(rel)}", src=reg.src(rel),
                            ptr=ptr(part, "process1", sub, "bit_identical"),
                            criterion="observatory rule: bit_identical == n (same object)",
                            passed=v["bit_identical"] == v["n"]))
    # ICL orthogonality / subspace / retention residuals (E1 rows)
    rel = "results/icl/E1.json"
    if os.path.exists(os.path.join(root, rel)):
        e = _exp(coll, "R1-ICL-E1", "ICL continual linear regression: exactness and orthogonality", "ICL-IMPL",
                 report="results/icl/REPORT.md", manifest="experiments/icl/MANIFEST.md")
        d = reg.json(rel)
        e.code_rev = d.get("git_rev")
        for j, r in enumerate(d.get("rows", [])):
            sc = f"{r.get('variant')} {r.get('dtype')} r*={r.get('r_star')} cond={r.get('cond')} seed {r.get('seed')}"
            for key, cat in (("orth", "orthogonality"), ("retention", "residual"), ("err_w", "drift")):
                if key in r:
                    e.checks.append(Check(exp_id=e.id, category=cat, name=key, scope=sc, src=reg.src(rel),
                                          ptr=ptr("rows", j, key),
                                          criterion=("source flag bound_ok (error within the derived bound)"
                                                     if key == "err_w" and "bound_ok" in r else
                                                     "no pass criterion declared in source; value shown"),
                                          passed=(bool(r["bound_ok"]) if key == "err_w" and "bound_ok" in r else None),
                                          ptr_flag=ptr("rows", j, "bound_ok") if key == "err_w" else ""))


def load_revision_and_projection(coll, reg) -> None:
    root = coll.root
    # IMPL-W revision stream: silent sparse mechanism shifts (genuine environmental change)
    for rel in _files(root, "results/worlds/revision/revision_s*.json"):
        e = _exp(coll, "R1-WORLDS-revision", "Causal-world revision under silent mechanism shifts", "IMPL-W",
                 report="results/worlds/REPORT.md",
                 question="After a silent mechanism shift, does the learner track the new truth while keeping "
                          "the variables that did not change?",
                 notes=["Revision here is genuine environmental change: forgetting the superseded dynamics is the "
                        "desired behaviour. No PROTOCOL v1 revision mask exists in this legacy artefact."])
        d = reg.json(rel)
        seed = (d.get("args") or {}).get("seed", "?")
        for key, lab in (("r2_current_all", "revision.current"), ("r2_old_tasks_stable_vars", "revision.stable_old")):
            for lk, ld in (d.get("learners") or {}).items():
                pt = ld.get("per_task") or []
                xs = [p["t"] + 1 for p in pt if isinstance(p.get(key), (int, float))]
                ys = [p[key] for p in pt if isinstance(p.get(key), (int, float))]
                if xs:
                    e.series.append(Series(exp_id=e.id, kind=lab, label=ld.get("name", lk), x=xs, y=ys,
                                           src=reg.src(rel), ptr=ptr("learners", lk, "per_task"), seed=str(seed),
                                           meta={"x_unit": "tasks", "y_field": key}))
    # IMPL-N projection check: drift of protected outputs under gradient vs displacement projection
    rel = "results/baselines_sanity/projection_check.json"
    if os.path.exists(os.path.join(root, rel)):
        e = _exp(coll, "R1-IMPLN-projection", "Gradient versus final-displacement projection (protected drift)",
                 "IMPL-N", report="results/baselines_sanity/REPORT.md",
                 question="Does projecting the raw gradient or the optimiser's final displacement keep protected "
                          "outputs fixed?")
        for k, v in reg.json(rel).items():
            if isinstance(v, dict) and "drift_protected_inputs" in v:
                e.checks.append(Check(exp_id=e.id, category="drift", name="max drift on protected inputs",
                                      scope=k, src=reg.src(rel), ptr=ptr(k, "drift_protected_inputs"),
                                      criterion="no pass criterion declared in source; value shown", passed=None))


def load_run_checks(coll, reg) -> None:
    """Integrity checks recorded alongside retention runs (H3 audits, H2 probe logs)."""
    for e in coll.experiments.values():
        for run in e.runs:
            if not run.src.path.endswith(".json"):
                continue
            d = reg.json(run.src.path)
            if "audit" in run.extras:
                a = resolve_pointer(d, run.extras["audit"])
                if isinstance(a, dict) and "audit_max_abs" in a:
                    e.checks.append(Check(exp_id=e.id, category="drift",
                                          name="protected-probe max |Δ| (end of stream)",
                                          scope=f"{run.learner} seed {run.seed}", src=run.src,
                                          ptr=run.extras["audit"] + "/audit_max_abs",
                                          criterion="no pass criterion declared in source; value shown", passed=None))
            if "probe_log" in run.extras:
                pl = resolve_pointer(d, run.extras["probe_log"])
                for j, p in enumerate(pl or []):
                    if isinstance(p, dict) and "n_bit_identical" in p and "n_checked" in p:
                        e.checks.append(Check(
                            exp_id=e.id, category="bitwise", name="protected probes bit-identical",
                            scope=f"{run.learner} seed {run.seed} t={p.get('t')}", src=run.src,
                            ptr=run.extras["probe_log"] + f"/{j}/n_bit_identical",
                            criterion="observatory rule: n_bit_identical == n_checked (same record)",
                            passed=p["n_bit_identical"] == p["n_checked"], claimed="bitwise" in run.learner))


def load_facts_probes(coll, reg) -> None:
    """H2 fact streams: only the final row of R is stored (R_final) plus probe logs -> integrity + final scores."""
    files = _files(coll.root, "proposals/H2/proto/results/facts_*.json")
    if not files:
        return
    e = _exp(coll, "R1-H2-facts", "H2 Protected Slot Memory on long fact streams (probe integrity)", "ARCH-H2",
             report="proposals/H2/PROPOSAL.md", notes=["Only the final evaluation row (R_final) is stored, so no "
                                                       "retention heatmap can be drawn for these runs."])
    for rel in files:
        d = reg.json(rel)
        for j, p in enumerate(d.get("probe_log") or []):
            if isinstance(p, dict) and "n_bit_identical" in p:
                e.checks.append(Check(exp_id=e.id, category="bitwise", name="protected probes bit-identical",
                                      scope=f"{d.get('learner')} {os.path.basename(rel)} t={p.get('t')}",
                                      src=reg.src(rel), ptr=ptr("probe_log", j, "n_bit_identical"),
                                      criterion="observatory rule: n_bit_identical == n_checked (same record)",
                                      passed=p["n_bit_identical"] == p["n_checked"],
                                      claimed="bitwise" in str(d.get("learner"))))


def load_growth_and_mechanisms(coll, reg) -> None:
    root = coll.root
    # ICL E4: width/params vs tasks (rank-driven growth)
    rel = "results/icl/E4.json"
    if os.path.exists(os.path.join(root, rel)):
        e = _exp(coll, "R1-ICL-E4", "ICL growth tracks intrinsic rank", "ICL-IMPL", report="results/icl/REPORT.md",
                 manifest="experiments/icl/MANIFEST.md",
                 question="Does ICL representation width track intrinsic rank rather than the number of tasks?")
        d = reg.json(rel)
        e.code_rev = d.get("git_rev")
        for j, r in enumerate(d["rows"]):
            pa = r.get("params_at")
            if isinstance(pa, dict):
                xs = sorted(int(k) for k in pa)
                e.series.append(Series(exp_id=e.id, kind="growth.params", label=f"{r['learner']} r*={r.get('r_star')}",
                                       x=xs, y=[pa[str(k)] for k in xs], src=reg.src(rel), ptr=ptr("rows", j, "params_at"),
                                       seed=str(r.get("seed")), meta={"learner": r["learner"], "r_star": r.get("r_star"),
                                                                      "x_unit": "tasks"}))
    # H2 growth on recurring fact streams: bytes vs experiences and vs novel facts
    for rel in _files(root, "proposals/H2/proto/results/growth_*_s*.json"):
        e = _exp(coll, "R1-H2-growth", "H2 Protected Slot Memory growth on a recurring fact stream", "ARCH-H2",
                 report="proposals/H2/PROPOSAL.md",
                 question="Does storage track novel facts rather than experiences?")
        d = reg.json(rel)
        g = d.get("growth") or []
        if g and "experiences" in g[0]:
            pol = (d.get("args") or {}).get("policy", os.path.basename(rel))
            seed = (d.get("args") or {}).get("seed", "?")
            for key in ("bytes_sparse", "locked"):
                if key in g[0]:
                    e.series.append(Series(exp_id=e.id, kind=f"growth.{key}", label=f"{pol}", x=[r["experiences"] for r in g],
                                           y=[r[key] for r in g], src=reg.src(rel), ptr=ptr("growth"), seed=str(seed),
                                           meta={"x_field": "experiences", "y_field": key, "x_unit": "experiences",
                                                 "novel": [r.get("novel_facts_seen") for r in g]}))
    # worlds mechanism library: learned modules vs true (variant, mechanism) pairs
    for rel in _files(root, "results/worlds/growth/mechlib_s*.json"):
        e = _exp(coll, "R1-WORLDS-mechlib", "Causal-world mechanism library: learned versus true mechanisms", "IMPL-W",
                 report="results/worlds/REPORT.md",
                 question="Does the number of modules track the number of independent mechanisms?",
                 notes=["The library routes with oracle mechanism identities (acc_final_oracle_routing)."])
        d = reg.json(rel)
        rows = d.get("rows") or []
        seed = (d.get("args") or {}).get("seed", "?")
        if rows and "modules" in rows[0]:
            e.series.append(Series(exp_id=e.id, kind="mech.learned_vs_true", label="modules vs true pairs",
                                   x=[r["distinct_var_mech_pairs"] for r in rows], y=[r["modules"] for r in rows],
                                   src=reg.src(rel), ptr=ptr("rows"), seed=str(seed),
                                   meta={"x_field": "distinct_var_mech_pairs", "y_field": "modules"}))
            e.series.append(Series(exp_id=e.id, kind="growth.persistent_bytes", label="persistent bytes vs true pairs",
                                   x=[r["distinct_var_mech_pairs"] for r in rows], y=[r["persistent_bytes"] for r in rows],
                                   src=reg.src(rel), ptr=ptr("rows"), seed=str(seed),
                                   meta={"x_field": "distinct_var_mech_pairs", "y_field": "persistent_bytes",
                                         "x_unit": "true (variant, mechanism) pairs"}))
    # X3 versioned factored mechanism library: modules per segment vs number of true mechanisms
    for rel in _files(root, "proposals/X3/proto/results/main_s*_v2.json"):
        e = _exp(coll, "R1-X3-main", "X3 versioned factored mechanism library: discovery over the stream", "ARCH-X3",
                 report="proposals/X3/PROPOSAL.md",
                 question="Does the library discover the true number of mechanism versions?",
                 notes=["Rule version v2 files only (v1 superseded by the team)."])
        d = reg.json(rel)
        for m, ps in (d.get("per_seg") or {}).items():
            if isinstance(ps, dict) and "modules" in ps:
                e.series.append(Series(exp_id=e.id, kind="mech.modules", label=m, x=list(range(1, len(ps["modules"]) + 1)),
                                       y=ps["modules"], src=reg.src(rel), ptr=ptr("per_seg", m, "modules"),
                                       seed=str(d.get("seed")), meta={"true_ptr": ptr("n_true_mechanisms"),
                                                                      "true": d.get("n_true_mechanisms"),
                                                                      "x_unit": "segments"}))
            if isinstance(ps, dict) and "storage" in ps:
                e.series.append(Series(exp_id=e.id, kind="growth.storage", label=m, x=list(range(1, len(ps["storage"]) + 1)),
                                       y=ps["storage"], src=reg.src(rel), ptr=ptr("per_seg", m, "storage"),
                                       seed=str(d.get("seed")), meta={"x_unit": "segments"}))
    # X3 change detection: false / true spawns
    rel = "proposals/X3/proto/results/check_T4_v2.json"
    if os.path.exists(os.path.join(root, rel)):
        e = _exp(coll, "R1-X3-check", "X3 change-detection audit (false and true spawns)", "ARCH-X3",
                 report="proposals/X3/PROPOSAL.md")
        for j, r in enumerate(reg.json(rel)):
            for key in ("false_spawns", "true_spawns"):
                if key in r:
                    e.series.append(Series(exp_id=e.id, kind=f"mech.{key}", label=key, x=[r.get("tau")], y=[r[key]],
                                           src=reg.src(rel), ptr=ptr(j, key), seed=str(r.get("seed")),
                                           meta={"x_field": "tau"}))


def load_state_files(coll, reg) -> None:
    """Persisted learner state files (resume checkpoints of legacy prototypes)."""
    for pat in ("proposals/X2/proto/results/*/lace_state_s*.npz", "proposals/X3/proto/results/fml_s*_v2.npz"):
        for rel in _files(coll.root, pat):
            coll.state_files.append(reg.src(rel))
