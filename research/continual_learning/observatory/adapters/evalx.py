"""Adapter for PROTOCOL v1 artefacts (src/clr/evalx/PROTOCOL.md §4, CHANGELOG v1.1, writer clr.evalx.runner).

experiments/REGISTRY.jsonl            append-only events {exp_id, version, event, time, git_commit, manifest_sha256, ...}
experiments/<EXP>/manifest.json       DIRECTIVE §32 fields (+ MANIFEST.md for humans)
results/<EXP>/<config>__<seed>/       one cell written by clr.evalx.runner.run_cell:
    R.npz        R_<split> (R_sealed = scored split), R0_<split>, row_end, row_segment, mask_learned, mask_revised,
                 mask_failed, drift_abs/rel/bitwise, acq_lower_bound, chance, learned_row, fresh_diag, fresh_pre
    cell.json    exp_id, label, config, seed info, learner factory, negative_control flag, git state
    metrics.json §5 A-H (evaluator-computed), checks.json, resources.json, env.json, curves.json, events.jsonl
    DONE.json    written last, atomically (FAILED.json when the cell failed)
A cell without DONE.json is never shown as a measured result. Mapping to the observatory model: R = R_sealed with
mask_failed cells set to NaN (evaluator failure = not evaluated); learned_at[i] = first row where mask_learned is true
(never-learned capabilities stay "not yet learned"); revised = mask_revised; time axis = row_end + 1 (events).
"""
from __future__ import annotations

import os

import numpy as np

from ..model import Check, Experiment, Run
from ..prov import ptr
from .families import family


def _latest_events(rows):
    latest = {}
    for r in rows:
        if isinstance(r, dict) and "exp_id" in r:
            latest.setdefault(r["exp_id"], {}).update(r)
    return latest


def _r_key(z):
    for k in ("R_sealed", "R"):
        if k in z:
            return k
    ks = sorted(k for k in z if k.startswith("R_"))
    return ks[0] if ks else None


def load(coll, reg) -> None:
    root = coll.root
    reg_path = "experiments/REGISTRY.jsonl"
    latest = {}
    if os.path.exists(os.path.join(root, reg_path)):
        coll.registry_rows = reg.json(reg_path)
        latest = _latest_events(coll.registry_rows)
    exp_ids = set(latest)
    exp_dir = os.path.join(root, "experiments")
    manifests = set()
    if os.path.isdir(exp_dir):
        for name in os.listdir(exp_dir):
            if os.path.isfile(os.path.join(exp_dir, name, "manifest.json")):
                manifests.add(name)
    res_root = os.path.join(root, "results")
    with_cells = set()
    if os.path.isdir(res_root):
        for name in os.listdir(res_root):
            d = os.path.join(res_root, name)
            if os.path.isdir(d) and any(os.path.isfile(os.path.join(d, c, "R.npz")) for c in os.listdir(d)
                                        if os.path.isdir(os.path.join(d, c))):
                with_cells.add(name)
    for exp_id in sorted(exp_ids | with_cells | manifests):
        info = latest.get(exp_id, {})
        man_rel = f"experiments/{exp_id}/manifest.json"
        man = reg.json(man_rel) if exp_id in manifests else {}
        if exp_id not in exp_ids and exp_id not in with_cells:
            # a manifest written before registration (or a legacy manifest.json): listed, never "measured"
            status = "manifest only (not in REGISTRY.jsonl)"
        else:
            status = str(info.get("event", "no registry event"))
        md_rel = f"experiments/{exp_id}/MANIFEST.md"
        e = Experiment(id=f"P1-{exp_id}", title=str(man.get("title") or man.get("question") or exp_id)[:160],
                       team=str(man.get("team", info.get("team", ""))), kind="protocol-v1",
                       question=str(man.get("question", "")), metric="R_sealed (higher is better; PROTOCOL v1.1 §8)",
                       manifest=md_rel if os.path.exists(os.path.join(root, md_rel)) else (man_rel if man else None),
                       status=status, code_rev=info.get("git_commit") or man.get("git_commit"))
        if man:
            reg.src(man_rel)
        rdir = os.path.join(res_root, exp_id)
        if exp_id in with_cells:
            for cell in sorted(os.listdir(rdir)):
                cd = os.path.join(rdir, cell)
                npz = os.path.join(cd, "R.npz")
                if not os.path.isfile(npz):
                    continue
                if not os.path.exists(os.path.join(cd, "DONE.json")):
                    why = "FAILED.json present" if os.path.exists(os.path.join(cd, "FAILED.json")) else "no DONE.json"
                    e.notes.append(f"cell {cell}: {why} - not shown as a measured result")
                    continue
                rel = os.path.relpath(npz, root)
                z = reg.npz(rel)
                rk = _r_key(z)
                if rk is None:
                    coll.warnings.append(f"{rel}: no R_* array (keys {sorted(z)})")
                    continue
                R = np.asarray(z[rk], float).copy()
                K, T = R.shape
                if "mask_failed" in z:
                    R[np.asarray(z["mask_failed"], bool)] = np.nan
                if "mask_learned" in z:
                    ml = np.asarray(z["mask_learned"], bool)
                    learned_at = np.array([int(np.argmax(ml[:, i])) if ml[:, i].any() else K for i in range(T)])
                else:
                    learned_at = np.arange(T)
                revised = np.asarray(z["mask_revised"], bool) if "mask_revised" in z else None
                cj_rel = os.path.relpath(os.path.join(cd, "cell.json"), root)
                cj = reg.json(cj_rel) if os.path.exists(os.path.join(root, cj_rel)) else {}
                seed_info = cj.get("seed") or {}
                if seed_info.get("kind") == "sealed":
                    seed = cell.rsplit("__", 1)[-1]          # e.g. "sealed0" (the runner's cell label)
                else:
                    seed = str(seed_info.get("seed", cell.rsplit("__", 1)[-1]))
                learner = str(cj.get("config") or cell.rsplit("__", 1)[0])
                res, res_rows = None, None
                rp = os.path.join(cd, "resources.json")
                if os.path.exists(rp):
                    rj = reg.json(os.path.relpath(rp, root))
                    res = rj if isinstance(rj, dict) else (rj[-1] if isinstance(rj, list) and rj else None)
                    if isinstance(rj, list) and len(rj) == K and all(isinstance(x, dict) for x in rj):
                        res_rows = rj
                fam = "negative control" if cj.get("negative_control") else family(learner)
                fd = z.get("fresh_diag")
                run = Run(exp_id=e.id, learner=learner, seed=seed, family=fam, R=R, row_time=np.arange(K),
                          learned_at=learned_at, revised=revised, src=reg.src(rel), ptr=rk,
                          resources_final=res if isinstance(res, dict) else None, resources=res_rows,
                          fresh_diag=np.asarray(fd, float) if fd is not None and np.size(fd) else None)
                run.extras["seed_kind"] = str(seed_info.get("kind", ""))
                if "row_end" in z:
                    run.extras["t_display"] = [int(v) + 1 for v in np.asarray(z["row_end"]).ravel()]
                    run.extras["time_unit"] = "events trained"
                for fn in ("metrics.json", "checks.json", "DONE.json", "cell.json"):
                    p = os.path.join(cd, fn)
                    if os.path.exists(p):
                        run.extras[f"file:{fn}"] = os.path.relpath(p, root)
                        reg.src(run.extras[f"file:{fn}"])
                e.runs.append(run)
                _cell_checks(e, run, reg)
        if not e.runs and exp_id in with_cells:
            e.notes.append("No completed cell yet.")
        coll.add(e)


def _cell_checks(e, run, reg) -> None:
    """Evaluator-side integrity records of one PROTOCOL v1 cell (checks.json, metrics.json). Persistence and batch
    invariance count as claimed guarantees only when the learner declares protected computation (metric A); otherwise
    they are measured properties. The canary leakage test is an evaluator-validity requirement for every cell."""
    scope = f"{run.learner} seed {run.seed}"
    mp0 = run.extras.get("file:metrics.json")
    declared = bool(((reg.json(mp0).get("A") or {}).get("declared")) if mp0 else False)
    cp = run.extras.get("file:checks.json")
    if cp:
        c = reg.json(cp)
        for j, p in enumerate(c.get("persistence") or []):
            o = p.get("outputs") if isinstance(p, dict) else None
            if isinstance(o, dict) and "max_abs" in o:
                e.checks.append(Check(exp_id=e.id, category="fresh-process", name="fresh-process reload: outputs",
                                      scope=scope, src=reg.src(cp), ptr=ptr("persistence", j, "outputs", "max_abs"),
                                      criterion="evaluator flag outputs.bitwise_all", passed=bool(o.get("bitwise_all")),
                                      ptr_flag=ptr("persistence", j, "outputs", "bitwise_all"), claimed=declared))
        can = c.get("canary")
        if isinstance(can, dict) and "p_value" in can:
            e.checks.append(Check(exp_id=e.id, category="state", name="canary leakage test (p-value)", scope=scope,
                                  src=reg.src(cp), ptr=ptr("canary", "p_value"),
                                  criterion="evaluator flag canary.detected must be false",
                                  passed=not bool(can.get("detected")), ptr_flag=ptr("canary", "detected")))
    mp = run.extras.get("file:metrics.json")
    if mp:
        m = reg.json(mp)
        bi = (m.get("B") or {}).get("batch_invariance")
        if isinstance(bi, dict) and "max_abs" in bi:
            e.checks.append(Check(exp_id=e.id, category="bitwise", name="single vs mixed-batch queries max |Δ|",
                                  scope=scope, src=reg.src(mp), ptr=ptr("B", "batch_invariance", "max_abs"),
                                  criterion="evaluator: rows_within_tol == rows (tolerance), bitwise reported "
                                            "separately (rows_bitwise)",
                                  passed=bi.get("rows_within_tol") == bi.get("rows"), claimed=declared))
        a = m.get("A")
        if isinstance(a, dict) and a.get("declared") and "verdict" in a:  # older evalx metrics lack A.verdict (coordinator fix)
            e.checks.append(Check(exp_id=e.id, category="bitwise", name="protected-computation integrity (metric A)",
                                  scope=scope, src=reg.src(mp), ptr=ptr("A", "verdict"),
                                  criterion="evaluator verdict", passed=None))
