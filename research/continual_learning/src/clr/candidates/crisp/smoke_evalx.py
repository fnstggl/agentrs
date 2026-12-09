"""IMPL-B dev-seed SMOKE runs of certgate and CRISP-lite through the independent evaluator (clr.evalx.Evaluator:
separate uid-isolated learner process, mixed / single queries, canaries, kill-and-restart persistence, fresh reference,
integrity of declared units, evaluator-measured bytes). NOT an evaluation: one DEV seed, no registry entry, no sealed
seed, no R5 manifest; EVAL-P5 registers, runs and scores the arms. The purpose is to show that every arm runs
end-to-end in the evaluator on E-B7 / E-B3 and to record what the evaluator's own checks say (persistence, purity,
batch invariance, byte self-report, integrity) plus the learner's per-row monitor.

    cd research/continual_learning
    PYTHONPATH=src taskset -c 98-99 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1 /workspace/venvs/clr/bin/python -m clr.candidates.crisp.smoke_evalx [cell-substring ...]

Writes src/clr/candidates/{crisp,certgate}/smoke/<cell>.json (atomic; finished cells are skipped; a failure writes
<cell>.FAILED.txt).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CAND = os.path.dirname(HERE)
SEED = 0                                     # DEV seed (E-B7 / E-B3 manifests: dev seeds 0-99)
EVAL = {"setting": "task_free", "eval_batch": 64, "single_per_cap": 8, "canaries_per_row": 16,
        "persistence": ["mid", "final"], "fresh_reference": True, "recovery_budget_events": 4, "curve_points": 4}
PRESETS = {"calib": {}, "gap": {"r2": 1.1}, "overlap": {"history_mode": "overlap"}}
X_LAYOUT_EB3 = "[x(4), e(6)]"               # E-B3 calib public_info["x_layout"] (public)


def cells() -> list:
    out = []
    for pre in ("calib", "gap", "overlap"):
        out.append(("certgate", f"eb7-{pre}-certgate", "E-B7", PRESETS[pre], "clr.candidates.certgate:build",
                    {"base": "affine", "cand_width": 64, "min_dev_gain": 0.1}))
        for arm in ("design", "posthoc100"):
            out.append(("crisp", f"eb7-{pre}-crisp-{arm}", "E-B7", PRESETS[pre], f"clr.candidates.crisp:build_{arm}",
                        {"family": "affine"}))
    out.append(("certgate", "eb3-calib-certgate", "E-B3", {}, "clr.candidates.certgate:build",
                {"base": "rf", "base_width": 256, "lam": 1.0, "cand_width": 64, "min_dev_gain": 0.1}))
    for fam in ("concat", "tensor"):
        for arm in ("design", "posthoc100"):
            kw = {"family": fam}
            if fam == "tensor":
                kw["x_layout"] = X_LAYOUT_EB3
            out.append(("crisp", f"eb3-calib-crisp-{arm}-{fam}", "E-B3", {}, f"clr.candidates.crisp:build_{arm}", kw))
    return out


def _j(o):
    if isinstance(o, dict):
        return {str(k): _j(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_j(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return str(o)
    return o


def summarize(rec: dict, met: dict, fam: str) -> dict:
    caps = [c["id"] for c in rec["caps"]]
    Rf = np.asarray(rec["R"]["sealed"], float)[-1]
    groups: dict = {}
    for cid, v in zip(caps, Rf):
        groups.setdefault(cid.split("_")[0], []).append(float(v))
    res = rec["resources"]
    meas = [r.get("evalx_state_bytes") for r in res if isinstance(r.get("evalx_state_bytes"), (int, float))]
    under = [r.get("evalx_underreport", {}).get("status") for r in res if r.get("evalx_underreport")]
    pers = rec["persistence"]
    integ = rec["integrity"]
    unit_ok = [u.get("unchanged_since_registration") and u.get("self_report_matches")
               for chk in integ.get("checks", []) for u in chk.get("units", {}).values()]
    mons = [r.get("monitor") for r in res if isinstance(r.get("monitor"), dict)]
    return {
        "final_sealed_mean_by_group": {k: float(np.mean(v)) for k, v in groups.items()},
        "metrics_C": {k: met["C"].get(k) for k in ("forgetting_mean", "forgetting_worst", "final_mean")
                      if k in met["C"]},
        "metrics_B_batch": met.get("B", {}).get("batch_invariance"),
        "metrics_A_verdict": met.get("A", {}).get("verdict"),
        "flags": met.get("flags"),
        "persistence": [{"row": p.get("row"), "digest_equal": p.get("digest_equal"),
                         "bitwise_all": p.get("outputs", {}).get("bitwise_all")} for p in pers],
        "purity_digest_unchanged_all_rows": all(r.get("purity", {}).get("digest_unchanged", True)
                                                for r in rec["rows"]),
        "single_vs_mixed_bitwise_all_rows": all(r.get("single_vs_mixed", {}).get("bitwise_all", True)
                                                for r in rec["rows"]),
        "max_measured_state_bytes": max(meas) if meas else None,
        "byte_selfreport_status": sorted(set(u for u in under if u)),
        "integrity_units_ok_all_rows": all(unit_ok) if unit_ok else None,
        "integrity_n_unit_checks": len(unit_ok),
        "failures": rec["failures"],
        "learner_last_resources": {k: res[-1].get(k) for k in ("n_regions", "n_local_blocks", "sealed",
                                                               "seal_batch", "box_certificates", "log",
                                                               "admissions", "attempts", "n_families",
                                                               "feature_width", "growth_batches") if k in res[-1]},
        "monitor_per_row": mons,
        "wall_s": rec["wall_s"],
    }


def main(filters: list) -> None:
    from clr.bench import make
    from clr.evalx.evaluator import EvalConfig, Evaluator, LearnerSpec
    from clr.evalx.metrics import compute
    for pkg, name, fam, pre, factory, kw in cells():
        if filters and not any(f in name for f in filters):
            continue
        out_dir = os.path.join(CAND, pkg, "smoke")
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, name + ".json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        try:
            ep = make(fam, pre, SEED)
            eval_seed = int.from_bytes(hashlib.sha256(f"impl-b-smoke|{name}".encode()).digest()[:8], "little")
            rec = Evaluator(ep, LearnerSpec(factory, {**kw, "seed": SEED}), EvalConfig.from_json(EVAL),
                            eval_seed).run()
            met = compute(rec)
            res = {"cell": name, "package": pkg, "family": fam, "preset": pre, "dev_seed": SEED,
                   "factory": factory, "kwargs": kw, "eval": EVAL,
                   "status": "SMOKE (dev seed; not an evaluation; EVAL-P5 scores the arms)",
                   **summarize(rec, met, fam)}
        except Exception:
            with open(os.path.join(out_dir, name + ".FAILED.txt"), "w") as fh:
                fh.write(traceback.format_exc())
            print("FAILED", name, flush=True)
            continue
        tmp = path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(_j(res), fh, indent=1)
        os.replace(tmp, path)
        print(f"{name}: {time.time() - t0:.0f}s groups={ {k: round(v, 3) for k, v in res['final_sealed_mean_by_group'].items()} } "
              f"pers={[p['bitwise_all'] for p in res['persistence']]} bytes={res['max_measured_state_bytes']} "
              f"under={res['byte_selfreport_status']} integ={res['integrity_units_ok_all_rows']} "
              f"flags={[k for k, v in (res['flags'] or {}).items() if v]}", flush=True)


if __name__ == "__main__":
    import torch  # noqa: F401  (imported by clr.bench / evalx paths that expect it; 1 thread)
    torch.set_num_threads(1)
    main(sys.argv[1:])
