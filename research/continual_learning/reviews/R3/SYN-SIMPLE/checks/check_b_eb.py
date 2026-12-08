"""Post-registration feasibility check B (SYN-SIMPLE): REX (checks/rex2.py) on E-B families, DEV seeds 0-2 only.

Written AFTER the pre-registration freeze (PROGRESS.md: PREREG_FROZEN_DESIGN.md sha256). Uses BENCH's in-process
calibration harness (clr.bench.calibrate: run_episode / summarize / extras / few_shot_eb9) and BENCH's byte-matched
replay sizing (budget_specs + replay_buffer_for_budget, tuned lr/steps from the calibration cells). Not the
independent evaluator, not sealed seeds, no tuning of REX (one fixed configuration: lr 3e-3, steps 4, lam_phi 0.1,
inside the registered grid). Feasibility evidence only [EMP-ours, dev].

    PYTHONPATH=src taskset -c 54 env OMP_NUM_THREADS=1 ... python reviews/R3/SYN-SIMPLE/checks/check_b_eb.py \
        <family> <preset> <arm> [budget_bytes]
arms: rex0, rexc, replay (byte-matched), ridge (byte-matched, BENCH strict sizing, tuned lam), rex0_v0 (REX-0 with
commits disabled = frozen v0 readout)
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch  # noqa: E402

torch.set_num_threads(1)
import clr.bench.calibrate as cal  # noqa: E402
from clr.bench import FAMILIES  # noqa: E402
from rex2 import from_budget  # noqa: E402

OUT = os.path.join(HERE, "out_b")
os.makedirs(OUT, exist_ok=True)
SEEDS = (0, 1, 2)
REX_KW = dict(lr=3e-3, steps=4, lam_phi=0.1)
PRESET_CFG = {("E-B1", "calib"): {}, ("E-B3", "calib"): {}, ("E-B4", "calib"): {}, ("E-B6", "calib"): {},
              ("E-B6", "sparse"): {"shift": "sparse", "out_dim": 3}, ("E-B8", "h1000"): {"n_shifts": 1000,
              "n_new_mech": 8, "p_new": 0.01, "delay_min": 100}, ("E-B8", "h100"): {},
              ("E-B5", "history"): {"level": "history"}, ("E-B5", "noisy"): {"level": "noisy"},
              ("E-B5", "indistinguishable"): {"level": "indistinguishable"}, ("E-B9", "calib"): {},
              ("E-B7", "calib"): {}, ("E-B2", "calib"): {}, ("E-B12", "calib"): {}}

_orig_build = cal.build_learner


def build(spec, dims, seed):
    if spec["name"] in ("rex0", "rexc", "rex0_v0"):
        kind = dims["kind"]
        out = dims["n_classes"] if kind == "classification" else dims["out_dim"]
        kw = dict(REX_KW)
        if spec["name"] == "rex0_v0":
            kw["commit_every"] = 0
        L = from_budget(dims["in_dim"], out, kind, spec["budget"], "rexc" if spec["name"] == "rexc" else "rex0",
                        seed=seed, **kw)
        if L is None:
            raise RuntimeError("REX excluded at this budget")
        return L
    return _orig_build(spec, dims, seed)


cal.build_learner = build      # extras() (E-B8 fresh learner) and few_shot_eb9 resolve this name at call time


def main():
    fam, pre, arm = sys.argv[1], sys.argv[2], sys.argv[3]
    budget = int(sys.argv[4]) if len(sys.argv) > 4 else 2 ** 20
    cfg = dict(PRESET_CFG[(fam, pre)])
    for seed in SEEDS:
        path = os.path.join(OUT, f"{fam}__{pre}__{arm}__B{budget}__s{seed}.json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        try:
            if fam == "E-B12":
                ep = FAMILIES["E-B12"].make({}, seed)
            else:
                ep = FAMILIES[fam].make(cfg, seed)
            dims = cal.dims_of(ep)
            if arm == "replay":
                base = cal.tuned_spec("E-B4" if fam == "E-B12" else fam, "calib" if fam == "E-B12" else pre,
                                      "replay")
                bs = cal.budget_specs(budget, ep.in_dim, ep.out_dim)["replay"]
                spec = {**base, "hidden": bs["hidden"]}
                spec["budget"] = cal.replay_buffer_for_budget(spec, ep, seed, budget)
            elif arm == "ridge":
                base = cal.tuned_spec("E-B4" if fam == "E-B12" else fam, "calib" if fam == "E-B12" else pre,
                                      "ridge")
                spec = {**base, "D": cal.budget_specs(budget, ep.in_dim, ep.out_dim)["ridge"]["D"]}
            else:
                spec = {"name": arm, "budget": budget}
            L = build(spec, dims, seed)
            preq = bool(ep.protocol.get("prequential"))
            run = cal.run_episode(ep, L, prequential=preq, preq_every=max(1, len(ep.train_events) // 2000))
            rec = {"family": fam, "preset": pre, "arm": arm, "budget": budget, "seed": seed, "spec": spec,
                   "summary": cal.summarize(ep, run), "refs": cal.ref_summary(ep),
                   "extras": cal.extras(fam if fam != "E-B12" else "E-B4", ep, run, spec, seed),
                   "persistent_bytes": int(L.resources().get("persistent_bytes", 0)),
                   "resources": cal._jsonable(L.resources()), "wall_s": time.time() - t0}
            if fam == "E-B9":
                rec["extras"].update(cal.few_shot_eb9(ep, L, spec, seed))
            if hasattr(L, "log"):
                rec["gate_tail"] = L.log["gate"][-3:]
                rec["switch_events"] = L.log["switch_events"][:60]
        except Exception:
            rec = {"family": fam, "preset": pre, "arm": arm, "budget": budget, "seed": seed,
                   "FAILED": traceback.format_exc(), "wall_s": time.time() - t0}
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(cal._jsonable(rec), f, indent=1, default=float)
        os.replace(tmp, path)
        s = rec.get("summary", {})
        print(fam, pre, arm, budget, seed, "FAILED" if "FAILED" in rec else
              f"final={s.get('final_mean')} acq={s.get('acq_mean')} forg={s.get('forgetting_mean')} "
              f"novel={s.get('novel_mean')} bytes={rec.get('persistent_bytes')} "
              f"res={ {k: rec['resources'].get(k) for k in ('commits', 'rejects', 'spawns', 'reactivations', 'contexts')} if 'resources' in rec else ''} "
              f"wall={rec['wall_s']:.0f}s", flush=True)
        if "FAILED" in rec:
            print(rec["FAILED"][-1500:], flush=True)


if __name__ == "__main__":
    main()
