#!/usr/bin/env python3
"""CAM-REHAB-B2: evidence-aware updates — gating vs weighting vs step-size strategies, per-update held-out effect by
target class. Manifest: experiments/CAM-REHAB-B2/MANIFEST.md. Resumable per (regime, strategy, seed) cell.

  PYTHONPATH=src taskset -c 103 /workspace/venvs/clr/bin/python cam_rehab/B/scripts/exp_b2_evidence.py \
      --regime sparse --seeds 0 1 2 3 4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from rehab_b.analytic_head import FeatureSnapshot  # noqa: E402
from rehab_b.camsim import CamConfig, CamLearner, RehabWorld, WorldConfig, core_stable_rank, eval_panel  # noqa: E402
from rehab_b.evidence import UpdatePolicy  # noqa: E402
from rehab_b.runutil import RESULTS, run_cell, t_interval, write_json, write_jsonl  # noqa: E402
from rehab_b.sim import Sim, summarise_updates  # noqa: E402

EXP = "CAM-REHAB-B2"
REGIMES = {"sparse": 0.02, "dense": 0.3}
STRATEGIES = ("cam", "gate_info", "gate_gradnorm", "scale_lr_info", "weight_targets", "sgd", "verified_only")
FAMILIES = (0, 1, 2, 3)
TAU = 1e-3


def make(seed: int, regime: str, strategy: str, sgd_lr: float):
    wc = WorldConfig(q_obj=REGIMES[regime])
    cc = CamConfig()
    if strategy == "sgd":
        cc.lr_experiential = cc.lr_heads = sgd_lr
    L = CamLearner(wc, cc, seed=seed)
    if strategy == "sgd":
        gp = L.groups()
        L.optimizers = {k: torch.optim.SGD(gp[k], lr=sgd_lr) for k in ("experiential", "heads")}
    W = RehabWorld(wc, seed)
    return wc, cc, L, W


def run_one(seed: int, regime: str, strategy: str, block: int, sgd_lr: float, gate_q: float = None,
            per_update_eval: bool = True, families=FAMILIES, n_panel: int = 12):
    wc, cc, L, W = make(seed, regime, strategy, sgd_lr)
    panel = W.panel(seed, n_panel, FAMILIES)
    ref = FeatureSnapshot(L.model, "reference-v0")               # frozen reference features for information
    pol = UpdatePolicy("cam" if strategy in ("cam", "sgd", "verified_only") else strategy, tau=TAU,
                       gate_quantile=gate_q)
    if strategy == "verified_only":
        pol.name = "verified_only"
    S = Sim(L, W, seed, mode="raw", policy=pol, panel=panel, per_update_eval=per_update_eval, ref_snapshot=ref)
    e0 = eval_panel(L.model, panel)
    e0.pop("phi")
    sr0 = core_stable_rank(L.model)
    t0 = time.time()
    S.run(list(families), block)
    e1 = eval_panel(L.model, panel)
    e1.pop("phi")
    learn = [r for r in S.updates if r.get("pathway") in ("per_decision", "frequent")]
    skipped = [r for r in learn if not r.get("applied", True)]
    return S, {"initial": e0, "final": e1, "stable_rank_core": [sr0, core_stable_rank(L.model)],
               "by_class": summarise_updates(S.updates),
               "n_learning_updates": len(learn), "n_skipped": len(skipped),
               "skip_fraction": len(skipped) / max(1, len(learn)),
               "class_counts": {c: sum(1 for r in learn if r["class"] == c) for c in ("verified", "bootstrapped", "near_zero")},
               "step_len_exp_by_class": {c: float(sum(r.get("delta_exp", 0.0) for r in learn if r["class"] == c))
                                         for c in ("verified", "bootstrapped", "near_zero")},
               "lcl_y_mean": float(np.nanmean([r["y_mean"] for r in learn if r["pathway"] == "per_decision"
                                               and r.get("y_mean") is not None] or [np.nan])),
               "train_seconds": time.time() - t0, "regime": regime, "strategy": strategy, "seed": seed,
               "block": block, "sgd_lr": sgd_lr if strategy == "sgd" else None, "gate_quantile": gate_q, "tau": TAU}


def pilot_sgd(out_root: str, lrs=(0.01, 0.03, 0.1, 0.3)) -> float:
    """Pre-registered pilot: seed 99 (not an evaluation seed), sparse regime, 2 families x 48 decisions."""
    res = {}
    for lr in lrs:
        cell = os.path.join(out_root, "pilot_sgd_lr", f"lr{lr}")

        def fn(lr=lr):
            S, m = run_one(99, "sparse", "sgd", 48, lr, per_update_eval=False, families=(0, 1))
            return {"final_kl": m["final"]["kl"], "lr": lr}
        m = run_cell(cell, fn)
        t_wait = time.time()
        while m is None and time.time() - t_wait < 3600:      # locked by the other worker: wait for its result
            time.sleep(20)
            if os.path.exists(os.path.join(cell, "DONE.json")):
                m = run_cell(cell, fn)
            elif not os.path.exists(os.path.join(cell, "LOCK")):
                m = run_cell(cell, fn)
        if m is None:
            raise RuntimeError(f"SGD pilot cell {cell} did not complete: the pre-registered choice cannot be made")
        res[lr] = m["final_kl"]
    best = min(res, key=res.get)
    write_json(os.path.join(out_root, "pilot_sgd_lr", "choice.json"), {"kl_by_lr": res, "chosen": best})
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", default="sparse", choices=list(REGIMES))
    ap.add_argument("--strategies", nargs="*", default=list(STRATEGIES))
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--block", type=int, default=64)
    args = ap.parse_args()
    torch.set_num_threads(1)
    root = os.path.join(RESULTS, EXP)
    sgd_lr = pilot_sgd(root) if "sgd" in args.strategies else None
    for seed in args.seeds:
        for strat in args.strategies:
            cell = os.path.join(root, args.regime, strat, f"seed{seed}")
            gate_q = None
            if strat == "gate_gradnorm":
                gi = os.path.join(root, args.regime, "gate_info", f"seed{seed}", "metrics.json")
                if not os.path.exists(gi):
                    print(f"[skip] {cell}: needs gate_info of the same seed first", flush=True)
                    continue
                with open(gi) as f:
                    gate_q = json.load(f)["skip_fraction"]

            def fn(seed=seed, strat=strat, gate_q=gate_q):
                S, m = run_one(seed, args.regime, strat, args.block, sgd_lr, gate_q)
                write_jsonl(os.path.join(cell, "updates.jsonl"), S.updates)
                return m
            t0 = time.time()
            m = run_cell(cell, fn)
            if m is not None:
                print(f"[{EXP}] {args.regime} {strat} seed{seed}: final kl {m['final']['kl']:.4f} "
                      f"(init {m['initial']['kl']:.4f}) skip {m['skip_fraction']:.2f} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
