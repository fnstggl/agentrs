#!/usr/bin/env python3
"""CAM-REHAB-B1: unified learning operator on the research copy of CAM Live's schedule.

(a) bypass census: CAM's schedule with only the learner's logged path (frequent + per-decision steps) behind the
    operator, every other write path run as CAM runs it; the operator's seal check attributes each write outside it;
(b) governed: every pathway through the operator — bypass detections, transactions per pathway, audit-log chain,
    bitwise equality of the final state with the raw (ungoverned) schedule, wall-clock overhead;
(c) rollback stress: ~30% of all transactions (every pathway type) are rejected after their real proposal; the full
    state (incl. optimiser moments, buffers, auxiliary state and all RNGs) must be bitwise identical to the pre-
    transaction state every time;
(d) undeclared non-persistent buffer write: DecisionTrunk.center_belief on (EU 3A running mean, persistent=False).
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from rehab_b.camsim import CamConfig, CamLearner, RehabWorld, WorldConfig  # noqa: E402
from rehab_b.operator import FnValidator, OperatorError, UndeclaredWriteError, Verdict, verify_log  # noqa: E402
from rehab_b.persistence import cam_checkpoint_loss  # noqa: E402
from rehab_b.runutil import RESULTS, run_cell  # noqa: E402
from rehab_b.sim import Sim  # noqa: E402

EXP = "CAM-REHAB-B1"
SCHED = [0, 1, 2, 3]


def census(seed: int, block: int):
    wc, cc = WorldConfig(), CamConfig()
    L = CamLearner(wc, cc, seed=seed, ema=True)
    S = Sim(L, RehabWorld(wc, seed), seed, mode="census", validate_every=8)
    S.run(SCHED, block)
    rows = {k: {"detections": v["detections"], "entries": sorted(v["entries"])} for k, v in S.census.items()}
    return {"census": rows, "governed_transactions": dict(S.op.stats),
            "cam_checkpoint_would_drop": cam_checkpoint_loss(S.op, L.model)}


def governed(seed: int, block: int):
    wc, cc = WorldConfig(), CamConfig()
    out = {}
    digests = {}
    for mode in ("raw", "governed"):
        L = CamLearner(wc, cc, seed=seed, ema=True)
        S = Sim(L, RehabWorld(wc, seed), seed, mode=mode, validate_every=0)   # (validation side effect: census)
        t0 = time.perf_counter()
        S.run(SCHED, block)
        out[f"seconds_{mode}"] = time.perf_counter() - t0
        if mode == "raw":
            from rehab_b.sim import build_registry
            from rehab_b.operator import StateRegistry  # noqa: F401
            reg = build_registry(L)
        else:
            reg = S.op.registry
            ok, n = verify_log(S.op.log)
            out.update({"stats": dict(S.op.stats), "log_chain_ok": ok, "log_entries": n,
                        "bypass_detected": int(S.op.stats.get("bypass_detected", 0))})
        digests[mode] = {k: v for k, v in reg.digests().items() if not k.startswith("aux:evidence")}
    diff = sorted(k for k in digests["raw"] if digests["raw"][k] != digests["governed"].get(k))
    out["bitwise_equal_to_raw"] = not diff and set(digests["raw"]) == set(digests["governed"])
    out["n_state_entries"] = len(digests["raw"])
    out["differing_entries"] = diff[:20]
    out["overhead_ratio"] = out["seconds_governed"] / out["seconds_raw"]
    return out


class StressSim(Sim):
    """Every call is routed to a rejecting twin of its pathway with probability p_reject; the full state (incl. the
    unsealed python / numpy RNGs) is compared bitwise before vs after each rejected transaction."""

    def __init__(self, *a, p_reject: float = 0.3, **kw):
        super().__init__(*a, **kw)
        self.rs = random.Random(424242)
        self.p = p_reject
        rej = FnValidator("forced_reject", post_fn=lambda op, tx: Verdict(False, "stress test"))
        for name, pw in list(self.op.pathways.items()):
            self.op.declare(name + "__rej", pw.write_set + ("rng:torch",), pw.validators + [rej])
        self.n_rejected = 0
        self.n_bitwise = 0
        self.by_pathway = {}
        self.failures = []

    def call(self, pathway, fn, *a, evidence=None, **kw):
        if self.rs.random() >= self.p:
            return super().call(pathway, fn, *a, evidence=evidence, **kw)
        before = self.op.registry.digests(include_unsealed=True)
        tx = self.op.apply(pathway + "__rej", fn, *a, evidence=evidence, **kw)
        after = self.op.registry.digests(include_unsealed=True)
        self.n_rejected += 1
        same = before == after
        self.n_bitwise += int(same)
        d = self.by_pathway.setdefault(pathway, {"rejected": 0, "bitwise": 0, "changed_before_rollback": 0})
        d["rejected"] += 1
        d["bitwise"] += int(same)
        d["changed_before_rollback"] += int(bool(tx.changed))
        if not same:
            self.failures.append({"pathway": pathway, "diff": sorted(k for k in before if before[k] != after.get(k))[:10]})
        return tx.result


def stress(seed: int, block: int):
    wc, cc = WorldConfig(), CamConfig()
    L = CamLearner(wc, cc, seed=seed, ema=True)
    S = StressSim(L, RehabWorld(wc, seed), seed, mode="governed", validate_every=8)
    S.run(SCHED, block)
    return {"n_rejected": S.n_rejected, "n_bitwise_restored": S.n_bitwise, "by_pathway": S.by_pathway,
            "failures": S.failures[:20], "stats": dict(S.op.stats)}


def center_belief(seed: int, block: int):
    wc, cc = WorldConfig(), CamConfig()
    L = CamLearner(wc, cc, seed=seed)
    L.model.base.trunk.center_belief = True
    S = Sim(L, RehabWorld(wc, seed), seed, mode="governed")
    caught = None
    try:
        S.run(SCHED, block)
    except UndeclaredWriteError as e:
        caught = str(e)[:400]
    loss = cam_checkpoint_loss(S.op, L.model)
    return {"undeclared_write_caught": caught is not None, "message": caught,
            "non_persistent_buffers_dropped_by_cam_checkpoint": loss["non_persistent_buffers"],
            "decisions_before_detection": S.n_decisions}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--block", type=int, default=32)
    args = ap.parse_args()
    torch.set_num_threads(1)
    root = os.path.join(RESULTS, EXP)
    for seed in args.seeds:
        for part, fn in (("census", census), ("governed", governed), ("stress", stress), ("center_belief", center_belief)):
            m = run_cell(os.path.join(root, part, f"seed{seed}"), lambda fn=fn, seed=seed: fn(seed, args.block))
            print(f"[{EXP}] {part} seed{seed}: {'ok' if m is not None else 'FAILED'}", flush=True)


if __name__ == "__main__":
    main()
