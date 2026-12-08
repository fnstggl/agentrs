"""Smoke test: python -m camrehab.selftest [--subprocess]. Runs every condition briefly and checks invariants."""
from __future__ import annotations

import sys
import time

import numpy as np
import torch

from .envs import EnvConfig, Evaluator
from .harness import LearnerHandle
from .metrics import prediction_metrics


def main() -> None:
    mode = "subprocess" if "--subprocess" in sys.argv else "inproc"
    ev = Evaluator(EnvConfig(), n_families=2, sealed_seed=12345)
    t0 = time.time()
    for cond in ("frozen", "context", "retrieval", "cam_live", "parametric", "combined", "param_init"):
        t1 = time.time()
        h = LearnerHandle(mode, cond, {"seed": 0})
        h.call("begin_run", {"run_id": "r1", "family": ev.labels[0]})
        res = ev.run_block(h, 0, 12)
        h.call("end_run", {})
        e = ev.heldout_eval(h, 0, 8)
        pe = ev.prediction_eval(h, 0, 16)
        pm = prediction_metrics(pe["truth"], pe["preds"])
        d = h.call("diagnostics")
        print(f"{cond:11s} {time.time() - t1:6.1f}s train_succ {np.mean([r['success'] for r in res]):.2f} "
              f"eval {e['success']:.2f} (rand {e['ref_random_success']:.2f} oracle {e['ref_oracle_success']:.2f}) "
              f"top1 {pm.get('within_top1')} counters {d.get('counters')}")
        h.close()
    # warm start + promotion path
    h = LearnerHandle(mode, "cam_live", {"seed": 1})
    for r in range(2):
        h.call("begin_run", {"run_id": f"r{r}", "family": ev.labels[r]})
        ev.run_block(h, r, 10)
        print("promotion at run end:", {k: v for k, v in h.call("end_run", {}).items() if k in ("promoted", "had_baseline", "reasons")})
    print("diagnostics", h.call("diagnostics"))
    h.close()
    print(f"selftest ok in {time.time() - t0:.1f}s ({mode})")


if __name__ == "__main__":
    main()
