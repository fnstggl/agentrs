#!/usr/bin/env python
"""WS-OBS SMOKE TEST of the Observatory pipeline on REAL harness records (not an experiment, not evidence).

Runs a few tiny v5-harness runs (benchmarks.runner.FusedRunner with the FrozenEvaluator hook) on ladder level-0
development worlds, so the Observatory can be checked against genuine run-record shapes before WS-EXP's Phase 2
records exist. Everything is written under --out (default /workspace/crucible6-runs/obs/smoke/<stamp>/), which the
deployed service never reads: its telemetry root is the WS-EXP root, so these runs are EXCLUDED from reports/latest.
Every run is labelled: experiment_id OBS-SMOKE-<stamp>, phase "test" (v2 field), run_config.extra.purpose.

    PYTHONPATH=src taskset -c 104-105 python scripts/observatory_smoke.py --max-transitions 20000
    PYTHONPATH=src taskset -c 104-105 python scripts/observatory_report.py --no-historical \
        --out /workspace/crucible6-runs/obs/smoke/<stamp>/reports --telemetry-root /workspace/crucible6-runs/obs/smoke/<stamp>
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

C6 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(C6 / "src"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None)
    ap.add_argument("--runs", default="random:0,ppo:0,ppo:1,frozen:0", help="learner:seed,...")
    ap.add_argument("--max-transitions", type=int, default=20000)
    ap.add_argument("--run-prefix", default="obs-smoke",
                    help="run id prefix; a directory named *smoke* below a telemetry root is skipped by the "
                         "Observatory, so a live watcher check under a test service uses another prefix")
    ap.add_argument("--n-worlds", type=int, default=8)
    ap.add_argument("--pool-size", type=int, default=64)
    ap.add_argument("--pool-source", default="/workspace/crucible6-runs/li/pools",
                    help="read-only source of a cached level-0 pool (copied into --out; never written)")
    a = ap.parse_args(argv)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out = Path(a.out or f"/workspace/crucible6-runs/obs/smoke/{stamp}")
    cache = out / "pools"
    cache.mkdir(parents=True, exist_ok=True)
    src = Path(a.pool_source)
    if src.is_dir():                                     # copy, never write into another workstream's directory
        for p in src.glob("pool-*"):
            shutil.copyfile(p, cache / p.name)
    from crucible6.benchmarks.runner import L1_PPO, FrozenEvaluator, FusedRunner, RunConfig, _level_pool, _pool_sha
    from crucible6.env import VecEnv
    from crucible6.learn.ppo_rnn import PPOHParams
    from crucible6.learners.baselines import FrozenLearner, RandomLearner
    from crucible6.learners.ppo_adapter import RecurrentPPO
    cfg, pool = _level_pool(0, a.pool_size, 2, str(cache))
    fe = VecEnv(cfg, "jax", n_worlds=a.n_worlds, mode="viability", pool=pool, horizon=cfg.horizon,
                order="shuffle").functional()
    fe_eval = VecEnv(cfg, "jax", n_worlds=a.n_worlds, mode="viability", pool=pool, horizon=cfg.horizon,
                     order="sequential").functional()
    hp = PPOHParams(**L1_PPO)
    make = {"random": lambda s: RandomLearner(cfg, s), "frozen": lambda s: FrozenLearner(cfg, s, hp=hp),
            "ppo": lambda s: RecurrentPPO(cfg, s, hp=hp)}
    exp_id = f"OBS-SMOKE-{stamp}"
    results = []
    for item in a.runs.split(","):
        learner, seed = item.split(":")
        seed = int(seed)
        run_id = f"{a.run_prefix}-{learner}-s{seed}-{stamp}"
        ev = FrozenEvaluator(fe_eval, lambda learner=learner, seed=seed: make[learner](seed),
                             eval_set_id="obs-smoke/ladder-L0-train-pool (development; NOT an evaluation set)",
                             path="fused")
        rc = RunConfig(run_id=run_id, out_dir=out / "telemetry" / run_id, max_transitions=a.max_transitions,
                       budgets=(1000, 3000, 10000, 30000, 100000), chunk=1, rollout_steps=hp.n_steps,
                       keep_checkpoints=False, world_id=f"ladder-L0-train-{a.pool_size}", signal_mode="viability",
                       horizon=cfg.horizon, development=True, experiment_id=exp_id,
                       world_distribution={"family": "ladder-L0 (smoke)", "split": "development",
                                           "n_worlds": len(pool), "pool_sha256": _pool_sha(pool)},
                       progress_every_s=5.0,
                       extra={"condition": learner, "phase": "test",
                              "purpose": "WS-OBS smoke test of the Observatory pipeline; NOT an experiment, NOT "
                                         "evidence; excluded from reports/latest"})
        t0 = time.monotonic()
        res = FusedRunner(make[learner](seed), fe, rc, evaluator=ev).run()
        results.append({"run_id": run_id, "record": res["record"], "termination_reason": res["termination_reason"],
                        "wall_s": round(time.monotonic() - t0, 1), "evaluations": len(res["evaluations"])})
        print(json.dumps(results[-1]), flush=True)
    (out / "SMOKE_TEST.json").write_text(json.dumps({"experiment_id": exp_id, "purpose": "WS-OBS smoke test; not "
                                                     "an experiment", "runs": results}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    sys.exit(main())
