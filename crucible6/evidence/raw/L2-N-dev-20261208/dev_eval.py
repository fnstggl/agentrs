"""WS-N L2 evaluator DEVELOPMENT run (development data only; nothing sealed, registered or proposed).

Pools (build_pools.py): M4-thermal admitted worlds from development seeds, tag "l2-n-dev/train" (stand-in training
pool) and tag "l2-n-dev/eval" (stand-in for sealed evaluation worlds).
1. Transition store from evaluator rollouts on the TRAINING pool only (the declared random and lab policies), in the
   store format crucible6/l2-transition-store/v1; marginal, conditional marginal and k-NN are fitted on it only.
2. P on the eval pool: default QuerySpec / ForkQuota / Sources; predictors uniform, persistence, marginal,
   marginal_conditional, knn, and an UNTRAINED PopLearner(predictive=True, default PPOHParams) ("frozen").
3. I on the eval pool: random, WAIT-only and the untrained learner's own policy, one episode of cfg.horizon ticks per
   world.
Outputs under out/ (records, summary, timing); SHA256SUMS is written last by the caller.
"""
import json
import os
import sys
import time


def main():
    out_dir = sys.argv[1]
    t_all = time.time()
    import numpy as np
    from crucible6.env.pool import WorldPool
    from crucible6.evalx.l2 import evaluate as EV, intake as IN, predictors as PR, rollout as RO, store as ST
    from crucible6.evalx.l2.isolation import private_dir, write_private
    from crucible6.evalx.l2.spec import DEFAULT_SPEC
    from crucible6.evalx.l2 import queries as Q
    from crucible6.gen import families4 as F4, identify
    from crucible6.learn import PopLearner, PopulationSpec, PPOHParams

    def log(m):
        print(f"[{time.time() - t_all:7.1f}s] {m}", flush=True)

    cfg = F4.family_config("M4-thermal")
    cache = "/workspace/crucible6-runs/l2-n-dev/pools"
    train = WorldPool.build(cfg, F4.dev_seeds("M4-thermal", 8, tag="l2-n-dev/train"), workers=1, cache_dir=cache)
    ev = WorldPool.build(cfg, F4.dev_seeds("M4-thermal", 8, tag="l2-n-dev/eval"), workers=1, cache_dir=cache)
    assert not (set(train.seeds_used) | set(train.seeds)) & (set(ev.seeds_used) | set(ev.seeds))
    private_dir(out_dir)
    learner_roots = ["/workspace/crucible6-runs/l2-n-dev/learner"]          # none used; declared for the guard

    # 1. the training-pool transition store (dev: evaluator rollouts with the declared policies)
    t0 = time.time()
    b = ST.StoreBuilder(cfg, "l2-n-dev/train", train.seeds_used, "WS-N dev: evaluator rollouts (random T=96, lab "
                        "T=64 x sites x preheats x ramps) on the l2-n-dev/train pool")
    for wi, (p, s0) in enumerate(zip(train.params, train.states)):
        r = identify.targets(cfg, p)[0]
        tr = RO.random_trajectory(cfg, p, s0, 1000 + wi, 96)
        b.add_episode(tr.obs["grid"], tr.actions, wi)
        for tr in RO.lab_trajectories(cfg, p, s0, r, 64):
            b.add_episode(tr.obs["grid"], tr.actions, wi, slots=tr.query_slots)
    store = b.build()
    ST.assert_training_only(store, list(ev.seeds) + list(ev.seeds_used))
    write_private(os.path.join(out_dir, "store_dev_train.npz"), store.to_bytes(), learner_roots)
    log(f"store: {len(store)} transitions in {time.time() - t0:.1f} s")

    # 2. P
    PL = PopLearner(cfg, PopulationSpec("independent"), 0, hp=PPOHParams(), predictive=True)
    ls = PL.init()
    preds = {"uniform": PR.UniformPredictor(), "persistence": PR.PersistencePredictor(),
             "marginal": PR.MarginalPredictor(store, cfg), "marginal_conditional": PR.MarginalPredictor(
                 store, cfg, conditional=True), "knn": PR.KNNPredictor(store, cfg, k=16),
             "learner_untrained": PR.LearnerPredictor(PL, ls, "learner_untrained")}
    aliases = [f"dev-eval-{i}" for i in range(len(ev))]
    res = EV.evaluate_P(cfg, ev.params, ev.states, aliases, preds, select_seed=20261207, log=log,
                        sealed_seeds=list(ev.seeds) + list(ev.seeds_used))
    log("P done")
    # 3. I
    T = int(cfg.horizon)
    actors = {"random": lambda wi: RO.RandomActor(cfg, 5000 + wi), "wait": lambda wi: IN.WaitActor(cfg),
              "learner_untrained": lambda wi: RO.LearnerActor(PL, ls, 7000 + wi)}
    t0 = time.time()
    ires = EV.evaluate_I(cfg, ev.params, ev.states, actors, T)
    log(f"I done in {time.time() - t0:.1f} s")
    meta = {"note": "DEVELOPMENT DATA ONLY (WS-N L2 evaluator build); not sealed, not registered, not evidence",
            "family": "M4-thermal", "train_pool": {"tag": "l2-n-dev/train", "seeds_used": train.seeds_used},
            "eval_pool": {"tag": "l2-n-dev/eval", "n_worlds": len(ev)}, "spec": DEFAULT_SPEC.to_dict(),
            "spec_digest": DEFAULT_SPEC.digest(), "quota": Q.ForkQuota().__dict__,
            "sources": {k: (list(v) if isinstance(v, tuple) else v) for k, v in Q.Sources().__dict__.items()},
            "store": {k: v for k, v in store.header.items() if k != "pool"} | {"n": len(store)},
            "learner": {"class": "PopLearner(predictive=True)", "hparams": PPOHParams().to_dict(), "trained": False},
            "I_horizon": T, "wall_s": round(time.time() - t_all, 1)}
    write_private(os.path.join(out_dir, "summary.json"), json.dumps(
        {"meta": meta, "P": res["summary"], "timing": res["timing"], "I": ires}, indent=1).encode(), learner_roots)
    write_private(os.path.join(out_dir, "records.json"), json.dumps(res["records"]).encode(), learner_roots)
    log("written")


if __name__ == "__main__":
    main()
