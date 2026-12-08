"""WS-N L2 evaluator DEVELOPMENT run v3 (development data only; nothing registered; D6-74 follow-up).

A. Primary P (P_primary, D6-74 ruling 4) on the 8 dev eval worlds (l2-n-dev/eval): baselines (store from the
   l2-n-dev/train pool, out-v2/store_dev_train.npz) and the UNTRAINED PopLearner(predictive, default PPOHParams) for
   learner seeds 0, 1, 2.
B. Sealed-pool pipeline on THROWAWAY material: split salts + seed salt minted in a temporary directory (never under
   /root/.crucible6_sealed), SAME 4 + NOVEL-PARAM 4 admitted M4-thermal worlds, disjoint from the dev pools; verified
   load with regeneration; the same predictors scored on both splits. The directory is deleted at the end; only
   counts and timings are kept.
C. Statistics pipeline check (l2.stats.decide) with PLACEHOLDER margins (P 0.05, I 1.0) and the untrained learner in
   the candidate slot: a check of the machinery, not a result.
D. Jailed predictor (iso launcher learner role) on one dev world: equality with in-process and throughput.
"""
import json
import os
import shutil
import sys
import tempfile
import time


def main():
    out_dir = sys.argv[1]
    t_all = time.time()
    import numpy as np
    from crucible6.env.pool import WorldPool
    from crucible6.evalx.l2 import evaluate as EV, intake as IN, predictors as PR, rollout as RO, store as ST
    from crucible6.evalx.l2 import protocol as PRO, sealed as SE, stats as STS, queries as Q, scoring as S
    from crucible6.evalx.l2 import jailed as J
    from crucible6.evalx.l2.isolation import private_dir, write_private
    from crucible6.gen import families4 as F4
    from crucible6.learn import PopLearner, PopulationSpec, PPOHParams

    def log(m):
        print(f"[{time.time() - t_all:7.1f}s] {m}", flush=True)

    cfg = F4.family_config("M4-thermal")
    cache = "/workspace/crucible6-runs/l2-n-dev/pools"
    train = WorldPool.build(cfg, F4.dev_seeds("M4-thermal", 8, tag="l2-n-dev/train"), workers=1, cache_dir=cache)
    ev = WorldPool.build(cfg, F4.dev_seeds("M4-thermal", 8, tag="l2-n-dev/eval"), workers=1, cache_dir=cache)
    private_dir(out_dir)
    store = ST.TransitionStore.load("/workspace/crucible6-runs/l2-n-dev/out-v2/store_dev_train.npz")
    learners = {s: PopLearner(cfg, PopulationSpec("independent"), s, hp=PPOHParams(), predictive=True) for s in (0, 1, 2)}
    snaps = {s: PL.init() for s, PL in learners.items()}

    def predictors():
        out = {"uniform": PR.UniformPredictor(), "persistence": PR.PersistencePredictor(),
               "marginal": PR.MarginalPredictor(store, cfg),
               "marginal_conditional": PR.MarginalPredictor(store, cfg, conditional=True),
               "knn": PR.KNNPredictor(store, cfg, k=16)}
        out.update({f"learner_untrained_s{s}": PR.LearnerPredictor(PL, snaps[s]) for s, PL in learners.items()})
        return out
    res = {"note": "DEVELOPMENT DATA ONLY (WS-N L2 evaluator, D6-74 follow-up); placeholders are labelled"}
    # A
    ev_seeds = list(ev.seeds) + list(ev.seeds_used)
    A = EV.evaluate_P(cfg, ev.params, ev.states, [f"dev-eval-{i}" for i in range(len(ev))], predictors(),
                      select_seed=20261207, log=log, sealed_seeds=ev_seeds)
    res["A_dev_eval"] = {"primary": A["summary"]["primary"], "counts": A["summary"]["counts"],
                         "reported": {n: {g: A["summary"]["predictors"][n][g] for g in ("all", "lab/near_gate",
                                                                                         "lab/random",
                                                                                         "random/random")}
                                      for n in A["summary"]["predictors"]},
                         "timing": A["timing"]}
    log("A done")
    # B
    tmp = tempfile.mkdtemp(prefix="l2-throwaway-sealed-", dir="/tmp/claude-0/-workspace/041b8c6f-3695-4bfb-8274-cb7d9bd54777/scratchpad")
    try:
        root = os.path.join(tmp, "l2")
        exp = "dev-throwaway-v3"
        SE.init_splits(exp, root)
        dev_all = {}
        for f in sorted(os.listdir(cache)):
            if f.endswith(".json") and f.startswith("pool-"):
                m = json.load(open(os.path.join(cache, f)))
                dev_all[f] = set(int(s) for s in m.get("seeds_requested", []) + m.get("seeds_used", []))
        excl = {"dev_pools": set().union(*dev_all.values()), "dev_train": set(train.seeds) | set(train.seeds_used)}
        t0 = time.time()
        rec = SE.mint(exp, cfg, {"SAME": 4, "NOVEL-PARAM": 4}, exclude=excl, root=root, workers=8, admit=True,
                      allow_concurrent_training=True, log=log)
        t_mint = time.time() - t0
        t0 = time.time()
        pools, rep = SE.load_verified(exp, cfg, root, registered_commitments=rec["sha256_commitment"], spot_check=2,
                                      workers=4, log=log)
        t_verify = time.time() - t0
        res["B_sealed_pipeline"] = {"mint_s": t_mint, "verify_s": t_verify, "n_worlds": rec["n_worlds"],
                                    "n_seed_walks": rec["n_seed_walks"],
                                    "disjoint_from": {k: v["overlap"] for k, v in rec["disjoint_from"].items()},
                                    "spot_checked": {sp: rep["splits"][sp]["spot_checked_worlds"] for sp in pools}}
        for sp, pool in pools.items():
            r = EV.evaluate_P(pool.cfg, pool.params, pool.states, [f"{sp}-{i}" for i in range(len(pool))],
                              predictors(), select_seed=7_000 + len(sp), log=log,
                              sealed_seeds=list(pool.seeds) + list(pool.seeds_used))
            res["B_sealed_pipeline"][sp] = {"primary": r["summary"]["primary"],
                                            "counts": {g: r["summary"]["counts"][g] for g in ("all", "lab/near_gate",
                                                                                               "lab/random")}}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    log("B done (throwaway sealed directory removed)")
    # C
    names = [f"learner_untrained_s{s}" for s in (0, 1, 2)]
    sm = A["summary"]
    ptab = {"trained": np.vstack([STS.p_table([sm], n) for n in names]),
            "frozen": np.vstack([STS.p_table([sm], n) for n in names])}
    for c in ("persistence", "marginal", "marginal_conditional"):
        ptab[c] = STS.p_table([sm], c)
    T = int(cfg.horizon)
    I_rand = EV.evaluate_I(cfg, ev.params, ev.states, {f"r{s}": (lambda wi, s=s: RO.RandomActor(cfg, 9000 + 97 * s + wi))
                                                          for s in (0, 1, 2)}, T)
    I_learn = EV.evaluate_I(cfg, ev.params, ev.states,
                            {f"l{s}": (lambda wi, s=s: RO.LearnerActor(learners[s], snaps[s], 7000 + 97 * s + wi))
                             for s in (0, 1, 2)}, T)
    itab = {"trained": STS.i_table([I_learn[f"l{s}"]["per_world_I"] for s in (0, 1, 2)]),
            "frozen": STS.i_table([I_learn[f"l{s}"]["per_world_I"] for s in (0, 1, 2)]),
            "random": STS.i_table([I_rand[f"r{s}"]["per_world_I"] for s in (0, 1, 2)])}
    d = PRO.decision_template()
    d.update(bootstrap_resamples=10_000, bootstrap_stream="crucible6/L2/dev-v3/bootstrap/v1",
             min_effect={"P": 0.05, "I": 1.0})
    dec = STS.decide({"P": ptab, "I": itab}, d)
    res["C_stats_pipeline_check"] = {"placeholder_margins": d["min_effect"],
                                     "candidate": "UNTRAINED learner seeds 0-2 (pipeline check, not a result)",
                                     "decision": dec, "I_random": {k: {kk: vv for kk, vv in v.items()
                                                                        if kk != "per_world_I"}
                                                                   for k, v in I_rand.items()}}
    log(f"C done: verdict {dec['verdict']} halves {dec['halves']}")
    # D
    from crucible6.iso.launcher import Cluster
    wq = Q.world_queries(cfg, ev.params[0], ev.states[0], "dev-eval-0", 20261207)
    t0 = time.time()
    with Cluster(cores=list(range(104, 112))) as c:
        jp = J.JailedPredictor(c, learners[0], snaps[0], probe_paths=["/root/.crucible6_sealed", out_dir])
        t_start = time.time() - t0
        tim = {}
        ll = S.score_world(cfg, wq, {"jailed": jp, "in_process": PR.LearnerPredictor(learners[0], snaps[0])},
                           timing=tim)
        fin = jp.close()
    res["D_jailed"] = {"start_s": t_start, "info": jp.info, "queries": wq.n_queries,
                       "seconds": {k: v[0] for k, v in tim.items()},
                       "queries_per_s": {k: v[1] / max(v[0], 1e-9) for k, v in tim.items()},
                       "max_abs_ll_diff": float(np.nanmax(np.abs(ll["jailed"] - ll["in_process"]))),
                       "served": fin["final"]["value"]["served"]}
    log("D done")
    res["wall_s"] = time.time() - t_all
    write_private(os.path.join(out_dir, "summary_v3.json"), json.dumps(res, indent=1, default=float).encode())
    write_private(os.path.join(out_dir, "records_A.json"), json.dumps(A["records"]).encode())
    log("written")


if __name__ == "__main__":
    main()
