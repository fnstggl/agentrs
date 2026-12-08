"""WS-N L2 evaluator DEVELOPMENT measurements (development data only): (a) warm throughput of the batched scorer for
the untrained PopLearner(predictive=True, default PPOHParams) at batch sizes 64/128/256 (compile excluded), (b) query
generation per world, (c) an I positive control on the dev eval worlds: a constructed start state (the identifiability
lab experimenter, slot 0, carrying the N13 kit of the target) whose script is REACT x n (the metric must credit the
target's energy; this is a check of the metric, not a baseline)."""
import json, sys, time


def main():
    out = sys.argv[1]
    import numpy as np
    from crucible6 import schema
    from crucible6.env.pool import WorldPool
    from crucible6.evalx.l2 import intake as IN, predictors as PR, queries as Q, rollout as RO, scoring as S
    from crucible6.evalx.l2.isolation import make_batch, write_private
    from crucible6.gen import families4 as F4, identify
    from crucible6.learn import PopLearner, PopulationSpec, PPOHParams
    cfg = F4.family_config("M4-thermal")
    ev = WorldPool.build(cfg, F4.dev_seeds("M4-thermal", 8, tag="l2-n-dev/eval"), workers=1,
                         cache_dir="/workspace/crucible6-runs/l2-n-dev/pools")
    res = {"note": "DEVELOPMENT DATA ONLY (WS-N L2 evaluator build)"}
    t0 = time.perf_counter()
    wq = Q.world_queries(cfg, ev.params[0], ev.states[0], "dev-eval-0", 20261207)
    res["generation_one_world"] = {"seconds": time.perf_counter() - t0, "queries": wq.n_queries}
    PL = PopLearner(cfg, PopulationSpec("independent"), 0, hp=PPOHParams(), predictive=True)
    lp = PR.LearnerPredictor(PL, PL.init())
    pairs = [(fi, p) for fi in range(len(wq.forks)) for p, pl in enumerate(wq.plans) if pl.h == 2]
    bench = {}
    for B in (64, 128, 256):
        sel = (pairs * (B // len(pairs) + 1))[:B]
        hist = [S._history(wq, fi) for fi, _ in sel]
        plans = np.stack([S._plan_array(cfg, wq, fi, p, None) for fi, p in sel])
        for T in (32, 64):
            hh = [(g[-T:], v[-T:]) for g, v in hist]
            t1 = time.perf_counter()
            batch = make_batch(cfg, hh, plans, 2, T)
            t_batch = time.perf_counter() - t1
            lp.predict(batch)                                            # compile
            t1 = time.perf_counter()
            for _ in range(3):
                lp.predict(batch)
            dt = (time.perf_counter() - t1) / 3
            bench[f"B{B}_T{T}"] = {"predict_s": dt, "make_batch_s": t_batch, "queries_per_s": B / (dt + t_batch)}
    res["learner_warm"] = bench
    # I positive control
    ctrl = []
    for wi, (p, s0) in enumerate(zip(ev.params, ev.states)):
        r = identify.targets(cfg, p)[0]
        warm = identify.warm_state(cfg, p, s0)
        sites = identify.lab_sites(cfg, p, warm)
        kit, rel = RO.lab_kit(cfg, p, r)
        s = identify.lab_state(cfg, p, warm, sites[0], kit)
        n = len(rel) // max(1, int(np.asarray(p["rx_reactants"])[r].sum()))
        acc = IN.episode(cfg, p, s, RO.ScriptActor(cfg, 0, [schema.a_react(cfg)] * 4), 4, targets=[r])
        ctrl.append({"world": f"dev-eval-{wi}", "delta_e": int(np.asarray(p["rx_delta_e"])[r]), "sets_in_kit": n,
                     "I": int(acc["I"][0]), "I_gross": int(acc["I_gross"][0]), "intake_all": int(acc["intake_all"][0]),
                     "react_target": int(acc["react_target"][0]), "react_ok": int(acc["react_ok"][0])})
    res["I_positive_control"] = ctrl
    write_private(out, json.dumps(res, indent=1).encode())
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
