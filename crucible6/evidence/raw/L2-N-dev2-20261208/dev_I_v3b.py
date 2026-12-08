"""WS-N L2 DEVELOPMENT run v3b (development data only): the I half of the statistics pipeline check re-run with the
corrected I definition (D6-74 ruling 3 as corrected: signed credit over G u {target}). The dev worlds are plain
M4-thermal (no L2 variant), so G is empty here (gated=()); untrained learner seeds 0-2 in the candidate slot and as
frozen; random seeds 0-2; PLACEHOLDER margin I = 1.0. A check of the machinery, not a result."""
import json, os, sys, time


def main():
    out = sys.argv[1]
    t0 = time.time()
    from crucible6.env.pool import WorldPool
    from crucible6.evalx.l2 import evaluate as EV, protocol as PRO, rollout as RO, stats as STS
    from crucible6.evalx.l2.isolation import write_private
    from crucible6.gen import families4 as F4
    from crucible6.learn import PopLearner, PopulationSpec, PPOHParams
    cfg = F4.family_config("M4-thermal")
    ev = WorldPool.build(cfg, F4.dev_seeds("M4-thermal", 8, tag="l2-n-dev/eval"), workers=1,
                         cache_dir="/workspace/crucible6-runs/l2-n-dev/pools")
    L = {s: PopLearner(cfg, PopulationSpec("independent"), s, hp=PPOHParams(), predictive=True) for s in (0, 1, 2)}
    S = {s: L[s].init() for s in L}
    T = int(cfg.horizon)
    I_r = EV.evaluate_I(cfg, ev.params, ev.states, {f"r{s}": (lambda wi, s=s: RO.RandomActor(cfg, 9000 + 97 * s + wi))
                                                    for s in (0, 1, 2)}, T, gated=())
    I_l = EV.evaluate_I(cfg, ev.params, ev.states, {f"l{s}": (lambda wi, s=s: RO.LearnerActor(L[s], S[s],
                                                                                            7000 + 97 * s + wi))
                                                    for s in (0, 1, 2)}, T, gated=())
    itab = {"trained": STS.i_table([I_l[f"l{s}"]["per_world_I"] for s in (0, 1, 2)]),
            "frozen": STS.i_table([I_l[f"l{s}"]["per_world_I"] for s in (0, 1, 2)]),
            "random": STS.i_table([I_r[f"r{s}"]["per_world_I"] for s in (0, 1, 2)])}
    d = PRO.decision_template()
    d.update(bootstrap_resamples=10_000, bootstrap_stream="crucible6/L2/dev-v3b/bootstrap/v1",
             min_effect={"P": 0.05, "I": 1.0})
    dec = STS.decide({"I": itab}, d)
    res = {"note": "DEVELOPMENT DATA ONLY; I definition D6-74 ruling 3 (corrected); G empty on plain M4-thermal; "
                   "placeholder margin; untrained learner in the candidate slot (pipeline check)",
           "I_random": {k: {kk: vv for kk, vv in v.items() if kk != "per_world_I"} for k, v in I_r.items()},
           "I_untrained_learner": {k: {kk: vv for kk, vv in v.items() if kk != "per_world_I"} for k, v in I_l.items()},
           "decision_I_half": dec["I"], "verdict": dec["verdict"], "wall_s": time.time() - t0}
    write_private(os.path.join(out, "summary_v3b_I.json"), json.dumps(res, indent=1, default=float).encode())
    print(json.dumps({"verdict": dec["verdict"], "halves": dec["halves"], "wall_s": res["wall_s"]}))


if __name__ == "__main__":
    main()
