"""A miniature m3_pilot-style training job on top of m3_resume.run_training (R2), for tests/test_m3_resume.py.

    python tests/_e12_tiny_job.py OUT [--devices D] [--seed S] [--count-bonus] [--updates N] [--chunk C]
                                      [--ckpt-every K] [--stub-hooks]

It uses the same trainer (make_pop_train), the same carry and the same R2 driver as m3_pilot train, on a 10x10
two-agent world pool of 4 worlds. Exit codes: 0 complete, 3 refused, -9 killed by an E12 hook.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--devices", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--count-bonus", action="store_true")
    ap.add_argument("--updates", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=1)
    ap.add_argument("--ckpt-every", type=int, default=2)
    ap.add_argument("--stub-hooks", action="store_true", help="replace every kill-hook call by a no-op")
    a = ap.parse_args()
    import m3_killhook as KH
    if a.stub_hooks:
        KH.at = lambda stage: None
        KH.partial = lambda stage: None
        KH.chunk_started = lambda expected_s: None
    import jax
    import m3_resume as R
    from crucible6 import gen
    from crucible6.config import M2Config, M3Config, WorldConfig
    from crucible6.env import VecEnv
    from crucible6.env.pool import WorldPool
    from crucible6.learn import PPOHParams, PopLearner, PopulationSpec, make_pop_train, unreplicate
    cfg = WorldConfig(height=10, width=10, n_agents=2, m2=M2Config(), m3=M3Config(bandwidth=2, comm_range=-1))
    seeds = list(range(300, 304))
    ps = [gen.generate(cfg, s) for s in seeds]
    pool = WorldPool(cfg, seeds, ps, [gen.initial_state(cfg, p, s) for p, s in zip(ps, seeds)],
                     [{"seed_requested": s, "seed_used": s, "tries": 1, "rejections": []} for s in seeds])
    D = a.devices
    fe = VecEnv(cfg, "jax", n_worlds=2, mode="team_intake", pool=pool, order="shuffle", horizon=8).functional()
    hp = PPOHParams(n_steps=4, n_minibatches=1, update_epochs=1, hidden=16, conv_channels=4, vec_hidden=8)
    PL = PopLearner(cfg, PopulationSpec("independent"), a.seed, hp=hp, count_bonus=a.count_bonus)
    init, train = make_pop_train(fe, PL, n_steps=4, n_devices=D)
    state_of = (lambda c: c["ls"]) if D == 1 else (lambda c: unreplicate(c))  # noqa: E731
    ident = {"format": "tiny-R2", "seed": a.seed, "devices": D, "count_bonus": a.count_bonus, "updates": a.updates,
             "chunk": a.chunk, "ckpt_every": a.ckpt_every, "pool_seeds": seeds, "learner_header": PL.header(),
             "runtime": R.runtime_identity()}
    try:
        res = R.run_training(Path(a.out), ident, {"tiny": True, "seed": a.seed}, PL, init, train, state_of, PL.init(),
                             jax.random.PRNGKey(a.seed), a.updates, a.chunk, a.ckpt_every, n_devices=D)
    except R.RefusedResume as ex:
        print(f"REFUSED: {ex}", file=sys.stderr, flush=True)
        sys.exit(3)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
