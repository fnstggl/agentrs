#!/usr/bin/env python
"""Scale of the declared count bonus vs the declared signal, on TRAINING worlds only (D6-53 Step 1, for information;
the coefficient does not change): per agent-episode (an agent's first episode in a world: until its death or the
horizon), with uniform random actions and utterances,
  * the total count bonus (learn.count_bonus, beta 0.05, the learner's own observation without message fields),
  * the total extrinsic learner reward (team_intake: mean over the team of intake_energy / 16 per tick),
and the same extrinsic reward under the privileged chemistry oracle (l1_world_diagnostics.oracle_actions; evaluator
side). Learner-reward units throughout.

    m3_bonus_scale.py --level L1i-r --n-worlds 128 --workers 16 --out FILE
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def _oracle(args):
    level, p, s0, seed = args
    import m3_families as MF
    from crucible6 import ref, schema
    from crucible6.env import ladder
    from crucible6.env.signals import signal
    from l1_world_diagnostics import oracle_actions
    cfg = MF.pilot_cfg("F2_assay_novice", level)
    g = np.random.default_rng([int(seed) & 0xFFFFFFFF, 7])
    target = ladder.best_option(cfg, p, s0, None)
    Bw = schema.utter_bandwidth(cfg)
    s = {k: np.array(v, copy=True) for k, v in s0.items()}
    tot = np.zeros(cfg.n_agents)
    for _ in range(cfg.horizon):
        alive = np.asarray(s["agent_alive"]) > 0
        if not alive.any():
            break
        a = oracle_actions(cfg, p, s, target, g)
        s1, _ = ref.step(cfg, p, s, a, np.zeros((cfg.n_agents, Bw), np.int32) if Bw else None)
        tot += np.asarray(signal(np, cfg, "team_intake", s, s1)) * alive
        s = s1
    return tot.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="L1i-r")
    ap.add_argument("--n-worlds", type=int, default=128)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp
    import m3_families as MF
    import m3_pilot as MP
    from crucible6 import schema
    from crucible6.env.pool import WorldPool
    from crucible6.env.vecenv import make_functional_v3
    from crucible6.learn.count_bonus import SimHashCounter
    cfg = MF.pilot_cfg("F2_assay_novice", a.level)
    tr, _ = MP.pools("F2_assay_novice", a.level, val=False)
    n = min(a.n_worlds, len(tr))
    sub = WorldPool(cfg, tr.seeds[:n], tr.params[:n], tr.states[:n], tr.summaries[:n])
    fe = make_functional_v3(cfg, sub, n, "team_intake", cfg.horizon, order="sequential")
    counter = SimHashCounter(schema.obs_shapes(cfg), schema.obs_grid_channels(cfg), schema.obs_vec_fields(cfg), seed=0)
    A, Bw, S, T = cfg.n_agents, schema.utter_bandwidth(cfg), int(cfg.n_symbols), cfg.horizon

    @jax.jit
    def run(key):
        es, obs = fe.reset(jax.random.PRNGKey(0))
        counts, b0 = counter.step(counter.init_counts((n, A)), obs["grid"], obs["vec"], jnp.ones((n, A), bool))

        def tick(c, k):
            es, counts, alive_ep, live = c
            k1, k2 = jax.random.split(k)
            act = jax.random.randint(k1, (n, A), 0, fe.n_actions)
            utt = jax.random.randint(k2, (n, A, Bw), 0, S + 1)
            es2, obs2, r, done, info = fe.step(es, act, utt)
            counts, b = counter.step(counts, obs2["grid"], obs2["vec"], done)
            m = (info["valid"] & alive_ep & live[:, None]).astype(jnp.float32)   # the agent's first episode
            alive_ep = alive_ep & ~info["ep_done"]
            live = live & ~info["world_done"]
            return (es2, counts, alive_ep, live), (b * m, r * m)
        c0 = (es, counts, jnp.ones((n, A), bool), jnp.ones((n,), bool))
        _, (bon, rew) = jax.lax.scan(tick, c0, jax.random.split(key, T))
        return bon.sum(0), rew.sum(0)                                            # [n, A]

    B_, R_ = [], []
    for e in range(2):
        b, r = jax.device_get(run(jax.random.PRNGKey(500 + e)))
        B_.append(np.asarray(b))
        R_.append(np.asarray(r))
    B_, R_ = np.stack(B_), np.stack(R_)
    with mp.get_context("spawn").Pool(a.workers) as pool:
        orc = np.asarray(pool.map(_oracle, [(a.level, sub.params[w], sub.states[w], sub.seeds[w]) for w in range(n)],
                                  chunksize=1))
    out = {"level": a.level, "pool": "training worlds (first %d of the recorded training pool)" % n,
           "units": "learner reward per agent-episode (team_intake: mean over the team of intake / 16 per tick)",
           "random": {"bonus_total_per_agent_episode": float(B_.mean()),
                      "extrinsic_per_agent_episode": float(R_.mean()),
                      "bonus_to_extrinsic_ratio": float(B_.mean() / max(abs(R_.mean()), 1e-9))},
           "oracle": {"extrinsic_per_agent_episode": float(orc.mean())},
           "beta": counter.beta, "n_bits": counter.n_bits}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
