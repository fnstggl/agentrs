"""Backward compatibility of the k-episode trial option and the evaluator-event option (lead requests, 2026-12-08):
with the defaults (trial_episodes = 1, no evaluator events) and with events switched on, VecEnv (jax backend, v1 and v3 functional paths) produces bit-identical observations, rewards,
done flags and info to the code before the option existed.

GOLDEN holds sha256 digests of 300-step streams computed with exactly `stream_digest` below on the pre-change source
(git archive 8004e13fb crucible6/src, the c6/li-1 base; env / jaxb / gen / ref identical to origin/feat at the time)
in the crucible venv (jax 0.12.1) on CPU. The streams cross many world resets (horizon 12) and pool cycling (shuffle
order), with random actions and utterances from fixed keys.
"""
import hashlib

import numpy as np
import pytest

GOLDEN = {
    "v1": "590b9571f8f564076502dfae0ea41c94ac7140f2d4ffd5cd98a3de3df0bd28e4",
    "v3": "e0bee09b85b19124c8e3cc2d12129ab17968867d8d0401d399bd9633f3bc68ea",
}
N_STEPS = 300


def _cfg(kind):
    from crucible6.config import M2Config, M3Config, WorldConfig
    if kind == "v1":
        return WorldConfig(height=12, width=12, n_agents=3, n_sources=3, horizon=12)
    return WorldConfig(height=10, width=10, n_agents=3, n_sources=2, horizon=12, m2=M2Config(), m3=M3Config())


def stream_digest(kind: str, n_steps: int = N_STEPS, **vecenv_kw) -> str:
    import jax
    from crucible6 import schema
    from crucible6.env import VecEnv
    from crucible6.env.pool import WorldPool
    cfg = _cfg(kind)
    pool = WorldPool.build(cfg, [21, 22, 23, 24], workers=1)
    E = VecEnv(cfg, "jax", n_worlds=3, mode="viability", pool=pool, horizon=cfg.horizon, order="shuffle", **vecenv_kw)
    h = hashlib.sha256()

    def put(x):
        a = np.ascontiguousarray(np.asarray(x))
        h.update(str(a.dtype).encode() + str(a.shape).encode())
        h.update(a.tobytes())

    obs = E.reset(jax.random.PRNGKey(5))
    for k in sorted(obs):
        put(obs[k])
    key = jax.random.PRNGKey(6)
    Bw = schema.utter_bandwidth(cfg)
    for _ in range(n_steps):
        key, k1, k2 = jax.random.split(key, 3)
        a = np.asarray(jax.random.randint(k1, (3, cfg.n_agents), 0, schema.n_actions(cfg)), np.int32)
        if Bw:
            u = np.asarray(jax.random.randint(k2, (3, cfg.n_agents, Bw), 0, cfg.n_symbols + 1), np.int32)
            obs, r, done, info = E.step(a, u)
        else:
            obs, r, done, info = E.step(a)
        for k in sorted(obs):
            put(obs[k])
        put(r)
        put(done)
        for k in sorted(info):
            if k != "ev":                        # the evaluator-side event stream is checked separately
                put(info[k])
    return h.hexdigest()


@pytest.mark.parametrize("kind", ["v1", "v3"])
def test_default_vecenv_stream_is_bit_identical_to_pre_trial_code(kind):
    assert stream_digest(kind) == GOLDEN[kind]
    assert stream_digest(kind, trial_episodes=1) == GOLDEN[kind]
    assert stream_digest(kind, n_steps=40, trial_episodes=2) != stream_digest(kind, n_steps=40)   # sensitive


def test_evaluator_events_do_not_perturb_the_world_stream():
    """Switching the evaluator-side event stream on leaves observations, rewards, done flags and info bit-identical
    to the pre-change code (v1 worlds, the stream's scope)."""
    from crucible6.benchmarks.evaluator_stream import provenance_observer
    assert stream_digest("v1", step_observer=provenance_observer(_cfg("v1"))) == GOLDEN["v1"]


if __name__ == "__main__":                       # python tests/test_v5_vecenv_golden.py  (prints the digests)
    import json
    print(json.dumps({k: stream_digest(k) for k in ("v1", "v3")}))
