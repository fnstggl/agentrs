"""Measure Craftax env-step throughput on CPU (uniform-random actions, vmap over envs, scan over steps).
Usage: python bench_craftax_env.py ENV_NAME NUM_ENVS NUM_STEPS RESET_MODE PAR_MODE
RESET_MODE: auto (gymnax auto-reset: world regenerated every step, select on done)
            optimistic (Craftax_Baselines OptimisticResetVecEnvWrapper, reset_ratio=16)
            none (raw step_env, never reset: pure transition cost)
PAR_MODE: vmap (one XLA CPU device) | pmap (envs split over XLA host devices; set
          XLA_FLAGS=--xla_force_host_platform_device_count=D)"""
import sys, time, json, importlib.util
import jax, jax.numpy as jnp
from craftax.craftax_env import make_craftax_env_from_name

name, N, T, reset_mode, par = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
spec = importlib.util.spec_from_file_location(
    "cb_wrappers", "/workspace/crucible6-work/research/src/Craftax_Baselines/wrappers.py")
cbw = importlib.util.module_from_spec(spec); spec.loader.exec_module(cbw)

ndev = jax.local_device_count() if par == "pmap" else 1
per = N // ndev
base = make_craftax_env_from_name(name, auto_reset=(reset_mode == "auto"))
params = base.default_params
nA = base.action_space(params).n
if reset_mode == "optimistic":
    env = cbw.OptimisticResetVecEnvWrapper(base, num_envs=per, reset_ratio=min(16, per))
else:
    env = cbw.BatchEnvWrapper(base, num_envs=per)

def rollout(rng, state):
    def body(carry, _):
        rng, state = carry
        rng, ka, ks = jax.random.split(rng, 3)
        a = jax.random.randint(ka, (per,), 0, nA)
        obs, state, r, d, info = env.step(ks, state, a, params)
        return (rng, state), (r.sum(), d.sum(), obs.reshape(per, -1)[:, 0].sum())
    (rng, state), outs = jax.lax.scan(body, (rng, state), None, length=T)
    return state, outs

t0 = time.time()
if par == "pmap":
    obs, st = jax.pmap(lambda k: env.reset(k, params))(jax.random.split(jax.random.PRNGKey(0), ndev))
    f = jax.pmap(rollout); keys = jax.random.split(jax.random.PRNGKey(1), ndev)
else:
    obs, st = jax.jit(lambda k: env.reset(k, params))(jax.random.PRNGKey(0))
    f = jax.jit(rollout); keys = jax.random.PRNGKey(1)
st2, outs = f(keys, st); jax.block_until_ready(outs)
compile_s = time.time() - t0
best = 1e9
for rep in range(3):
    t0 = time.time(); st2, outs = f(keys, st2); jax.block_until_ready(outs); best = min(best, time.time() - t0)
print(json.dumps(dict(env=name, num_envs=N, steps_per_env=T, reset=reset_mode, par=par, devices=ndev,
                      obs_dim=int(obs.shape[-1]), episodes_done=int(outs[1].sum()),
                      compile_plus_first_s=round(compile_s, 1), best_s=round(best, 3),
                      sps=round(N * T / best))), flush=True)
