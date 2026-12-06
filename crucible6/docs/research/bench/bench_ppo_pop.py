"""Population of independent PPO-RNN learners: pmap(train) over XLA host devices, one agent (own params,
own 64 envs) per device. Usage: XLA_FLAGS=--xla_force_host_platform_device_count=D python bench_ppo_pop.py NUM_ENVS UPDATES LAYER"""
import sys, time, json
sys.path.insert(0, "/workspace/crucible6-work/research/bench")
import jax
from ppo_rnn_nowandb import make_train
N, U, L = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
cfg = dict(ENV_NAME="Craftax-Classic-Symbolic-v1", NUM_ENVS=N, TOTAL_TIMESTEPS=N * 64 * U, LR=2e-4, NUM_STEPS=64,
           UPDATE_EPOCHS=4, NUM_MINIBATCHES=8, GAMMA=0.99, GAE_LAMBDA=0.8, CLIP_EPS=0.2, ENT_COEF=0.01,
           VF_COEF=0.5, MAX_GRAD_NORM=1.0, ACTIVATION="tanh", ANNEAL_LR=True, DEBUG=False, USE_WANDB=False,
           LAYER_SIZE=L, USE_OPTIMISTIC_RESETS=True, OPTIMISTIC_RESET_RATIO=16)
D = jax.local_device_count()
keys = jax.random.split(jax.random.PRNGKey(0), D)
f = jax.pmap(make_train(dict(cfg)))
t0 = time.time(); out = f(keys); jax.block_until_ready(out); tc = time.time() - t0
t0 = time.time(); out = f(keys); jax.block_until_ready(out); tr = time.time() - t0
print(json.dumps(dict(algo="PPO-RNN population (pmap over agents)", agents=D, envs_per_agent=N, layer_size=L,
                      timesteps_total=D * cfg["TOTAL_TIMESTEPS"], compile_plus_first_s=round(tc, 1),
                      run_s=round(tr, 2), sps_total=round(D * cfg["TOTAL_TIMESTEPS"] / tr))), flush=True)
