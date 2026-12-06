"""Time Craftax_Baselines PPO-RNN (GRU, purejaxrl-style) on CPU, excluding compile.
Usage: python bench_ppo_rnn.py ENV NUM_ENVS NUM_UPDATES LAYER_SIZE"""
import sys, time, json
sys.path.insert(0, "/workspace/crucible6-work/research/bench")
import jax
from ppo_rnn_nowandb import make_train
env, N, U, L = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
cfg = dict(ENV_NAME=env, NUM_ENVS=N, TOTAL_TIMESTEPS=N * 64 * U, LR=2e-4, NUM_STEPS=64, UPDATE_EPOCHS=4,
           NUM_MINIBATCHES=8, GAMMA=0.99, GAE_LAMBDA=0.8, CLIP_EPS=0.2, ENT_COEF=0.01, VF_COEF=0.5,
           MAX_GRAD_NORM=1.0, ACTIVATION="tanh", ANNEAL_LR=True, DEBUG=False, USE_WANDB=False,
           LAYER_SIZE=L, USE_OPTIMISTIC_RESETS=True, OPTIMISTIC_RESET_RATIO=16)
rng = jax.random.PRNGKey(0)
t0 = time.time(); f = jax.jit(make_train(dict(cfg))).lower(rng).compile(); tc = time.time() - t0
t0 = time.time(); out = f(rng); jax.block_until_ready(out); tr = time.time() - t0
print(json.dumps(dict(algo="PPO-RNN(GRU) Craftax_Baselines", env=env, num_envs=N, updates=U, layer_size=L,
                      timesteps=cfg["TOTAL_TIMESTEPS"], compile_s=round(tc, 1), run_s=round(tr, 2),
                      sps=round(cfg["TOTAL_TIMESTEPS"] / tr))), flush=True)
