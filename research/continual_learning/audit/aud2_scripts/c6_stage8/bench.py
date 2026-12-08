"""CPU cost per tick / episode / world for the numpy reference backend.
usage: bench.py FAMILY [n_worlds]   (thread count is set by the caller via taskset + OMP_NUM_THREADS)"""
import json
import os
import sys
import time

import numpy as np

from crucible6 import gen, ref, schema
from stage8_proto import family_cfg, learner_obs

name = sys.argv[1]
nw = int(sys.argv[2]) if len(sys.argv) > 2 else 3
cfg = family_cfg(name)
n_act = schema.n_actions(cfg)
Bw = schema.utter_bandwidth(cfg) if getattr(cfg, "m3", None) is not None else 0
out = {"family": name, "threads": os.environ.get("OMP_NUM_THREADS"), "cpus": sorted(os.sched_getaffinity(0)),
       "HxW": [cfg.height, cfg.width], "A": cfg.n_agents, "K": cfg.chemistry.n_species, "R": cfg.chemistry.n_reactions}
gen_s, genadm_s, step_alive, step_all, obs_ms, ep_s, ep_len = [], [], [], [], [], [], []
for i in range(nw):
    seed = 100 + i
    t0 = time.perf_counter(); p = gen.generate(cfg, seed); s0 = gen.initial_state(cfg, p, seed); gen_s.append(time.perf_counter() - t0)
    t0 = time.perf_counter(); p, s0, rep, used = gen.generate_admitted(cfg, seed); genadm_s.append(time.perf_counter() - t0)
    rng = np.random.default_rng(seed)
    # (a) one random-policy episode with observations (what an env step costs a learner loop)
    s = s0; t0 = time.perf_counter(); n = 0
    for t in range(cfg.horizon):
        a = rng.integers(0, n_act, cfg.n_agents).astype(np.int32)
        u = rng.integers(0, cfg.n_symbols + 1, (cfg.n_agents, Bw)).astype(np.int32) if Bw else None
        s, _ = ref.step(cfg, p, s, a, u); learner_obs(cfg, p, s); n += 1
        if not s["agent_alive"].any():
            break
    ep_s.append(time.perf_counter() - t0); ep_len.append(n)
    # (b) raw step cost with all agents alive (WAIT policy, first 128 ticks) and obs cost
    s = s0; w = np.zeros(cfg.n_agents, np.int32); u0 = np.zeros((cfg.n_agents, Bw), np.int32) if Bw else None
    t0 = time.perf_counter()
    for t in range(128):
        s, _ = ref.step(cfg, p, s, w, u0)
    step_alive.append((time.perf_counter() - t0) / 128)
    t0 = time.perf_counter()
    for t in range(32):
        learner_obs(cfg, p, s)
    obs_ms.append((time.perf_counter() - t0) / 32)
    # (c) a full-horizon world run (agents die on the way under WAIT at ~E0/basal ticks)
    s = s0; t0 = time.perf_counter()
    for t in range(cfg.horizon):
        s, _ = ref.step(cfg, p, s, w, u0)
    step_all.append((time.perf_counter() - t0) / cfg.horizon)
f = lambda xs, k=1e3: round(float(np.mean(xs)) * k, 3)
out.update({"generate_ms": f(gen_s), "generate_admitted_s": f(genadm_s, 1), "step_ms_alive": f(step_alive),
            "obs_ms": f(obs_ms), "step_ms_full_horizon": f(step_all), "horizon": cfg.horizon,
            "random_episode_len": ep_len, "random_episode_s": f(ep_s, 1),
            "full_horizon_episode_s_est": round(float(np.mean(step_alive) + np.mean(obs_ms)) * cfg.horizon, 2)})
print(json.dumps(out), flush=True)
