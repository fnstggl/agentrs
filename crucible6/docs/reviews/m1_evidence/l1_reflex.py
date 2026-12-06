"""Evaluate unprivileged scripted reflex policies with the exact L1 evaluation pipeline (VecEnv jax + make_evaluator)
on N training-pool worlds (never the sealed set). Track D diagnostics for the review only."""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, "scripts")
import l1_common as C
import jax, jax.numpy as jnp
from crucible6 import schema
from crucible6.env import VecEnv
from crucible6.env.pool import WorldPool
from crucible6.learn import RandomPolicy
from crucible6.learn.base import LearnerBase
from crucible6.learn.train import make_evaluator

cfg = C.CFG
N_WORLDS = int(sys.argv[1]) if len(sys.argv) > 1 else 128
full = WorldPool._load(cfg, Path("/workspace/crucible6-runs/pools"), "b5cc602faaf695d269a9c4cb")
pool = WorldPool(cfg, full.seeds[:N_WORLDS], full.params[:N_WORLDS], full.states[:N_WORLDS], full.summaries[:N_WORLDS])
E = VecEnv(cfg, "jax", n_worlds=len(pool), mode=C.MODE, pool=pool, horizon=C.HORIZON, order="sequential")
fe = E.functional()
K, V = cfg.chemistry.n_species, cfg.view
c = V // 2
REACT, A_N = schema.a_react(cfg), schema.n_actions(cfg)
LA0 = 5 + K                         # vec index of last_action one-hot

class Scripted(LearnerBase):
    trains = False
    def __init__(self, cfg, seed, kind):
        super().__init__(cfg, seed); self.kind = kind; self.name = kind
    def init(self): return {"hidden": self.initial_hidden(self.n_actors)}
    def initial_hidden(self, n): return jnp.zeros((n, 1), jnp.float32)
    def policy_params(self, ls): return {}
    def declared_priors(self): return {"track": "D"}
    def policy_step(self, params, hidden, obs, first, key):
        n = obs["grid"].shape[0]
        vec, grid = obs["vec"], obs["grid"]
        k1, k2 = jax.random.split(key)
        carrying = vec[:, 4] > 0
        last_react = vec[:, LA0 + REACT] > 0.5
        last_ok = vec[:, 2] > 0.5
        front = grid[:, c - 1, c, 3:3 + K]
        has_front = jnp.max(front, -1) > 0
        kfront = jnp.argmax(front > 0, -1).astype(jnp.int32)
        kcarry = jnp.argmax(vec[:, 5:5 + K] > 0, -1).astype(jnp.int32)
        explore = jnp.where(jax.random.uniform(k1, (n,)) < 0.5, jax.random.randint(k2, (n,), 1, 4), 0)
        if self.kind == "react_spam":            # REACT every tick while carrying
            a = jnp.where(carrying, REACT, jnp.where(has_front, 4 + kfront, explore))
        elif self.kind == "react_alternate":     # REACT / WAIT alternating while carrying; drop what does not react
            a = jnp.where(carrying,
                          jnp.where(last_react & ~last_ok, 4 + K + kcarry, jnp.where(last_react, 0, REACT)),
                          jnp.where(has_front, 4 + kfront, explore))
        elif self.kind == "wait":
            a = jnp.zeros((n,), jnp.int32)
        a = a.astype(jnp.int32)
        return hidden, a, jnp.zeros((n,), jnp.float32), jnp.zeros((n,), jnp.float32)

def per_world(ev, metric):
    m = ev["recorded"].astype(np.float64)
    return (ev[metric] * m).sum(axis=(0, 2)) / np.maximum(m.sum(axis=(0, 2)), 1)

res = {}
pols = {"random": (RandomPolicy(cfg, 0), {}), "wait": (Scripted(cfg, 0, "wait"), {}),
        "react_spam": (Scripted(cfg, 0, "react_spam"), {}), "react_alternate": (Scripted(cfg, 0, "react_alternate"), {})}
evs = {}
for name, (L, params) in pols.items():
    t0 = time.time()
    f = make_evaluator(fe, L, C.HORIZON)
    outs = [jax.device_get(f(params, jax.random.PRNGKey(0), jax.random.PRNGKey(777 + k))) for k in range(2)]
    ev = {k: np.stack([np.asarray(o[k]) for o in outs]) for k in outs[0]}
    evs[name] = ev
    res[name] = {m: round(float(per_world(ev, m).mean()), 2) for m in ("ep_len", "ep_energy_in", "ep_energy_net", "ep_react_ok", "ep_return")}
    res[name]["wall_s"] = round(time.time() - t0, 1)
for name in ("react_spam", "react_alternate"):
    for m in ("ep_energy_in", "ep_len"):
        d = per_world(evs[name], m) - per_world(evs["random"], m)
        bt = C.paired_bootstrap(d)
        res[f"{name}_minus_random_{m}"] = {"mean": round(bt["mean"], 2), "ci95": [round(x, 2) for x in bt["ci95"]], "p": bt["p_one_sided"]}
    res[f"{name}_frac_worlds_energy_net_eq_minus_E0"] = float(np.mean(per_world(evs[name], "ep_energy_net") == -cfg.agent_energy_init))
print(json.dumps({"n_worlds": N_WORLDS, "episodes": 2, **res}, indent=1))
