"""Minimal self-contained recipe: seeded C6 world -> random rollout (learner sees obs only) -> independent replay
verification (+ invariants) -> exact prediction-query scoring (C6 L2 evaluator) on CPU, numpy reference backend."""
import json
import numpy as np
from crucible6 import gen, ref, schema
from crucible6.config import WorldConfig
from crucible6.env import observe
from crucible6.env.public import public_params, sensing_v3
from crucible6.env.signals import intake_energy
from crucible6.gen.families4 import family_config
from crucible6.kernel.canon import state_hash, params_hash

cfg = family_config("M4-thermal")                 # v4 world: 12x12, 2 agents, K=6, R<=4, view 7; or WorldConfig()
SEED = 1

# ---- simulator side: generate + admit (N13 identifiability gate on), keep params hidden
params, s0, report, seed_used = gen.generate_admitted(cfg, SEED)
obs_of = lambda s: observe(np, cfg, public_params(params), s, sensing=sensing_v3(cfg, params, s))  # learner view
Bw = schema.utter_bandwidth(cfg)

# ---- learner loop (random policy); the learner gets obs (+ a declared reward) only
rng, s, log = np.random.default_rng(0), s0, []
obs = obs_of(s)
for t in range(cfg.horizon):
    a = rng.integers(0, schema.n_actions(cfg), cfg.n_agents).astype(np.int32)
    s, ev = ref.step(cfg, params, s, a, np.zeros((cfg.n_agents, Bw), np.int32))
    log.append(a)
    obs, reward = obs_of(s), s["agent_last_denergy"] / 16.0
    if not s["agent_alive"].any():
        break
claimed = {"tick": int(s["tick"]), "energy": s["agent_energy"].tolist(), "hash": state_hash(s, cfg)}

# ---- independent verifier: rebuild from (cfg json, seed_used) only, replay the action log, check invariants
def verify(cfg_json, seed_used, actions, claimed):
    c = WorldConfig.from_json(cfg_json)
    p = gen.generate(c, seed_used); x0 = gen.initial_state(c, p, seed_used); x = x0
    for a in actions:
        x, _ = ref.step(c, p, x, a, np.zeros((c.n_agents, schema.utter_bandwidth(c)), np.int32))
        assert ref.invariants(c, p, x0, x)["ok"], "conservation / structure invariant violated"
    got = {"tick": int(x["tick"]), "energy": x["agent_energy"].tolist(), "hash": state_hash(x, c)}
    return got == claimed, got

ok, got = verify(cfg.to_json(), seed_used, log, claimed)
print(json.dumps({"seed_used": seed_used, "params_hash": params_hash(params, cfg)[:16], "ticks": len(log),
                  "obs": {k: list(v.shape) for k, v in obs.items()}, "verified": ok, "state_hash": got["hash"][:16]}))

# ---- exact prediction queries (contract v4 7.2): predictors see only LearnerQueryBatch; truth = forked true world
from crucible6.evalx.l2 import evaluate as EV, predictors as PR
res = EV.evaluate_P(cfg, [params], [s0], ["w0"], {"uniform": PR.UniformPredictor(),
                                                  "persistence": PR.PersistencePredictor()}, select_seed=7)
print(json.dumps({"n_queries": res["timing"]["n_queries"], "P_primary": {
    k: round(v["P_primary"], 4) for k, v in res["summary"]["primary"]["predictors"].items()}}))
