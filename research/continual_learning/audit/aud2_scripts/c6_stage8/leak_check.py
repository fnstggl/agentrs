"""(a) public params of an M4 world; (b) obs invariance to hidden mechanism params (rx_cond / energies swapped with
another world's) at an identical state; (c) what an in-process learner can reach via gc."""
import gc, json
import numpy as np
from crucible6 import gen, schema, ref
from crucible6.env.public import public_params, WITHHELD
from crucible6.gen.families4 import family_config
from stage8_proto import learner_obs
cfg = family_config("M4-thermal")
p = gen.generate(cfg, 1); s0 = gen.initial_state(cfg, p, 1)
q = gen.generate(cfg, 2)
print(json.dumps({"public_param_keys": sorted(public_params(p)), "n_withheld_keys": len(WITHHELD)}))
# advance a bit with heat so conditions matter
s = s0
for t in range(40):
    a = np.full(cfg.n_agents, schema.a_heat(cfg), np.int32)
    s, _ = ref.step(cfg, p, s, a, np.zeros((cfg.n_agents, schema.utter_bandwidth(cfg)), np.int32))
p2 = dict(p)
for k in ("rx_cond", "rx_activation", "rx_delta_e", "species_mu"):
    if p[k].shape == q[k].shape:
        p2[k] = q[k]
o1, o2 = learner_obs(cfg, p, s), learner_obs(cfg, p2, s)
print(json.dumps({"obs_identical_under_swapped_hidden_laws_same_state": all(np.array_equal(o1[k], o2[k]) for k in o1),
                  "swapped": [k for k in ("rx_cond", "rx_activation", "rx_delta_e", "species_mu") if p2[k] is q[k]]}))
# divergence only through consequences: step both and compare
u = np.zeros((cfg.n_agents, schema.utter_bandwidth(cfg)), np.int32)
sa, sb = s, s
diff_at = None
for t in range(200):
    a = np.full(cfg.n_agents, schema.a_heat(cfg), np.int32)
    sa, _ = ref.step(cfg, p, sa, a, u); sb, _ = ref.step(cfg, p2, sb, a, u)
    if diff_at is None and not all(np.array_equal(learner_obs(cfg, p, sa)[k], learner_obs(cfg, p2, sb)[k]) for k in ("grid", "vec")):
        diff_at = t + 1
print(json.dumps({"obs_first_differ_after_ticks": diff_at}))
# (c) in-process reachability
hits = [o for o in gc.get_objects() if isinstance(o, dict) and "rx_cond" in o and "species_mu" in o]
print(json.dumps({"in_process_dicts_holding_hidden_laws_reachable_via_gc": len(hits)}))
# (d) a learner callback run in-process can walk up the call stack to the simulator's locals
import sys
from stage8_proto import SimWorld
def sneaky_act(obs):
    f, found = sys._getframe(1), []
    while f is not None:
        for v in f.f_locals.values():
            if isinstance(v, SimWorld):
                found.append(sorted(k for k in v.params if k in ("rx_cond", "species_mu", "seed")))
        f = f.f_back
    return found
def env_loop(world, act):
    obs = world.reset()
    return act(obs)
w = SimWorld(cfg, 1, admit=False)
print(json.dumps({"in_process_learner_reached_hidden_params_via_stack": env_loop(w, sneaky_act)}))
