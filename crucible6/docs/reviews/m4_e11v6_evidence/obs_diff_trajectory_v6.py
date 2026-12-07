"""Reviewer's C18' complement: the observation-function differential at EVERY state of a 64-step trajectory of the C18'
v4 world (M4-regulatory, seed 7,000,001), not only at reset. The observation is rebuilt exactly as
leak.reset_observation does (observe on public_params + the simulator-side sensing); each hidden key is perturbed
(+1, roll, random as leak._perturb) with the STATE FIXED, so any change is a direct dependence of what the learner is
shown on that key (dynamics excluded). Usage: python obs_diff_trajectory_v6.py <out.json>"""
import json, sys
import numpy as np
from crucible6 import gen, ref, schema
from crucible6.gen.families4 import family_config
from crucible6.iso import leak

cfg = family_config("M4-regulatory")
p, s, rep, used = gen.generate_admitted(cfg, 7_000_001)
p = {k: np.asarray(v) for k, v in p.items()}
A, nA = cfg.n_agents, schema.n_actions(cfg)
g = np.random.default_rng(1)
states = [s]
for t in range(64):
    acts = g.integers(0, nA, A).astype(np.int32)
    s, _ = ref.step(cfg, p, s, acts, utter=np.zeros((A, schema.utter_bandwidth(cfg)), np.int32))
    states.append(s)
gn, vn = list(schema.obs_grid_channels(cfg)), list(schema.obs_vec_fields(cfg))
base = [leak.reset_observation(cfg, p, st) for st in states]
rng = np.random.default_rng(7)
res = {"seed_used": int(used), "states": len(states), "keys": {}}
for k in sorted(p):
    if k not in schema.HIDDEN_PARAMS:
        continue
    row = {}
    for how in ("plus1", "roll", "random"):
        q = dict(p); q[k] = leak._perturb(p[k], how, rng)
        ch, n_states, err = set(), 0, None
        for st, b in zip(states, base):
            try:
                o = leak.reset_observation(cfg, q, st)
            except Exception as e:  # noqa: BLE001
                err = type(e).__name__; break
            diff = False
            for key in b:
                m = b[key] != o[key]
                if m.any():
                    diff = True
                    names = gn if key == "grid" else vn
                    ch |= {names[int(i)] for i in np.argwhere(m)[:, -1]}
            n_states += diff
        row[how] = {"changed": sorted(ch), "states_with_change": n_states, "error": err}
    res["keys"][k] = row
res["keys_changing_obs"] = {k: sorted({c for r in v.values() for c in r["changed"]}) for k, v in res["keys"].items()
                            if any(r["changed"] for r in v.values())}
res["keys_with_errors"] = sorted(k for k, v in res["keys"].items() if any(r["error"] for r in v.values()))
json.dump(res, open(sys.argv[1], "w"), indent=1)
print(json.dumps({"keys_changing_obs": res["keys_changing_obs"], "keys_with_errors": res["keys_with_errors"]}, indent=1))
