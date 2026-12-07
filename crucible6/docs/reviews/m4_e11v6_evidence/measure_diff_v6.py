"""Reviewer's C18' complement on v4: a one-step MEASURE differential (the reset differential sees the first frame
only). On the C18' world (M4-regulatory, v4, seed 7,000,001) every agent MEASUREs quantity q (cycled over all Q); each
hidden key is perturbed in turn (+1, roll) with the state fixed, the tick is stepped with ref.step and the learner
observation rebuilt exactly as leak.reset_observation does. Reported: which reading fields (reading_*) change per key.
Run with measure_noise = 0 (every family's setting) and = 2 (the [OPT] N1 noise), whose draw is keyed by params seed.
Usage: python measure_diff_v6.py <out.json>"""
import json, sys
import numpy as np
from crucible6 import gen, ref, schema
from crucible6.gen import schema4
from crucible6.gen.families4 import family_config
from crucible6.iso import leak

def run(noise):
    cfg = family_config("M4-regulatory")
    if noise:
        import dataclasses
        cfg = dataclasses.replace(cfg, m4=dataclasses.replace(cfg.m4, measure_noise=noise))
    p, s0, rep, used = gen.generate_admitted(cfg, 7_000_001)
    p = {k: np.asarray(v) for k, v in p.items()}
    A = cfg.n_agents
    Q = cfg.chemistry.n_species + 4
    vn = list(schema.obs_vec_fields(cfg))
    rd = [i for i, n in enumerate(vn) if n.startswith("reading")]
    res = {"noise": noise, "seed_used": int(used), "Q": Q, "keys": {}}
    rounds = []
    for shift in range(0, Q, A):
        acts = np.array([schema4.a_measure(cfg, (shift + i) % Q) for i in range(A)], np.int32)
        rounds.append(acts)
    def obs_after(pp, acts):
        s1, ev = ref.step(cfg, pp, s0, acts, utter=np.zeros((A, schema.utter_bandwidth(cfg)), np.int32))
        return leak.reset_observation(cfg, pp, s1)["vec"]
    base = [obs_after(p, a) for a in rounds]
    res["base_readings_nonzero"] = int(sum(int((b[:, rd] != 0).sum()) for b in base))
    rng = np.random.default_rng(5)
    for k in sorted(p):
        if k not in schema.HIDDEN_PARAMS:
            continue
        row = {}
        for how in ("plus1", "roll"):
            q = dict(p); a = p[k]
            q[k] = (a + 1).astype(a.dtype) if how == "plus1" else (np.roll(a, 1, axis=0) if a.ndim else (a + 1).astype(a.dtype))
            try:
                ch = set()
                for acts, b in zip(rounds, base):
                    o = obs_after(q, acts)
                    ch |= {vn[i] for i in rd if not np.array_equal(o[:, i], b[:, i])}
                row[how] = sorted(ch)
            except Exception as e:  # noqa: BLE001
                row[how] = [f"error:{type(e).__name__}"]
        res["keys"][k] = row
    res["keys_changing_readings"] = sorted(k for k, r in res["keys"].items()
                                          if any(v and not str(v[0]).startswith("error") for v in r.values()))
    res["errors"] = sorted(k for k, r in res["keys"].items() if any(v and str(v[0]).startswith("error") for v in r.values()))
    return res

out = {"noise_0": run(0), "noise_2": run(2)}
json.dump(out, open(sys.argv[1], "w"), indent=1)
for n, r in out.items():
    print(n, "seed_used", r["seed_used"], "base nonzero readings", r["base_readings_nonzero"], "| keys changing readings:", r["keys_changing_readings"], "| errors:", r["errors"])
