"""L2 design-note smoke test 1 (not evidence): can an admitted M4-thermal world be generated, served by VecEnv
(jax and ref backends) to a predictive PopLearner, and queried through PL.predict?"""
import json, time, sys
import numpy as np
t0 = time.time()
out = {}
from crucible6 import gen, schema
from crucible6.gen import families4 as F4
cfg = F4.family_config("M4-thermal")
seeds = F4.dev_seeds("M4-thermal", 6, tag="l2-smoke/v1")
worlds = []
for s in seeds:
    t = time.time()
    try:
        p, s0, rep, used = gen.generate_admitted(cfg, s)
        worlds.append((s, used, p, s0))
        out.setdefault("admitted", []).append({"seed": s, "used": int(used), "s": round(time.time() - t, 1)})
    except Exception as ex:
        out.setdefault("rejected", []).append({"seed": s, "err": repr(ex)[:120], "s": round(time.time() - t, 1)})
    if len(worlds) >= 2:
        break
from crucible6.env.pool import WorldPool
pool = WorldPool(cfg, [w[0] for w in worlds], [w[2] for w in worlds], [w[3] for w in worlds],
                 [{"seed_requested": w[0], "seed_used": w[1], "tries": 1, "rejections": []} for w in worlds])
from crucible6.env import VecEnv
out["obs_shapes"] = {k: list(v) for k, v in schema.obs_shapes(cfg).items()}
out["n_actions"] = schema.n_actions(cfg)
for backend in ("ref", "jax"):
    t = time.time()
    try:
        E = VecEnv(cfg, backend, n_worlds=2, mode="intake", pool=pool, horizon=64, order="sequential")
        import jax
        o = E.reset(jax.random.PRNGKey(0) if backend == "jax" else np.uint32(0))
        rng = np.random.default_rng(0)
        for k in range(16):
            a = rng.integers(0, schema.n_actions(cfg), (2, cfg.n_agents)).astype(np.int32)
            res = E.step(a) if not E.utter_bandwidth else E.step(a, np.zeros((2, cfg.n_agents, E.utter_bandwidth), np.int32))
        out[f"vecenv_{backend}"] = {"ok": True, "grid": list(np.shape(res[0]["grid"])), "s": round(time.time() - t, 1)}
    except Exception as ex:
        out[f"vecenv_{backend}"] = {"ok": False, "err": repr(ex)[:300], "s": round(time.time() - t, 1)}
try:
    from crucible6.learn import PopLearner, PopulationSpec, PPOHParams
    PL = PopLearner(cfg, PopulationSpec("independent"), 0, hp=PPOHParams(hidden=32, conv_channels=8, vec_hidden=32),
                    predictive=True)
    ls = PL.init()
    sh = schema.obs_shapes(cfg)
    T, B, A = 3, 1, cfg.n_agents
    hist = {"grid": np.zeros((T, B, A) + tuple(sh["grid"]), np.float32), "vec": np.zeros((T, B, A) + tuple(sh["vec"]), np.float32)}
    pr = PL.predict(ls, hist, None, np.zeros((B, A, 2), np.int32), 2)
    out["predict"] = {"ok": True, "probs_shape": list(np.shape(pr["probs"]))}
except Exception as ex:
    out["predict"] = {"ok": False, "err": repr(ex)[:300]}
out["wall_s"] = round(time.time() - t0, 1)
print(json.dumps(out, indent=1))
