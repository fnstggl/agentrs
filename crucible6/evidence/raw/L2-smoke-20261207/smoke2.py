"""L2 design-note smoke test 2 (not evidence): the evaluator-side prediction-scoring loop on an admitted M4-thermal
world: fork a state, take the learner's PL.predict distribution over its own coarse observation bins after an h-tick
action plan, simulate the plan with ref.step on the fork, score the realised bins (log-likelihood) against
uniform, persistence and marginal predictors. Untrained learner; timings only."""
import copy, json, time
import numpy as np
t0 = time.time()
from crucible6 import gen, ref, schema
from crucible6.gen import families4 as F4
from crucible6.env.observe import observe
from crucible6.env.public import public_params, sensing_v3
from crucible6.learn import PopLearner, PopulationSpec, PPOHParams
from crucible6.learn.nets import obs_bins
cfg = F4.family_config("M4-thermal")
p, s0, rep, used = gen.generate_admitted(cfg, F4.dev_seeds("M4-thermal", 1, tag="l2-smoke/v1")[0])
t_gen = time.time() - t0
A, Bw = cfg.n_agents, schema.utter_bandwidth(cfg)
rng = np.random.default_rng(0)
def obs_of(s):
    o = observe(np, cfg, public_params(p), s, sensing=sensing_v3(cfg, p, s))
    return o["grid"], o["vec"]
s, hist_g, hist_v = copy.deepcopy(s0), [], []
for t in range(32):
    g, v = obs_of(s)
    hist_g.append(g); hist_v.append(v)
    a = rng.integers(0, schema.n_actions(cfg), A).astype(np.int32)
    s = ref.step(cfg, p, s, a, np.zeros((A, Bw), np.int32) if Bw else None)[0]
PL = PopLearner(cfg, PopulationSpec("independent"), 0, hp=PPOHParams(hidden=32, conv_channels=8, vec_hidden=32), predictive=True)
ls = PL.init()
H = 2
t1 = time.time()
plan = np.array([[schema.a_heat(cfg), schema.A_WAIT]] * A, np.int32)          # e.g. heat the front cell, then wait
probs = np.asarray(PL.predict(ls, {"grid": np.stack(hist_g)[:, None], "vec": np.stack(hist_v)[:, None]}, None,
                              plan[None], H)["probs"])[0]                        # [A, V, V, C, nb]
fork = copy.deepcopy(s)
for k in range(H):
    fork = ref.step(cfg, p, fork, plan[:, k], np.zeros((A, Bw), np.int32) if Bw else None)[0]
g_real, _ = obs_of(fork)
bins = np.asarray(obs_bins(g_real, 4))                                           # [A, V, V, C]
c = cfg.view // 2
cells = [(c - 1, c - 1), (c - 1, c), (c - 1, c + 1)]                             # registered cells: the front row
def ll(pr):
    return float(np.mean([np.log(np.take_along_axis(pr[:, i, j], bins[:, i, j][..., None], -1)[..., 0] + 1e-9)
                          for i, j in cells]))
nb = probs.shape[-1]
uniform = np.full_like(probs, 1.0 / nb)
pers_bins = np.asarray(obs_bins(hist_g[-1], 4))
persistence = np.eye(nb)[pers_bins] * 0.97 + 0.03 / nb
allb = np.asarray(obs_bins(np.stack(hist_g), 4))                                 # [T, A, V, V, C]
marg = np.stack([(allb == b).mean(0) for b in range(nb)], -1) * 0.97 + 0.03 / nb
out = {"world_seed_used": int(used), "gen_s": round(t_gen, 1), "query_and_score_s": round(time.time() - t1, 2),
       "ll_untrained_learner": ll(probs), "ll_uniform": ll(uniform), "ll_persistence": ll(persistence),
       "ll_marginal": ll(marg), "probs_shape": list(probs.shape), "wall_s": round(time.time() - t0, 1)}
print(json.dumps(out, indent=1))
