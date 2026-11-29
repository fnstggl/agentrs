import sys, os, time, json, random, cProfile, pstats
sys.path.insert(0, "scripts"); sys.path.insert(0, "docs/evidence/EU/scripts")
import torch; torch.set_num_threads(5)
import lc_cycle as C, lc_env, lc_items
from cam_live.config import CamLiveConfig
from cam_live.predict import lc as LC
from dataclasses import replace
cfg = CamLiveConfig.load("configs/lc_cycle.yaml"); cfg.device = "cpu"
lc = replace(LC.LCConfig.from_cfg(cfg), attend=True)
emb = "/workspace/camlive/runs/cam_live/lc/emb2"
prior = json.load(open(emb + "/prior.json"))["prior"]
L = C.Lifetime(cfg, lc, emb + "/emb_cache.pt", prior, 0, True)
w = lc_env.World.make(0); env = lc_env.Episode(w, "user login", 20)
ep = C.Episode(env.objective_outcome, "o0", 1e6); rng = random.Random(0)
for t in range(16):
    r = L.decide(ep, "user login", rng); op, a = L.actions[r["a"]]; res = env.step(op, a)
    ep.steps.append(lc_items.step_items(L.specs[r["a"]], res.status, res.failure_class, res.text, res.verified, 1e6 + 60 * (t + 1), len(env.installed), t, res.readings, env.pass_share()))
    ep.actions.append(r["a"]); ep.classes.append(LC.outcome_class(res.status, res.failure_class, 8)); ep.rewards.append(res.reward)
    if env.done: break
t0 = time.time(); L.train_step(ep); print("warm step", time.time() - t0)
pr = cProfile.Profile(); pr.enable()
for _ in range(3): L.train_step(ep)
pr.disable(); st = pstats.Stats(pr); st.sort_stats("cumulative").print_stats(18)
