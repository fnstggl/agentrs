"""Path B: train the ARROW learner on experience from many ServiceLab worlds at once (one learner, N parallel
environments, ARROW's world-model / imagination actor-critic / continual replay), so the numerical core gets the
amount of experience its algorithm needs. Training worlds and features are disjoint from the evaluation worlds
(0-7, LC's worlds) and LC's held-out features; evaluation then runs lifetimes with ``run_servicelab.py --init``.

    python train_arrow_multiworld.py --out DIR --worlds 100-355 --features train --env-steps 200000 --n-envs 64

Every step goes to the common experience store (sampled at --store-every to bound its size); checkpoints in CAM Live
format every --ckpt-every env steps (the full lifetime state: weights, optimisers, both replay buffers)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

import cam_reuse  # noqa: E402
from cam_reuse.embed import EmbeddingCache  # noqa: E402
from cam_reuse.envs.servicelab import FEATURES, TEST_FEATURES, TRAIN_FEATURES, ServiceLabTask  # noqa: E402
from cam_reuse.experience import Behaviour, ExperienceStore, Step  # noqa: E402
from cam_reuse.path_b.arrow_agent import ArrowConfig, ArrowLearner  # noqa: E402
from run_servicelab import build_projection  # noqa: E402


def parse_range(s: str):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--worlds", default="100-355")
    ap.add_argument("--features", default="train", choices=["train", "all"])
    ap.add_argument("--env-steps", type=int, default=200000)
    ap.add_argument("--n-envs", type=int, default=64)
    ap.add_argument("--budget", type=int, default=20)
    ap.add_argument("--objectives-per-world", type=int, default=8, help="objectives in a world before switching")
    ap.add_argument("--train-every", type=int, default=1, help="ticks between training phases")
    ap.add_argument("--emb", default=str(cam_reuse.HOME / "emb" / "servicelab_ornith.pt"))
    ap.add_argument("--cfg", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt-every", type=int, default=50000)
    ap.add_argument("--store-every", type=int, default=10, help="record every k-th episode in the store")
    ap.add_argument("--init", default="")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--observational", nargs="*", default=[], help="experience.sqlite files of other agents (observational buffer; needs obs_chunks > 0)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    over = json.loads(a.cfg) if a.cfg else {}
    over.setdefault("device", "cuda")
    cfg = ArrowConfig(seed=a.seed, **over)
    emb = EmbeddingCache(a.emb)
    L = ArrowLearner(cfg, emb, build_projection(emb, cfg, a.emb), learn=True)
    if a.init:
        L.load(a.init, weights_only=False)
    n_obs = 0
    for pth in a.observational:
        n_obs += L.load_observational(ExperienceStore(pth).episodes())
    if a.observational:
        print(f"observational steps loaded: {n_obs} ({L.replay.replays[2].n_valid} chunks)", flush=True)
    worlds = parse_range(a.worlds)
    feats = list(TRAIN_FEATURES) if a.features == "train" else list(FEATURES)
    rng = np.random.default_rng(a.seed)
    run = {"kind": "arrow_multiworld", "observational": a.observational, "worlds": a.worlds, "features": feats, "env_steps": a.env_steps,
           "n_envs": a.n_envs, "budget": a.budget, "cfg": asdict(cfg), "commit": commit, "started": time.time()}
    json.dump(run, open(out / "run.json", "w"), indent=1, default=str)
    store = ExperienceStore(out / "experience.sqlite")
    store.set_meta("run", run)

    N = a.n_envs
    L.vec_init(N)
    # slot state
    world_of = [int(rng.choice(worlds)) for _ in range(N)]
    left_in_world = [a.objectives_per_world] * N
    tasks, obs, ep_rewards, ep_steps, ep_id = [None] * N, [""] * N, [[] for _ in range(N)], [[] for _ in range(N)], [0] * N
    n_eps = 0

    def new_task(i):
        nonlocal n_eps
        if left_in_world[i] <= 0:
            world_of[i] = int(rng.choice(worlds))
            left_in_world[i] = a.objectives_per_world
        left_in_world[i] -= 1
        t = ServiceLabTask(world_of[i], str(rng.choice(feats)), budget=a.budget)
        tasks[i], obs[i] = t, t.initial_obs()
        ep_rewards[i], ep_steps[i] = [], []
        ep_id[i] = n_eps
        n_eps += 1
        return t

    for i in range(N):
        new_task(i)
    cand_texts = [c.text for c in tasks[0].candidates()]
    L.vec_observe(list(range(N)), torch.zeros(N, cfg.d_act), obs, [t.objective for t in tasks], [0.0] * N,
                  [1.0] * N, [True] * N, [cand_texts] * N)
    log = open(out / "train_log.jsonl", "a")
    done_eps = []
    t0 = time.time()
    tick = 0
    while L.n_env_steps < a.env_steps:
        P = L.vec_policy(list(range(N)), [t.objective for t in tasks], [cand_texts] * N)[:, :len(cand_texts)]
        acts = torch.multinomial(P, 1)[:, 0].cpu().numpy()
        a_embs, nobs, goals, rews, conts, fin = [], [], [], [], [], []
        for i in range(N):
            t = tasks[i]
            cands = t.candidates()
            k = int(acts[i])
            res = t.step(cands[k])
            ep_rewards[i].append(res.reward)
            if ep_id[i] % a.store_every == 0:
                ep_steps[i].append(Step(
                    lifetime=f"multiworld-s{a.seed}", episode=f"e{ep_id[i]:07d}", t=t.ep.t - 1, objective=t.objective,
                    env=t.env_id, obs=obs[i], candidates=cands, action=k,
                    behaviour=Behaviour(policy="arrow-multiworld", version=f"u{L.n_updates}",
                                        probs=[float(x) for x in P[i].cpu()]),
                    next_obs=res.obs, status=res.status, failure_class=res.failure_class, reward=res.reward,
                    done=res.done, achieved=res.achieved, authorization="servicelab:offline-simulated",
                    model={"learner": "arrow", "code": commit}, extra={"world": t.world_seed, "feature": t.feature}))
            a_embs.append(L.bank[L.action_ids[cands[k].text]])
            nobs.append(res.obs)                      # (a_t, o_{t+1}, r_{t+1}, c_{t+1}) of this episode
            goals.append(t.objective)
            rews.append(res.reward)
            conts.append(0.0 if res.achieved else 1.0)
            obs[i] = res.obs
            if res.done:
                fin.append(i)
                done_eps.append({"world": t.world_seed, "feature": t.feature, "achieved": res.achieved,
                                 "ret": float(sum(ep_rewards[i])), "steps": len(ep_rewards[i])})
                for s_ in ep_steps[i]:
                    store.append(s_)
        L.vec_observe(list(range(N)), torch.stack(a_embs), nobs, goals, rews, conts, [False] * N, [cand_texts] * N)
        if fin:                                       # new episodes start in the finished slots (reset entry)
            for i in fin:
                new_task(i)
            L.vec_observe(fin, torch.zeros(len(fin), cfg.d_act), [obs[i] for i in fin],
                          [tasks[i].objective for i in fin], [0.0] * len(fin), [1.0] * len(fin), [True] * len(fin),
                          [cand_texts] * len(fin))
        L.n_env_steps += N
        tick += 1
        if tick % a.train_every == 0 and L.replay.n_valid_total > 0:
            L.train_phase()
        if tick % 50 == 0:
            recent = done_eps[-500:]
            row = {"env_steps": L.n_env_steps, "updates": L.n_updates, "episodes": len(done_eps),
                   "ach_recent": float(np.mean([e["achieved"] for e in recent])) if recent else 0.0,
                   "ret_recent": float(np.mean([e["ret"] for e in recent])) if recent else 0.0,
                   "sec": time.time() - t0, **{k: round(v, 4) for k, v in L.metrics.items()}}
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps(row), flush=True)
        if a.ckpt_every and L.n_env_steps % a.ckpt_every < N:
            L.save(str(out / "checkpoints"), notes=f"env_steps {L.n_env_steps}")
    p = L.save(str(out / "checkpoints"), notes="final")
    run.update({"final_checkpoint": p, "finished": time.time(), "episodes": len(done_eps)})
    json.dump(run, open(out / "run.json", "w"), indent=1, default=str)
    json.dump(done_eps, open(out / "episodes.json", "w"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
