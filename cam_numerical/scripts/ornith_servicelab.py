"""N5 - frozen Ornith's contextual representations and candidate prior on ServiceLab: data collection and evaluation.

collect: Ornith acts on training worlds through its candidate prior (p_Ornith over the 32 valid tool calls,
         ``OrnithScorer``), mixed with uniform exploration (``--eps``); every decision is stored with Ornith's
         hidden states (last prompt token, several layers), the candidate log-probabilities, the behaviour
         probability, the reward and the evaluation-only oracle mask (diagnostics only) in npz shards, and as a
         common-contract ``Step`` in an ``ExperienceStore``.
eval:    the same loop on held-out worlds with policy  pi(a|s) ~ p_Ornith(a|s)^(1/tau) * exp(beta * A_theta(s, a))
         (``--critic`` checkpoint from ``train_ornith_critic.py``; beta = 0 is Ornith's candidate prior alone),
         sampled (``--greedy`` for argmax), every objective from an empty context (as CAM Reuse's frozen arm).

Run in venvs/ornith (transformers 5.24 + fla), isolated (scripts/run_isolated.sh). One GPU job (~19 GB).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from cam_numerical.evaluation import parse_range, summarize  # noqa: E402
from cam_numerical.ornith_scorer import OrnithScorer, call_of  # noqa: E402
from cam_reuse.envs.servicelab import ServiceLabTask, TRAIN_FEATURES, FEATURES  # noqa: E402
from cam_reuse.experience import Behaviour, ExperienceStore, Step  # noqa: E402

GAMMA = 0.9


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["collect", "eval"], required=True)
    ap.add_argument("--worlds", default="100-355")
    ap.add_argument("--features", default="train", choices=["train", "all", "test"],
                    help="collect: features sampled; eval: 'test' restricts to the 4 held-out features")
    ap.add_argument("--episodes", type=int, default=512, help="collect: number of objectives")
    ap.add_argument("--eps", type=float, default=0.25, help="collect: uniform exploration probability")
    ap.add_argument("--critic", default=None, help="eval: critic checkpoint")
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--tau", type=float, default=1.0, help="temperature on Ornith's log-prior")
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--layers", default="12,20,28,32")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", type=int, default=2000, help="decisions per npz shard")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
    sc = OrnithScorer(layers=[int(x) for x in a.layers.split(",")])
    critic = None
    if a.mode == "eval" and a.critic:
        from cam_numerical.ornith_critic import load_critic
        critic = load_critic(a.critic, device="cuda")
    worlds = parse_range(a.worlds)
    feats = list(TRAIN_FEATURES) if a.features == "train" else list(FEATURES)
    order = list(TRAIN_FEATURES) + [f for f in FEATURES if f not in TRAIN_FEATURES]
    if a.mode == "collect":
        jobs = [(rng.choice(worlds), rng.choice(feats)) for _ in range(a.episodes)]
    else:
        ev_feats = [f for f in order if f not in TRAIN_FEATURES] if a.features == "test" else order
        jobs = [(w, f) for w in worlds for f in ev_feats]
    run = {"kind": f"ornith_servicelab_{a.mode}", "args": vars(a), "scorer": sc.info, "started": time.time(),
           "n_jobs": len(jobs)}
    (out / "run.json").write_text(json.dumps(run, indent=1))
    store = ExperienceStore(out / "experience.sqlite")
    rec_path = out / "eval_records.jsonl"
    buf = {k: [] for k in ("hidden", "logp", "action", "reward", "done", "achieved", "t", "episode", "world",
                           "feature", "good", "bprob")}
    shard_i = 0

    def flush(final: bool = False):
        nonlocal shard_i
        if not buf["action"] or (not final and len(buf["action"]) < a.shard):
            return
        np.savez(out / f"shard_{shard_i:04d}.npz", **{k: np.asarray(v) for k, v in buf.items()})
        shard_i += 1
        for v in buf.values():
            v.clear()

    t0 = time.time()
    for ei, (w, f) in enumerate(jobs):
        task = ServiceLabTask(w, f, 20)
        cands = task.candidates()
        comps = [sc.completion_ids(task.objective, c) for c in cands]
        history, obs = [], task.initial_obs()
        rewards, progress = [], []
        ep_id = f"{a.mode}-{a.seed}-{ei:05d}"
        while not task.done:
            prompt = sc.prompt(task.objective, history, obs)
            hidden, logp = sc.score(prompt, comps)
            prior = torch.log_softmax(logp / a.tau, -1)
            if a.mode == "collect":
                p_o = prior.exp().numpy()
                mix = a.eps / len(cands) + (1 - a.eps) * p_o
                act = int(np.random.default_rng(rng.randrange(1 << 30)).choice(len(cands), p=mix / mix.sum()))
                probs = mix
            else:
                logits = prior.clone()
                if critic is not None and a.beta != 0.0:
                    adv = critic.advantage(hidden.unsqueeze(0).cuda().float(), logp.unsqueeze(0).cuda())[0].cpu()
                    logits = logits + a.beta * adv
                pi = torch.softmax(logits, -1).numpy()
                act = int(pi.argmax()) if a.greedy else int(
                    np.random.default_rng(rng.randrange(1 << 30)).choice(len(cands), p=pi / pi.sum()))
                probs = pi
            good = task.oracle()["good"]               # evaluation only
            t = task.ep.t
            res = task.step(cands[act])
            rewards.append(res.reward)
            progress.append(bool(good[act]))
            for k, v in (("hidden", hidden.numpy()), ("logp", logp.numpy()), ("action", act), ("reward", res.reward),
                         ("done", res.done), ("achieved", res.achieved), ("t", t), ("episode", ei), ("world", w),
                         ("feature", FEATURES.index(f)), ("good", np.asarray(good, bool)),
                         ("bprob", float(probs[act]))):
                buf[k].append(v)
            store.append(Step(
                lifetime=f"ornith-{a.mode}-{a.seed}", episode=ep_id, t=t, objective=task.objective, env=task.env_id,
                obs=obs, candidates=cands, action=act,
                behaviour=Behaviour(policy=("ornith-cand-eps%.2f" % a.eps) if a.mode == "collect" else
                                    f"ornith-cand+critic(beta={a.beta},tau={a.tau})",
                                    version=sc.info["revision"], probs=[float(x) for x in probs],
                                    prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(), temperature=a.tau),
                next_obs=res.obs, status=res.status, failure_class=res.failure_class, reward=res.reward,
                done=res.done, achieved=res.achieved, authorization="servicelab:offline-simulated",
                predictions={"ornith_logp": [float(x) for x in logp]}, model=sc.info,
                extra={"world": w, "feature": f, "rep": "ornith_ctx@" + sc.info["layers"]}))
            history.append((call_of(cands[act]), res.obs))
            obs = res.obs
            flush()
        achieved = task.ep.pass_share() >= 1.0
        with open(rec_path, "a") as fh:
            fh.write(json.dumps({"world": w, "attempt": 0, "feature": f, "achieved": achieved,
                                 "return": float(sum(GAMMA ** k * r for k, r in enumerate(rewards))),
                                 "decisions": len(rewards), "chosen_progress": float(np.mean(progress)),
                                 "actions": [], "rewards": rewards}) + "\n")
        if (ei + 1) % 16 == 0:
            n = sum(1 for _ in open(rec_path))
            print(f"[{ei + 1}/{len(jobs)}] {time.time() - t0:.0f}s", flush=True)
    flush(final=True)
    summarize(rec_path, out, a.mode, 0)
    run["finished"] = time.time()
    (out / "run.json").write_text(json.dumps(run, indent=1))


if __name__ == "__main__":
    main()
