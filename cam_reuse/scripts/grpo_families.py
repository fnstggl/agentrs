"""Strategic RL for one persistent Ornith adapter across environment families (CAM Reuse, Path A, mechanism II).

LightningRL-style GRPO (``cam_reuse.path_a.rl``: verl's GRPO advantage per rollout, Agent Lightning's rollout-level
broadcast and per-rollout-mean dual-clip PPO) on procedurally generated tasks of the chosen families (ServiceLab
worlds, workshop seeds, hidden mechanisms). Every training task is a fresh environment instance (seeds 10000-19999),
so nothing instance-specific transfers to evaluation instances (seeds >= 30000, scripts/eval_families.py): any gain
there is strategy - how to explore, experiment, read feedback, exploit, recover.

Per iteration: P tasks (families round-robin), G rollouts each with the current adapter (temperature 1.0; fully
on-policy, behaviour log-probabilities from the sampling pass), reward = verified discounted return (CAM Live's
realised_return, gamma 0.9, over the environment's verified progress and objective check), GRPO within each task's
group, broadcast to every LLM call, M optimiser steps (groups split into M minibatches). Every decision is stored in
the experience contract. Resumable (adapter_last + optimiser + iteration in state.json).

    python grpo_families.py --out DIR --families servicelab,workshop,mech [--iters 30] [--tasks 6] [--group 8]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

import torch  # noqa: E402

import cam_reuse  # noqa: E402,F401
from cam_reuse.envs.families import make_task  # noqa: E402
from cam_reuse.envs.servicelab import FEATURES  # noqa: E402
from cam_reuse.envs.textenv import run_episodes  # noqa: E402
from cam_reuse.experience import ExperienceStore  # noqa: E402
from cam_reuse.lifetime import write_jsonl  # noqa: E402
from cam_reuse.path_a.ornith_policy import ORNITH, ORNITH_REV, OrnithPolicy  # noqa: E402
from cam_reuse.path_a.rl import Rollout, Transition, policy_update  # noqa: E402

TRAIN_SEEDS = (10_000, 20_000)
VAL_SEEDS = list(range(20_000, 20_006))


def task_spec(family, seed, rng=None):
    variant = rng.choice(FEATURES) if (family == "servicelab" and rng is not None) else None
    if family == "servicelab" and variant is None:
        variant = FEATURES[seed % len(FEATURES)]
    return {"family": family, "seed": seed, "variant": variant}


def collect(policy, specs, group, *, chunk, seed, store, tag, adapter=True):
    """specs: [{"id", "family", "seed", "variant"}] -> [Rollout] (group rollouts per spec, with transitions)."""
    items = [(sp, g) for sp in specs for g in range(group)]
    out = []
    for ci in range(0, len(items), chunk):
        part = items[ci:ci + chunk]
        tasks = [make_task(sp["family"], sp["seed"], sp["variant"], episode=g) for sp, g in part]
        trans = [[] for _ in part]

        def on_decision(i, prompt, gen):
            trans[i].append((prompt, gen.token_ids, gen.token_logprobs))
        eps = run_episodes(policy, tasks, adapter=adapter, seed=seed * 1000 + ci, store=store, lifetime=tag,
                           on_decision=on_decision, episode_ids=[f"{sp['id']}-g{g}" for sp, g in part])
        for (sp, g), ep, tr in zip(part, eps, trans):
            s = ep.summary()
            r = Rollout(rollout_id=f"{sp['id']}-g{g}", task_id=sp["id"], reward=float(s["return"]), info=s)
            for prompt, ids, lps in tr:
                r.transitions.append(Transition(r.rollout_id, sp["id"],
                                                policy.tok(prompt, add_special_tokens=False).input_ids,
                                                list(ids), list(lps)))
            out.append(r)
    return out


def summarize(rs):
    fams = sorted({r.info["family"] for r in rs})
    out = {}
    for f in fams + ["all"]:
        sel = [r for r in rs if f == "all" or r.info["family"] == f]
        dec = max(1, sum(r.info["decisions"] for r in sel))
        out[f] = {"n": len(sel), "achieved": round(sum(r.info["achieved"] for r in sel) / max(1, len(sel)), 4),
                  "return": round(sum(r.reward for r in sel) / max(1, len(sel)), 4),
                  "invalid_per_decision": round(sum(r.info["invalid"] for r in sel) / dec, 4),
                  "decisions": round(dec / max(1, len(sel)), 2)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--families", default="servicelab,workshop,mech")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--tasks", type=int, default=6)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--minibatches", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--kl-coef", type=float, default=0.0)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--init-adapter", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-transitions", type=int, default=6, help="transitions trained per rollout per update "
                    "(random subset; 0 = all)")
    ap.add_argument("--engine", default="vllm", choices=["hf", "vllm"],
                    help="rollout engine: transformers generate, or a vLLM server sharing the GPU (sleep mode)")
    a = ap.parse_args()
    fams = a.families.split(",")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    state_p = out / "state.json"
    st = json.load(open(state_p)) if state_p.exists() else {"iter": 0, "config": vars(a), "started": time.time()}
    last = out / "adapter_last"
    resume = (last / "adapter_config.json").exists()
    init = str(last) if resume else (a.init_adapter or None)
    policy = OrnithPolicy("cpu" if a.engine == "vllm" else "cuda", lora_rank=0 if init else a.rank, adapter_path=init,
                          gradient_checkpointing=True)
    actor = policy                                   # what acts (rollouts / validation)
    srv = None
    if a.engine == "vllm":
        from cam_reuse.path_a.vllm_engine import VllmPolicy, VllmServer
        srv = VllmServer(log=str(out / "vllm_server.log"))
        actor = VllmPolicy(srv, policy.tok)
    lora_state = {"name": None, "fresh": not init}

    def to_actor():
        """Make the current adapter the actor's: vLLM - wake, load the saved adapter under a new name."""
        if srv is None:
            policy.model.eval()
            return
        srv.wake()
        name = f"a{st['iter']}"
        if lora_state["name"] != name:
            if lora_state["fresh"]:                 # zero-initialised LoRA = the base model
                actor.default_lora = None
            else:
                policy.model.save_pretrained(str(out / "adapter_last"))
                actor.load_lora(name, str(out / "adapter_last"), str(out / "vllm_loras"))
                if lora_state["name"]:
                    srv.unload_lora(lora_state["name"])
                actor.default_lora = name
            lora_state["name"] = name

    def to_trainer():
        if srv is None:
            return
        srv.sleep()
        policy.model.to("cuda")
        policy.device = "cuda"

    def park_trainer():
        if srv is None:
            return
        policy.model.to("cpu")
        policy.device = "cpu"
        torch.cuda.empty_cache()
    params = [p for p in policy.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99))
    if resume and (out / "optim.pt").exists():
        opt.load_state_dict(torch.load(out / "optim.pt"))
    store = ExperienceStore(out / "experience.sqlite")
    store.set_meta("run", {"kind": "grpo_families", "config": vars(a), "backbone": f"{ORNITH}@{ORNITH_REV}"})
    val = [dict(task_spec(f, s), id=f"val-{f}-{s}") for f in fams for s in VAL_SEEDS]

    def validate(name):
        p = out / f"val_{name}.json"
        if p.exists():
            return
        to_actor()
        rs = collect(actor, val, 2, chunk=a.chunk, seed=99, store=None, tag=f"val-{name}")
        json.dump({"summary": summarize(rs), "rewards": {r.rollout_id: r.reward for r in rs}}, open(p, "w"), indent=1)
        print(f"[grpo] val {name} {summarize(rs)}", flush=True)
    if st["iter"] == 0:
        validate("it0")
    while st["iter"] < a.iters:
        it = st["iter"]
        rng = random.Random(f"{a.seed}:{it}")
        t0 = time.time()
        specs = []
        for k in range(a.tasks):
            f = fams[(it * a.tasks + k) % len(fams)]
            sp = task_spec(f, rng.randrange(*TRAIN_SEEDS), rng)
            specs.append(dict(sp, id=f"it{it}-t{k}-{f}-{sp['seed']}"))
        to_actor()
        rs = collect(actor, specs, a.group, chunk=a.chunk, seed=a.seed * 10_000 + it, store=store, tag=f"it{it}")
        t_roll = time.time() - t0
        to_trainer()
        ups = []
        for m in range(a.minibatches):
            ids = {sp["id"] for sp in specs[m::a.minibatches]}
            ups.append(policy_update(policy, [r for r in rs if r.task_id in ids], opt, kl_coef=a.kl_coef,
                                     max_transitions=a.max_transitions, seed=it * 100 + m))
        rec = {"iter": it, "train": summarize(rs), "updates": ups, "t_rollout": t_roll, "t_total": time.time() - t0,
               "groups": {sp["id"]: [round(r.reward, 4) for r in rs if r.task_id == sp["id"]] for sp in specs}}
        write_jsonl(out / "train_log.jsonl", [rec])
        print(f"[grpo] it {it} {rec['train']['all']} trained {[u['trained_rollouts'] for u in ups]} "
              f"gn {[round(u['grad_norm'], 3) for u in ups]} roll {t_roll:.0f}s total {rec['t_total']:.0f}s",
              flush=True)
        lora_state["fresh"] = False
        st["iter"] = it + 1
        policy.model.save_pretrained(str(last))
        park_trainer()
        torch.save(opt.state_dict(), out / "optim.pt")
        json.dump(st, open(state_p, "w"), indent=1)
        if (it + 1) % a.eval_every == 0 or it + 1 == a.iters:
            policy.model.save_pretrained(str(out / f"adapter_it{it + 1}"))
            validate(f"it{it + 1}")
    st["finished"] = time.time()
    json.dump(st, open(state_p, "w"), indent=1)
    if srv is not None:
        srv.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
