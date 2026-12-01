"""Evaluate frozen Ornith and adapters on fresh environment instances of each family (CAM Reuse): same tasks, same
seeds, same budget and inference settings for every arm; one process, the adapters loaded side by side.

    python eval_families.py --out DIR --families servicelab,workshop,mech --seeds 30000-30023 --reps 2 \
        --arms frozen rl=/path/adapter_it30 ...
Writes DIR/episodes.jsonl (one row per episode: arm, family, seed, variant, rep, summary) and DIR/run.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

import cam_reuse  # noqa: E402,F401
from cam_reuse.envs.families import make_task  # noqa: E402
from cam_reuse.envs.textenv import run_episodes  # noqa: E402
from cam_reuse.experience import ExperienceStore  # noqa: E402
from cam_reuse.lifetime import write_jsonl  # noqa: E402
from cam_reuse.path_a.ornith_policy import OrnithPolicy  # noqa: E402
from grpo_families import task_spec  # noqa: E402
from run_ornith_servicelab import parse_range  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--families", default="servicelab,workshop,mech")
    ap.add_argument("--seeds", default="30000-30023")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--arms", nargs="+", default=["frozen"], help="frozen | NAME=ADAPTER_DIR")
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--engine", default="vllm", choices=["hf", "vllm"])
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    done = set()
    if (out / "episodes.jsonl").exists():
        done = {(r["arm"], r["family"], r["seed"], r["rep"]) for l in open(out / "episodes.jsonl") for r in [json.loads(l)]}
    json.dump(vars(a), open(out / "run.json", "w"), indent=1)
    arms = {}
    srv = None
    if a.engine == "vllm":                           # same sampling for every arm: one server, LoRAs side by side
        from transformers import AutoTokenizer
        from cam_reuse.path_a.ornith_policy import snapshot_path
        from cam_reuse.path_a.vllm_engine import VllmPolicy, VllmServer
        srv = VllmServer(log=str(out / "vllm_server.log"), sleep_mode=False)
        policy = VllmPolicy(srv, AutoTokenizer.from_pretrained(snapshot_path()))
        for spec in a.arms:
            if spec == "frozen":
                arms["frozen"] = None
            else:
                name, d = spec.split("=", 1)
                policy.load_lora(name, d, str(out / "vllm_loras"))
                arms[name] = d
    else:
        policy = OrnithPolicy("cuda")
        from peft import PeftModel
        for spec in a.arms:
            if spec == "frozen":
                arms["frozen"] = None
                continue
            name, d = spec.split("=", 1)
            if not policy.peft:
                policy.model = PeftModel.from_pretrained(policy.model, d, adapter_name=name)
                policy.peft = True
            else:
                policy.model.load_adapter(d, adapter_name=name)
            arms[name] = d
        policy.model.eval()
    store = ExperienceStore(out / "experience.sqlite")
    items = [(arm, f, s, r) for arm in arms for f in a.families.split(",") for s in parse_range(a.seeds)
             for r in range(a.reps) if (arm, f, s, r) not in done]
    t0 = time.time()
    for ci in range(0, len(items), a.chunk):
        part = items[ci:ci + a.chunk]
        tasks, specs = [], []
        for arm, f, s, r in part:
            sp = task_spec(f, s)
            specs.append(sp)
            tasks.append(make_task(f, s, sp["variant"], episode=r))
        names = ["__base__" if arms[arm] is None else arm for arm, *_ in part] if policy.peft else None
        eps = run_episodes(policy, tasks, adapter=policy.peft, seed=a.seed * 1000 + ci, store=store,
                           lifetime="eval", adapter_names=names,
                           episode_ids=[f"{arm}-{f}-{s}-r{r}" for arm, f, s, r in part])
        write_jsonl(out / "episodes.jsonl", [dict(arm=arm, family=f, seed=s, rep=r, variant=sp["variant"],
                                                  **ep.summary()) for (arm, f, s, r), sp, ep in zip(part, specs, eps)])
        print(f"[eval] {ci + len(part)}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    json.dump(dict(vars(a), finished=time.time()), open(out / "run.json", "w"), indent=1)
    if srv is not None:
        srv.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
