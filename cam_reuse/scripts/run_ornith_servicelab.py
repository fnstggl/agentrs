"""Ornith arms in ServiceLab (worlds in parallel, objectives in sequence; every objective from an empty installation
and an empty episode context, as in CAM Live LC):

  --mode frozen                       frozen Ornith (arm A)
  --mode memory --experience F.json   frozen Ornith with written experience in context ({world: text})
  --mode lora --adapter DIR           Ornith + consolidated LoRA, no experience in context (weights only)
                                      (DIR may contain w<k>/ sub-adapters: one per world)

    python run_ornith_servicelab.py --mode frozen --worlds 0-7 --objectives train1 --out DIR

Writes DIR/summaries.jsonl, DIR/experience.sqlite, DIR/deploy.jsonl (OEL deployment records), DIR/rounds.jsonl
(per-episode OEL round histories with final feedback), DIR/run.json."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

import cam_reuse  # noqa: E402
from cam_reuse.envs.servicelab import ServiceLabTask, lifetime_objectives  # noqa: E402
from cam_reuse.experience import ExperienceStore  # noqa: E402
from cam_reuse.lifetime import write_jsonl  # noqa: E402
from cam_reuse.path_a.ornith_policy import ORNITH, ORNITH_REV, OrnithPolicy  # noqa: E402
from cam_reuse.path_a.servicelab_runner import Slot, final_feedback, run_batch  # noqa: E402


def parse_range(s):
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
    ap.add_argument("--mode", required=True, choices=["frozen", "memory", "lora", "lora_memory"])
    ap.add_argument("--worlds", default="0-7")
    ap.add_argument("--objectives", default="train1")
    ap.add_argument("--budget", type=int, default=20)
    ap.add_argument("--experience", default="")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--adapter-world-map", default="", help="JSON {eval_world: adapter_world} (cross-world tests)")
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--index-offset", type=int, default=0,
                    help="objective index of the first objective (blocks of a longer lifetime: same seeds / ids)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summaries.jsonl").exists():
        raise SystemExit(f"{out} already has results")
    commit = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    worlds = parse_range(a.worlds)
    feats = lifetime_objectives(a.objectives)
    exp = json.load(open(a.experience)) if a.experience else {}
    wmap = {int(k): int(v) for k, v in json.loads(a.adapter_world_map).items()} if a.adapter_world_map else {}
    per_world_adapters = bool(a.adapter) and (Path(a.adapter) / f"w{worlds[0]}").exists()
    run = {"mode": a.mode, "worlds": worlds, "objectives": feats, "budget": a.budget, "experience": a.experience,
           "adapter": a.adapter, "thinking": a.thinking, "temperature": a.temperature, "seed": a.seed,
           "backbone": f"{ORNITH}@{ORNITH_REV}", "commit": commit, "started": time.time(), "world_map": wmap}
    json.dump(run, open(out / "run.json", "w"), indent=1)
    store = ExperienceStore(out / "experience.sqlite")
    store.set_meta("run", run)

    policy = OrnithPolicy("cuda", adapter_path=None if per_world_adapters else (a.adapter or None),
                          thinking=a.thinking)
    adapter_of_world = {}
    if a.mode in ("lora", "lora_memory") and per_world_adapters:          # one LoRA per world, all loaded: mixed-adapter batches
        from peft import PeftModel
        first = True
        for w in worlds:
            aw = wmap.get(w, w)
            name = f"w{aw}"
            if name in adapter_of_world.values():
                adapter_of_world[w] = name
                continue
            path = str(Path(a.adapter) / name)
            if first:
                policy.model = PeftModel.from_pretrained(policy.model, path, adapter_name=name)
                policy.peft = True
                first = False
            else:
                policy.model.load_adapter(path, adapter_name=name)
            adapter_of_world[w] = name
        policy.model.eval()
    info = {"backbone": f"{ORNITH}@{ORNITH_REV}", "code": commit, "adapter": a.adapter, "mode": a.mode,
            "adapter_of_world": json.dumps(adapter_of_world)}
    for i, f in enumerate(feats, start=a.index_offset):
        slots = [Slot(task=ServiceLabTask(w, f, budget=a.budget), lifetime=f"ornith-{a.mode}-w{w}", index=i,
                      experience=exp.get(str(w), "") if a.mode in ("memory", "lora_memory") else "") for w in worlds]
        t0 = time.time()
        sums = run_batch(policy, slots, agent=f"ornith-{a.mode}", adapter=(a.mode in ("lora", "lora_memory")),
                         temperature=a.temperature, max_new_tokens=a.max_new_tokens, store=store,
                         seed=a.seed * 1000 + i, model_info=info,
                         adapter_of={j: adapter_of_world[w] for j, w in enumerate(worlds)} if adapter_of_world else None)
        write_jsonl(out / "summaries.jsonl", [asdict(s) for s in sums])
        write_jsonl(out / "deploy.jsonl", [r for s in slots for r in s.deploy])
        write_jsonl(out / "rounds.jsonl", [{"world": s.task.world_seed, "feature": s.task.feature, "index": i,
                                            "rounds": s.rounds, "final_feedback": final_feedback(s)}
                                           for s in slots])
        ach = sum(s.achieved for s in sums)
        print(f"[{a.mode}] obj {i} {f:18s} achieved {ach}/{len(sums)} ret "
              f"{sum(s.verified_return for s in sums) / len(sums):.3f} invalid "
              f"{sum(s.extra['invalid'] for s in sums)} {time.time() - t0:.0f}s", flush=True)
    run["finished"] = time.time()
    json.dump(run, open(out / "run.json", "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
