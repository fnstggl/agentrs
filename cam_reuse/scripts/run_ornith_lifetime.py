"""A lifetime with a growing grounded memory (CAM Reuse): Ornith works through a sequence of objectives in each world
(worlds in parallel); after every objective the world's raw records so far are compressed into mechanism facts
(``extract_facts.PROMPT``) and given in context for the next objective. The memory store (raw records, facts, per
objective) is written to disk after every objective, so a lifetime survives process restarts (``--resume``).

    python run_ornith_lifetime.py --worlds 0-7 --objectives all1 --out DIR
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

from cam_reuse.envs.servicelab import ServiceLabTask, action_text, lifetime_objectives  # noqa: E402
from cam_reuse.experience import ExperienceStore  # noqa: E402
from cam_reuse.lifetime import write_jsonl  # noqa: E402
from cam_reuse.path_a.ornith_policy import ORNITH, ORNITH_REV, OrnithPolicy, parse_call  # noqa: E402
from cam_reuse.path_a.servicelab_runner import Slot, final_feedback, run_batch  # noqa: E402
from extract_facts import PROMPT as FACTS_PROMPT  # noqa: E402
from run_ornith_servicelab import parse_range  # noqa: E402


def episode_record(k: int, feature: str, rounds, feedback: str) -> str:
    lines = [f"Attempt {k + 1} (objective: get '{feature}' working):"]
    for j, (_obs, resp) in enumerate(rounds):
        c = parse_call(resp)
        ok = c and c.get("name") in ("inspect", "install") and "component" in c.get("arguments", {}) and \
            (c["name"] == "inspect" or "variant" in c["arguments"])
        act = action_text(c["name"], c["arguments"]) if ok else "(invalid action)"
        nxt = rounds[j + 1][0] if j + 1 < len(rounds) else "(see result)"
        lines.append(f"- {act} -> {nxt}")
    lines.append(feedback)
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", default="0-7")
    ap.add_argument("--objectives", default="all1")
    ap.add_argument("--budget", type=int, default=20)
    ap.add_argument("--memory", default="facts", choices=["facts", "raw"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    worlds = parse_range(a.worlds)
    feats = lifetime_objectives(a.objectives)
    mem_path = out / "memory.json"
    mem = json.load(open(mem_path)) if mem_path.exists() else {"done": 0, "raw": {str(w): [] for w in worlds},
                                                                 "facts": {str(w): "" for w in worlds}}
    run = {"kind": "ornith_lifetime", "memory": a.memory, "worlds": worlds, "objectives": feats, "budget": a.budget,
           "seed": a.seed, "backbone": f"{ORNITH}@{ORNITH_REV}", "commit": commit}
    json.dump(run, open(out / "run.json", "w"), indent=1)
    store = ExperienceStore(out / "experience.sqlite")
    P = OrnithPolicy("cuda")
    for i in range(mem["done"], len(feats)):
        f = feats[i]
        ctx = {}
        for w in worlds:
            if a.memory == "raw" and mem["raw"][str(w)]:
                ctx[w] = "Earlier attempts in this environment (raw records):\n\n" + "\n\n".join(mem["raw"][str(w)])
            elif a.memory == "facts" and mem["facts"][str(w)]:
                ctx[w] = mem["facts"][str(w)]
        slots = [Slot(task=ServiceLabTask(w, f, budget=a.budget), lifetime=f"lifetime-{a.memory}-w{w}", index=i,
                      experience=ctx.get(w, "")) for w in worlds]
        t0 = time.time()
        sums = run_batch(P, slots, agent=f"ornith-lifetime-{a.memory}", adapter=False, seed=a.seed * 1000 + i,
                         store=store, model_info={"backbone": f"{ORNITH}@{ORNITH_REV}", "code": commit})
        for s, row in zip(slots, sums):
            row.extra["memory_chars"] = len(s.experience)
        write_jsonl(out / "summaries.jsonl", [asdict(s) for s in sums])
        write_jsonl(out / "rounds.jsonl", [{"world": s.task.world_seed, "feature": f, "index": i, "rounds": s.rounds,
                                            "final_feedback": final_feedback(s)} for s in slots])
        for s in slots:
            mem["raw"][str(s.task.world_seed)].append(episode_record(len(mem["raw"][str(s.task.world_seed)]), f,
                                                                     s.rounds, final_feedback(s)))
        if a.memory == "facts" and i + 1 < len(feats):        # re-extract the facts from all records so far
            prompts = [P.tok.apply_chat_template([{"role": "user", "content": FACTS_PROMPT.format(
                records="Earlier attempts in this environment (raw records):\n\n" + "\n\n".join(mem["raw"][str(w)]))}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False) for w in worlds]
            gens = P.generate(prompts, max_new_tokens=1024, temperature=0.0, logprobs=False)
            for w, g in zip(worlds, gens):
                text = P.tok.decode(g.token_ids, skip_special_tokens=True)
                facts = [l.strip() for l in text.split("\n") if l.strip().startswith("- FACT:")]
                mem["facts"][str(w)] = "Facts observed in this environment (from earlier attempts):\n" + "\n".join(facts)
        mem["done"] = i + 1
        tmp = mem_path.with_suffix(".tmp")
        json.dump(mem, open(tmp, "w"), indent=1)
        tmp.replace(mem_path)
        print(f"[lifetime-{a.memory}] obj {i} {f:18s} achieved {sum(s.achieved for s in sums)}/{len(sums)} ret "
              f"{sum(s.verified_return for s in sums) / len(sums):.3f} {time.time() - t0:.0f}s", flush=True)
    run["finished"] = time.time()
    json.dump(run, open(out / "run.json", "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
