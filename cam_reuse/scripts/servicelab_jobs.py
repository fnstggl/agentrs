"""Run an arbitrary list of Ornith ServiceLab episodes in one process (CAM Reuse): each job names its world, objective
(feature), replicate, adapter (a PEFT adapter dir, or null for frozen Ornith) and a free tag. All distinct adapters are
loaded once and episodes run in lockstep chunks with mixed-adapter batches (frozen slots use PEFT's ``__base__``).
Used both for lifetime acting blocks (whose deploy / rounds records feed consolidation) and for evaluations (whose
records never do).

    python servicelab_jobs.py --jobs jobs.json --out DIR [--chunk 32] [--seed 0]

jobs.json: [{"world": 3, "feature": "page caching", "rep": 0, "adapter": "/path/w3" | null, "index": 0,
             "tag": "eval:c1:H"}, ...]
Writes DIR/summaries.jsonl, DIR/deploy.jsonl, DIR/rounds.jsonl, DIR/experience.sqlite, DIR/run.json ("finished").
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

import cam_reuse  # noqa: E402,F401
from cam_reuse.envs.servicelab import ServiceLabTask  # noqa: E402
from cam_reuse.experience import ExperienceStore  # noqa: E402
from cam_reuse.lifetime import write_jsonl  # noqa: E402
from cam_reuse.path_a.ornith_policy import ORNITH, ORNITH_REV, OrnithPolicy  # noqa: E402
from cam_reuse.path_a.servicelab_runner import Slot, final_feedback, run_batch  # noqa: E402

BASE = "__base__"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=20)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summaries.jsonl").exists():
        raise SystemExit(f"{out} already has results")
    jobs = json.load(open(a.jobs))
    commit = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    run = {"kind": "servicelab_jobs", "jobs": a.jobs, "n_jobs": len(jobs), "chunk": a.chunk, "seed": a.seed,
           "budget": a.budget, "temperature": a.temperature, "backbone": f"{ORNITH}@{ORNITH_REV}", "commit": commit,
           "started": time.time()}
    json.dump(run, open(out / "run.json", "w"), indent=1)
    store = ExperienceStore(out / "experience.sqlite")
    store.set_meta("run", run)
    policy = OrnithPolicy("cuda")
    names = {}                                                    # adapter dir -> PEFT adapter name
    for j in jobs:
        d = j.get("adapter")
        if d and d not in names:
            names[d] = "a" + hashlib.sha1(str(Path(d).resolve()).encode()).hexdigest()[:10]
    if names:
        from peft import PeftModel
        for k, (d, n) in enumerate(names.items()):
            if k == 0:
                policy.model = PeftModel.from_pretrained(policy.model, d, adapter_name=n)
                policy.peft = True
            else:
                policy.model.load_adapter(d, adapter_name=n)
        policy.model.eval()
    info = {"backbone": f"{ORNITH}@{ORNITH_REV}", "code": commit, "adapters": json.dumps(names)}
    # chunks: keep the job order (callers group by adapter); seed per chunk
    for ci in range(0, len(jobs), a.chunk):
        chunk = jobs[ci:ci + a.chunk]
        slots = [Slot(task=ServiceLabTask(int(j["world"]), j["feature"], budget=a.budget),
                      lifetime=f"{j.get('tag', 'job')}-w{j['world']}-{j['feature']}-r{j.get('rep', 0)}", index=int(j.get("index", 0)),
                      tag=json.dumps({k: j.get(k) for k in ("tag", "rep", "adapter", "role")}))
                 for j in chunk]
        adapter_of = {i: names[j["adapter"]] if j.get("adapter") else BASE for i, j in enumerate(chunk)} \
            if names else None
        t0 = time.time()
        sums = run_batch(policy, slots, agent="ornith-jobs", adapter=bool(names), temperature=a.temperature,
                         max_new_tokens=a.max_new_tokens, store=store, seed=a.seed * 1000 + ci // a.chunk,
                         model_info=info, adapter_of=adapter_of)
        write_jsonl(out / "summaries.jsonl", [asdict(s) for s in sums])
        write_jsonl(out / "deploy.jsonl", [dict(r, tag=j.get("tag")) for s, j in zip(slots, chunk) for r in s.deploy])
        write_jsonl(out / "rounds.jsonl", [{"world": s.task.world_seed, "feature": s.task.feature, "index": s.index,
                                            "tag": j.get("tag"), "rounds": s.rounds, "final_feedback": final_feedback(s)}
                                           for s, j in zip(slots, chunk)])
        print(f"[jobs] chunk {ci // a.chunk}: {len(chunk)} episodes achieved {sum(s.achieved for s in sums)} "
              f"ret {sum(s.verified_return for s in sums) / len(sums):.3f} invalid "
              f"{sum(s.extra['invalid'] for s in sums)} {time.time() - t0:.0f}s", flush=True)
    run["finished"] = time.time()
    json.dump(run, open(out / "run.json", "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
