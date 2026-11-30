"""A lifetime with repeated consolidation into weights (CAM Reuse, Path A): worlds work through a sequence of
objectives in blocks; after every block the world's records so far are compressed into grounded mechanism facts and
the world's LoRA *continues* training on them (facts as the teacher context; all decision contexts so far plus
self-posed practice contexts; tail-bucket reverse KL; the R2g recipe). The next block is acted on by the new adapter
with **no experience in context** (weights only). The first block is acted on by frozen Ornith (no experience yet).
After the last block the final adapter revisits the first objectives (retention).

Every step is a separate process (acting and consolidation each need the 18 GB model) and is skipped when its output
exists, so the lifetime survives restarts. Worlds are split across the given GPUs for acting and consolidation.

    python run_lifetime_consolidate.py --out DIR --gpus 2,3 [--worlds 0-7] [--objectives all1] [--block 2]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

from cam_reuse.envs.servicelab import lifetime_objectives  # noqa: E402
from run_ornith_servicelab import parse_range  # noqa: E402

PY = "/workspace/cam-reuse/venvs/cam-reuse/bin/python"
ENV = {"HF_HOME": "/workspace/cam-reuse/hf_home", "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "8",
       "PYTHONUNBUFFERED": "1", "CAM_LIVE_HOME": "/workspace/cam-reuse/cam_live_home",
       "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_parallel(jobs, out: Path):
    """jobs: [(gpu, argv, logfile)] -> run concurrently (one per GPU), wait, raise on failure."""
    procs = []
    for gpu, argv, lf in jobs:
        env = dict(os.environ, **ENV, CUDA_VISIBLE_DEVICES=str(gpu))
        procs.append((argv, subprocess.Popen(argv, cwd=str(HERE.parent), env=env, stdout=open(lf, "a"),
                                             stderr=subprocess.STDOUT)))
    for argv, p in procs:
        if p.wait() != 0:
            raise SystemExit(f"failed: {' '.join(argv[:4])} ... (see logs in {out})")


def finished(d: Path) -> bool:
    try:
        return "finished" in json.load(open(d / "run.json"))
    except (OSError, ValueError):
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpus", default="2,3")
    ap.add_argument("--worlds", default="0-7")
    ap.add_argument("--objectives", default="all1")
    ap.add_argument("--block", type=int, default=2)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--revisit", default="train1", help="objectives the final adapter revisits ('' = none)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gpus = [g for g in a.gpus.split(",") if g]
    worlds = parse_range(a.worlds)
    groups = [worlds[i::len(gpus)] for i in range(len(gpus))]              # worlds per GPU
    feats = lifetime_objectives(a.objectives)
    blocks = [(s, min(s + a.block, len(feats))) for s in range(0, len(feats), a.block)]
    json.dump({"kind": "lifetime_consolidate", "worlds": worlds, "objectives": feats, "blocks": blocks,
               "steps": a.steps, "lr": a.lr, "gpus": gpus, "recipe": "facts teacher + practice contexts + tail KL",
               "started": time.time()}, open(out / "run.json", "w"), indent=1)
    acts = []
    for b, (s, e) in enumerate(blocks):
        # ---- act on the block (frozen for the first block, then the previous cycle's adapters, weights only)
        jobs, dirs = [], []
        for gi, (gpu, ws) in enumerate(zip(gpus, groups)):
            d = out / f"act_b{b}" / f"g{gi}"
            dirs.append(d)
            if finished(d):
                continue
            if d.exists():
                subprocess.run(["rm", "-rf", str(d)], check=True)
            argv = [PY, "scripts/run_ornith_servicelab.py", "--worlds", ",".join(map(str, ws)),
                    "--objectives", ",".join(feats[s:e]), "--index-offset", str(s), "--seed", str(a.seed),
                    "--out", str(d)]
            argv += ["--mode", "frozen"] if b == 0 else ["--mode", "lora", "--adapter", str(out / f"adapters_c{b - 1}")]
            jobs.append((gpu, argv, out / f"act_b{b}_g{gi}.log"))
        if jobs:
            log(f"block {b}: acting on objectives {s}-{e - 1} ({'frozen' if b == 0 else f'adapters_c{b - 1}'})")
            run_parallel(jobs, out)
        acts += dirs
        # ---- memory: raw records so far -> grounded facts, practice contexts (one GPU)
        raw, facts, prac = out / f"raw_c{b}.json", out / f"facts_c{b}.json", out / f"practice_c{b}.jsonl"
        rounds = [str(d / "rounds.jsonl") for d in acts]
        if not raw.exists():
            subprocess.run([PY, "scripts/build_raw_experience.py", "--rounds", *rounds, "--features", "all",
                            "--out", str(raw)], cwd=str(HERE.parent), check=True, env=dict(os.environ, **ENV))
        if not facts.exists():
            log(f"block {b}: extracting facts")
            run_parallel([(gpus[0], [PY, "scripts/extract_facts.py", "--raw", str(raw), "--out", str(facts)],
                           out / f"facts_c{b}.log")], out)
        if not prac.exists():
            subprocess.run([PY, "scripts/practice_contexts.py", "--raw", str(raw), "--out", str(prac), "--repeat", "3"],
                           cwd=str(HERE.parent), check=True, env=dict(os.environ, **ENV))
        # ---- consolidate: every world continues its adapter (one stream of worlds per GPU)
        deploys = [str(d / "deploy.jsonl") for d in acts] + [str(prac)]
        log(f"block {b}: consolidating cycle {b}")
        streams = []
        for gpu, ws in zip(gpus, groups):
            cmds = []
            for w in ws:
                ad = out / f"adapters_c{b}" / f"w{w}"
                if (ad / "meta.json").exists():
                    continue
                argv = [PY, "scripts/oel_consolidate.py", "--deploy", *deploys, "--experience", str(facts),
                        "--world", str(w), "--out", str(ad), "--steps", str(a.steps), "--lr", str(a.lr),
                        "--kl-mode", "tail", "--seed", str(100 + b)]
                if b > 0:
                    argv += ["--init-adapter", str(out / f"adapters_c{b - 1}" / f"w{w}")]
                cmds.append(" ".join(argv))
            if cmds:
                streams.append((gpu, ["bash", "-c", " && ".join(cmds)], out / f"consolidate_c{b}_gpu{gpu}.log"))
        if streams:
            run_parallel(streams, out)
    # ---- retention: the final adapter revisits the first objectives
    if a.revisit:
        last = len(blocks) - 1
        rf = lifetime_objectives(a.revisit)
        jobs = []
        for gi, (gpu, ws) in enumerate(zip(gpus, groups)):
            d = out / "revisit" / f"g{gi}"
            if finished(d):
                continue
            if d.exists():
                subprocess.run(["rm", "-rf", str(d)], check=True)
            jobs.append((gpu, [PY, "scripts/run_ornith_servicelab.py", "--mode", "lora", "--adapter",
                               str(out / f"adapters_c{last}"), "--worlds", ",".join(map(str, ws)), "--objectives",
                               ",".join(rf), "--index-offset", "100", "--seed", str(a.seed), "--out", str(d)],
                         out / f"revisit_g{gi}.log"))
        if jobs:
            log("revisit: final adapters on the first objectives")
            run_parallel(jobs, out)
    r = json.load(open(out / "run.json"))
    r["finished"] = time.time()
    json.dump(r, open(out / "run.json", "w"), indent=1)
    log("LIFETIME DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
