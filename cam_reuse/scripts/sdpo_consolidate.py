"""SDPO consolidation of one world's experience into a fresh LoRA (cam_reuse.path_a.sdpo): on-policy samples on the
world's stored decision contexts, real environment feedback for each sample, self-teacher with SDPO's reprompt.

    python sdpo_consolidate.py --deploy DIR/deploy.jsonl --features train --world 3 --out adapters_sdpo/w3"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

import torch  # noqa: E402

from cam_reuse.path_a.ornith_policy import OrnithPolicy  # noqa: E402
from cam_reuse.path_a.sdpo import sdpo_consolidate  # noqa: E402
from cam_reuse.path_a.servicelab_runner import TOOLS  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deploy", required=True, nargs="+")
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--features", default="train")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--prompts", type=int, default=2)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from cam_reuse.envs.servicelab import TEST_FEATURES, TRAIN_FEATURES
    keep = set(TRAIN_FEATURES) if a.features == "train" else set(TEST_FEATURES) if a.features == "test" else None
    recs = [json.loads(l) for p in a.deploy for l in open(p)]
    recs = [r for r in recs if int(r["world"]) == a.world and (keep is None or r["feature"] in keep)]
    t0 = time.time()
    P = OrnithPolicy("cuda", lora_rank=a.rank, gradient_checkpointing=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    hist = sdpo_consolidate(P, recs, TOOLS, steps=a.steps, prompts_per_step=a.prompts, n=a.n, lr=a.lr, seed=a.seed)
    with open(out / "sdpo_log.jsonl", "w") as f:
        for h in hist:
            f.write(json.dumps(h) + "\n")
    P.model.save_pretrained(str(out))
    meta = {"world": a.world, "n_records": len(recs), "deploy": a.deploy, "steps": a.steps, "prompts": a.prompts,
            "n": a.n, "lr": a.lr, "rank": a.rank, "seconds": time.time() - t0,
            "peak_gib": torch.cuda.max_memory_allocated() / 2 ** 30, "objective": "sdpo (alpha 0.5, top-100 + tail)"}
    json.dump(meta, open(out / "meta.json", "w"), indent=1)
    print(f"[sdpo] world {a.world} done: {meta}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
