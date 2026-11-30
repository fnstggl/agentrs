"""OEL consolidation of one world's experience into a fresh LoRA adapter (on-policy context distillation on that
world's stored deployment contexts; cam_reuse.path_a.consolidate).

    python oel_consolidate.py --deploy DIR/deploy.jsonl --experience experience.json --world 3 --out adapters/w3

Writes the PEFT adapter, consolidate_log.jsonl and meta.json (data, experience hash, hyperparameters)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

import torch  # noqa: E402

from cam_reuse.path_a.consolidate import consolidate  # noqa: E402
from cam_reuse.path_a.ornith_policy import OrnithPolicy  # noqa: E402
from cam_reuse.path_a.servicelab_runner import TOOLS  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deploy", required=True, nargs="+")
    ap.add_argument("--experience", required=True)
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init-adapter", default="", help="continue from this adapter (iterative OEL)")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--topk", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--features", default="")
    ap.add_argument("--kl-mode", default="oel", choices=["oel", "tail"])
    a = ap.parse_args()
    recs = [json.loads(l) for p in a.deploy for l in open(p)]
    recs = [r for r in recs if int(r["world"]) == a.world]
    if a.features:
        from cam_reuse.envs.servicelab import TRAIN_FEATURES, TEST_FEATURES
        parts = a.features.split(",")
        keep = set()
        for p_ in parts:
            keep |= set(TRAIN_FEATURES) if p_ == "train" else set(TEST_FEATURES) if p_ == "test" else {p_}
        practice = "practice" in parts                # self-posed practice contexts (scripts/practice_contexts.py)
        recs = [r for r in recs if r["feature"] in keep or (practice and r["feature"].startswith("practice:"))]
    experience = json.load(open(a.experience))[str(a.world)]
    if not experience:
        raise SystemExit(f"world {a.world}: empty experience")
    t0 = time.time()
    P = OrnithPolicy("cuda", lora_rank=0 if a.init_adapter else a.rank, adapter_path=a.init_adapter or None,
                     gradient_checkpointing=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "consolidate_log.jsonl", "w")

    def log(msg):
        print(msg, flush=True)

    hist = consolidate(P, recs, experience, TOOLS, steps=a.steps, batch=a.batch, lr=a.lr, topk=a.topk, seed=a.seed,
                       log=log, kl_mode=a.kl_mode)
    for h in hist:
        logf.write(json.dumps(h) + "\n")
    P.model.save_pretrained(str(out))
    meta = {"world": a.world, "n_records": len(recs), "deploy": a.deploy, "experience_sha256":
            hashlib.sha256(experience.encode()).hexdigest(), "experience_items": experience.count("- EXPERIENCE ITEM:"),
            "steps": a.steps, "batch": a.batch, "lr": a.lr, "rank": a.rank, "topk": a.topk,
            "init_adapter": a.init_adapter, "kl_mode": a.kl_mode, "seconds": time.time() - t0,
            "peak_gib": torch.cuda.max_memory_allocated() / 2 ** 30,
            "kl_first": hist[0]["kl_token"] if hist else None, "kl_last": hist[-1]["kl_token"] if hist else None}
    json.dump(meta, open(out / "meta.json", "w"), indent=1)
    log(f"[consolidate] world {a.world} done: {meta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
