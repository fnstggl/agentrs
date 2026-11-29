"""EU: embed every text of the extracted records with the real backbone (Qwen3-4B, LoRA at its zero
initialisation = the base model) exactly as CAM's tokenizer does (``_Backbone.embed``: standardised multi-depth
pooled states, cached as float16), and save the cache {sha256(text): fp16 [d_sem]} for model-free replays.

Holds the shared GPU lock while the backbone is loaded.

    python eu_embed.py DS_DIR OUT.pt
"""
from __future__ import annotations

import glob
import os
import pickle
import sys
import time

import torch


def all_texts(ds_dir):
    texts = []
    seen = set()

    def add(t):
        if t and t.strip() and t not in seen:
            seen.add(t)
            texts.append(t)
    for p in sorted(glob.glob(os.path.join(ds_dir, "*.pkl"))):
        d = pickle.load(open(p, "rb"))
        for it in d["items"].values():
            add(it["text"])
        for r in d["rows"]:
            add(r["goal_text"])
            add(r["chosen"]["render"])
            for c in r["candidates"]:
                add(c["render"])
            for o in r["obs"]:
                add(o["text"])
    return texts


def main(ds_dir, out):
    from cam_live.config import CamLiveConfig
    from cam_live.nn.backbone import _sha, build_backbone
    from cam_live.nn.gpu import free_gpu_memory, gpu_lock
    from cam_live.nn.presets import NNConfig, resolve_core
    texts = all_texts(ds_dir)
    print(len(texts), "texts", flush=True)
    cfg = CamLiveConfig.load()
    cfg.device = "cuda"
    cfg.backbone.embed_cache_items = 10 ** 7
    t0 = time.time()
    with gpu_lock(min_free_gb=10.0, timeout_s=4 * 3600.0, poll_s=2.0):
        print("lock after", round(time.time() - t0, 1), "s", flush=True)
        bb = build_backbone(cfg.backbone, NNConfig.from_cfg(cfg), resolve_core(cfg.core).d_model,
                            torch.device("cuda"), cfg.seed)
        t1 = time.time()
        bs = 64
        for i in range(0, len(texts), bs):
            bb.embed(texts[i:i + bs])
            if i % (bs * 20) == 0:
                print(i, round(time.time() - t1, 1), flush=True)
        cache = {k: v.clone() for k, v in bb._cache.items()}
        info = {"d_sem": bb.d_sem, "n_taps": bb.n_taps, "d_latent": bb.d_latent, "info": bb.info()}
        del bb
        free_gpu_memory()
    keys = {_sha(t) for t in texts}
    assert keys <= set(cache), "missing embeddings"
    torch.save({"cache": cache, "meta": info, "n_texts": len(texts)}, out)
    print("saved", out, len(cache), "embed s", round(time.time() - t1, 1), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
