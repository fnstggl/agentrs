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


def main(ds_dir, out, base=None):
    from cam_live.config import CamLiveConfig
    from cam_live.nn.backbone import _sha, build_backbone
    from cam_live.nn.gpu import free_gpu_memory, gpu_lock
    from cam_live.nn.presets import NNConfig, resolve_core
    texts = []
    for d in ds_dir.split(","):
        texts += [t for t in all_texts(d) if t not in set(texts)]
    old = {}
    if base:
        old = torch.load(base, map_location="cpu", weights_only=False)["cache"]
    from cam_live.nn.backbone import _sha as _s
    todo_texts = [t for t in texts if _s(t) not in old]
    print(len(texts), "texts,", len(todo_texts), "to embed", flush=True)
    full_texts, texts = texts, todo_texts
    import contextlib
    dev = os.environ.get("EU_DEVICE", "cuda")
    cfg = __import__("eu_common").load_cfg()
    cfg.device = dev
    cfg.backbone.embed_cache_items = 10 ** 7
    t0 = time.time()
    # EU_LOCK=0: tiny test checkpoints only (no big model is loaded); a real backbone always takes the shared lock
    # queue on the lock first; once it is held, wait (up to EU_MEM_WAIT_S) for EU_MIN_FREE_GB free - the other
    # tenants move their models to host memory 120 s after losing the lock (AU offload) - else release and fail
    need = float(os.environ.get("EU_MIN_FREE_GB", "10"))
    lock = gpu_lock(timeout_s=4 * 3600.0, poll_s=2.0) if (
        dev == "cuda" and os.environ.get("EU_LOCK", "1") != "0") else contextlib.nullcontext()
    with lock:
        print("lock after", round(time.time() - t0, 1), "s", flush=True)
        if dev == "cuda":
            t_mem = time.time()
            while torch.cuda.mem_get_info()[0] / 2 ** 30 < need:
                if time.time() - t_mem > float(os.environ.get("EU_MEM_WAIT_S", "180")):
                    raise SystemExit(f"only {torch.cuda.mem_get_info()[0] / 2 ** 30:.1f} GB free after "
                                     f"{time.time() - t_mem:.0f} s with the lock held (need {need}): released")
                time.sleep(5)
            print(f"{torch.cuda.mem_get_info()[0] / 2 ** 30:.1f} GB free after {time.time() - t_mem:.0f} s", flush=True)
        bb = build_backbone(cfg.backbone, NNConfig.from_cfg(cfg), resolve_core(cfg.core).d_model,
                            torch.device(dev), cfg.seed)
        t1 = time.time()
        bs = int(os.environ.get("EU_EMBED_BS", "64"))
        for i in range(0, len(texts), bs):
            bb.embed(texts[i:i + bs])
            if i % (bs * 20) == 0:
                print(i, round(time.time() - t1, 1), flush=True)
        cache = dict(old)
        cache.update({k: v.clone() for k, v in bb._cache.items()})
        info = {"d_sem": bb.d_sem, "n_taps": bb.n_taps, "d_latent": bb.d_latent, "info": bb.info()}
        del bb
        free_gpu_memory()
    keys = {_sha(t) for t in full_texts}
    assert keys <= set(cache), "missing embeddings"
    torch.save({"cache": cache, "meta": info, "n_texts": len(texts)}, out)
    print("saved", out, len(cache), "embed s", round(time.time() - t1, 1), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
