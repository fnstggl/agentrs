"""EU guard calibration: how much do Qwen3-4B's semantic embeddings of the SAME texts move when only the batch
composition changes (the slow step's cache invalidation re-embeds every window in new batches)? CPU, bf16 as
configured (an order-of-magnitude estimate; GPU kernels differ). Output: per-text relative L2 difference between
embeddings computed (a) in one call, (b) one text per call, (c) in shuffled batches of 3.

usage: EU_DEVICE=cpu eu_embed_noise.py DS.pkl OUT.json [N]"""
import json
import os
import pickle
import random
import sys
import time

import torch


def main(ds, out, n=48):
    from cam_live.config import CamLiveConfig
    from cam_live.nn.backbone import build_backbone
    from cam_live.nn.presets import NNConfig, resolve_core
    d = pickle.load(open(ds, "rb"))
    texts = []
    for it in d["items"].values():
        t = it["text"]
        if t and t.strip() and t not in texts:
            texts.append(t)
    random.Random(0).shuffle(texts)
    texts = texts[:int(n)]
    cfg = CamLiveConfig.load()
    cfg.device = os.environ.get("EU_DEVICE", "cpu")
    torch.set_num_threads(16)
    t0 = time.time()
    bb = build_backbone(cfg.backbone, NNConfig.from_cfg(cfg), resolve_core(cfg.core).d_model, torch.device(cfg.device),
                        cfg.seed)

    def fresh():
        bb._cache.clear()

    fresh()
    a = bb.embed(texts).float().clone()
    fresh()
    b = torch.stack([bb.embed([t])[0].float() for t in texts])
    fresh()
    order = list(range(len(texts)))
    random.Random(1).shuffle(order)
    c = torch.zeros_like(a)
    for i in range(0, len(order), 3):
        idx = order[i:i + 3]
        c[idx] = bb.embed([texts[j] for j in idx]).float()
    fresh()
    a2 = bb.embed(texts).float()

    def rel(x, y):
        return ((x - y).norm(dim=1) / y.norm(dim=1).clamp_min(1e-12)).tolist()
    res = {"n": len(texts), "seconds": time.time() - t0, "device": cfg.device, "dtype": cfg.backbone.dtype,
           "same_call_repeat": rel(a2, a), "single_vs_batched": rel(b, a), "batches_of_3_vs_batched": rel(c, a),
           "token_counts": [len(bb._encode(t)) for t in texts]}
    for k in ("same_call_repeat", "single_vs_batched", "batches_of_3_vs_batched"):
        v = sorted(res[k])
        res[k + "_quantiles"] = [v[int(q * (len(v) - 1))] for q in (0.0, 0.5, 0.9, 1.0)]
        print(k, [f"{x:.2e}" for x in res[k + "_quantiles"]], flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
