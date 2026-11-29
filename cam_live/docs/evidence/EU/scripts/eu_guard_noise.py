"""EU guard calibration, step 2: what the slow-step guard sees for a NULL step (the model unchanged).

The guard's held-out cells (ContinualLearner._validation_cells: each provider's loss on its fixed validation sample,
in slow_guard_chunks chunks) are computed for attempt 4's final weights on attempt 4's own store, then again:
  * unchanged (re-evaluation determinism);
  * with every cached semantic embedding perturbed by relative noise eps (the size of the re-embedding noise a slow
    step causes by invalidating the embedding cache: batch composition changes the bf16 numerics; eu_embed_noise.py),
    over several noise seeds.
Each null 'step' is judged by the legacy per-provider rule and by the calibrated rule (eu_guard_replay.py): a
rejection of a null step is a false veto.

The 50m core reads Qwen3-4B embeddings from the cache (CachedBackbone); providers that need the LM itself
(bridge_grounding) are not evaluated here.

usage: eu_guard_noise.py OUT.json [eps,eps,...] [seeds]"""
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from eu_common import build, open_store  # noqa: E402
from eu_guard_replay import calibrated  # noqa: E402
from eu_replay import store_path  # noqa: E402

CK93 = "/workspace/camlive/runs/cam_live/live/discord-100-planning-20261128T223555Z/checkpoints/ckpt_00000093"


def main(out, eps_list="1e-4,3e-4,1e-3,3e-3", seeds="8"):
    from cam_live.credit.checkpoint import load_checkpoint, load_weights
    from cam_live.credit.learner import ContinualLearner, LearnerSettings
    from cam_live.predict.content import ContentLoss, ensure_content_head
    from cam_live.predict.heads import attach_heads
    from cam_live.predict.providers import FastPriorLoss, WorldModelLoss
    cfg = __import__("eu_common").load_cfg()
    cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    model = build(cfg, "/workspace/camlive/runs/cam_live/eu/emb_cache_v2.pt", cfg.device)
    heads = attach_heads(model)
    ensure_content_head(model)
    st = load_checkpoint(CK93, map_location="cpu")
    load_weights(model, st.weights, strict=False)
    store = open_store(store_path("live_223555Z"))
    L = ContinualLearner(model, store, cfg, settings=LearnerSettings.from_cfg(cfg, val_split="segment",
                                                                             holdout_experiments=False))
    for p in (WorldModelLoss(heads), FastPriorLoss(heads), ContentLoss(heads)):
        L.register(p)
    L.refresh_eligibility(full=True)
    base = L._validation_cells()
    again = L._validation_cells()
    res = {"providers": sorted({k for k, _ in base}), "n_cells": len(base),
           "repeat_max_abs_diff": max(abs(again[k] - base[k]) for k in base),
           "chunks": {p: sum(1 for k, _ in base if k == p) for p in {k for k, _ in base}}, "eps": {}}
    print("cells", res["n_cells"], res["chunks"], "repeat max |diff|", res["repeat_max_abs_diff"], flush=True)
    bb = model.backbone
    orig = {k: v.clone() for k, v in bb._cache.items()}
    for eps in [float(e) for e in eps_list.split(",")]:
        rows = []
        for s in range(int(seeds)):
            g = torch.Generator().manual_seed(1000 + s)
            for k, v in orig.items():
                x = v.float()
                n = torch.randn(x.shape, generator=g)
                bb._cache[k] = (x + eps * x.norm() / math.sqrt(x.numel()) * n).to(v.dtype)
            after = L._validation_cells()
            per = L._guard_verdict(base, after)["by_provider"]
            row = {}
            for name, v in per.items():
                ok_cal, tol_cal = calibrated(v, 1e-3, 0.01, 2.0)
                row[name] = {"d": v["paired_change"], "rel": v["paired_change"] / abs(v["validation_before"]),
                             "se": v["paired_se"], "n": v["n_chunks"], "legacy_reject": not v["accepted"],
                             "legacy_tol": v["tolerance"], "calibrated_reject": not ok_cal, "calibrated_tol": tol_cal}
            rows.append(row)
        for k in orig:
            bb._cache[k] = orig[k]
        summ = {}
        for name in rows[0]:
            r = [x[name] for x in rows]
            summ[name] = {"median_abs_rel": sorted(abs(x["rel"]) for x in r)[len(r) // 2],
                          "max_abs_rel": max(abs(x["rel"]) for x in r),
                          "legacy_false_vetoes": sum(x["legacy_reject"] for x in r),
                          "calibrated_false_vetoes": sum(x["calibrated_reject"] for x in r), "trials": len(r)}
        steps_legacy = sum(any(x[n]["legacy_reject"] for n in x) for x in rows)
        steps_cal = sum(any(x[n]["calibrated_reject"] for n in x) for x in rows)
        res["eps"][str(eps)] = {"by_provider": summ, "null_steps_vetoed_legacy": steps_legacy,
                                "null_steps_vetoed_calibrated": steps_cal, "trials": len(rows), "rows": rows}
        print(f"eps {eps:g}: null steps vetoed legacy {steps_legacy}/{len(rows)}, calibrated {steps_cal}/{len(rows)}; "
              + "; ".join(f"{n} |rel| med {v['median_abs_rel']:.1e} max {v['max_abs_rel']:.1e}" for n, v in summ.items()),
              flush=True)
    json.dump(res, open(out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main(*sys.argv[1:])
