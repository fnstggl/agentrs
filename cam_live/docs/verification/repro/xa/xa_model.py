"""XA stages 1-5 on the full-size Ornith-based CAM network, recomputed on identical recorded situations and candidate
sets: Ornith-1.5-9B embeddings of every text (cache, LoRA at zero; the 50m experiential core, encoders, trunk, world /
evaluator / policy / content / consequence heads are the real modules), weights = fresh seeded init or a checkpoint
(EU's ckpt_orn_cq1o / ckpt_orn_cq2o, live attempt 5's ckpt_00000064). CPU.

Per record and history condition (full window / history-free = goal + tools only / newest item only / shuffled
history): belief b, every candidate's decision latent z, the world model's predicted mean of every query the
candidate was asked (fast layer at its prior, i.e. the network alone), the consequence head's p(ok) / p(refused) /
p(new), the goal evaluator's success logit, the policy head's logit. Saved as one .pt per (weights, dataset) under
runs/cam_live/xa/feats/; analysed by xa_analyse.py.

    python xa_model.py --weights fresh|cq1o|cq2o|ck64 --datasets live_a5,live_a6s1,ws_runs7_B_s0,...
"""
from __future__ import annotations

import argparse
import dataclasses as dc
import os
import random
import sys
import time
import zlib
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.dirname(__file__))
X = "/workspace/camlive/runs/cam_live/xa"
CODE = X + "/code_c78b1b26/cam_live"
sys.path.insert(0, CODE + "/docs/evidence/EU/scripts")
from eu_common import build, open_store  # noqa: E402

WEIGHTS = {"fresh": None,
           "cq1o": "/workspace/camlive/runs/cam_live/eu/ornith/attempt5/OC_cq/checkpoints/ckpt_orn_cq1o",
           "cq2o": "/workspace/camlive/runs/cam_live/eu/ornith/attempt5/OC_cq_v2/checkpoints/ckpt_orn_cq2o",
           "ck64": "/workspace/camlive/runs/cam_live/live/discord-100-planning-20261129T131315Z/checkpoints/ckpt_00000064"}
STORES = {"live_a5": "/workspace/camlive/runs/cam_live/live/discord-100-planning-20261129T131315Z/learner/experience.sqlite",
          "live_a6s1": X + "/data/live/a6_snap1/experience.sqlite"}
CONDS = ("full", "free", "last1", "shuf")


def store_path(name):
    if name == "ws_ornith_XAo":
        return X + "/ws_ornith/XAo_s0/agent/learner/experience.sqlite"
    return STORES.get(name) or f"{X}/data/la/{name[3:]}/experience.sqlite"


def load_cfg():
    from cam_live.config import CamLiveConfig
    cfg = CamLiveConfig.load(CODE + "/configs/ornith_live6.yaml")
    cfg.device = "cpu"
    return cfg


def build_model(cfg, weights, cache):
    from cam_live.predict.consequence import ConsequenceConfig, ensure_consequence_head
    from cam_live.predict.content import ensure_content_head
    from cam_live.predict.heads import attach_heads
    torch.manual_seed(int(cfg.seed))
    model = build(cfg, cache, "cpu")
    heads = attach_heads(model)
    ensure_content_head(model)
    ccfg = ConsequenceConfig.from_cfg(cfg)
    head = ensure_consequence_head(model, dc.replace(ccfg, enabled=True))
    rep = None
    if weights:
        from safetensors.torch import load_file
        sd = {}
        for g in ("experiential", "heads"):
            p = os.path.join(weights, "weights", f"{g}.safetensors")
            if os.path.exists(p):
                sd.update(load_file(p, device="cpu"))
        rep = {k: len(v) for k, v in model.load_trainable_state(sd, strict=False).items()}
        p = os.path.join(weights, "weights", "buffers.safetensors")      # frozen prior nets, normalisers, temp
        if os.path.exists(p):
            own = model.state_dict()
            bufs = {k: v for k, v in load_file(p, device="cpu").items() if k in own and own[k].shape == v.shape}
            model.load_state_dict(bufs, strict=False)
            rep["buffers"] = len(bufs)
    model.eval()
    return model, heads, head, rep


def condition(items, cond, seed=0):
    fixed = [it for it in items if it.kind in ("goal", "tool")]
    rest = [it for it in items if it.kind not in ("goal", "tool")]
    if cond == "full":
        return fixed + rest
    if cond == "free":
        return fixed
    if cond == "last1":
        return fixed + rest[-1:]
    if cond == "shuf":
        times = sorted(it.ts for it in rest)
        rng = random.Random(zlib.crc32(("%d|%d|" % (seed, len(rest)) + "|".join(it.ref for it in rest[-3:])).encode()))
        perm = list(rest)
        rng.shuffle(perm)
        return fixed + [dc.replace(it, ts=t) for it, t in zip(perm, times)]
    raise ValueError(cond)


def _pred_self(cfg):
    from cam_live.predict.predictor import Predictor
    s = SimpleNamespace(cfg=SimpleNamespace(fast_binary_offset=bool(cfg.section("predict").get("fast_binary_offset", False))
                                            if hasattr(cfg, "section") and cfg.section("predict") else False))
    s._supports = lambda fast, kind: False
    s._bin_ref = lambda phi: Predictor._bin_ref(s, phi)
    s._view = lambda wb: Predictor._view(s, wb)
    s._means = lambda v, f: Predictor._means(s, v, f)
    return s


@torch.no_grad()
def record_feats(model, heads, head, store, r, cond, ps):
    from cam_live.predict.heads import canonical_query, world_batch
    ctx = condition(store.items(r.context_item_refs, missing_ok=True), cond)
    tok = model.tokenize([ctx])
    co = model.core_forward(tok, None)
    cands = list(r.decision.candidates)
    acts = [c.action for c in cands]
    e_a, _ = model.encode_actions([acts])
    e_g = model.encode_goals([r.goal_text])
    z = model.decision_latent(co.b, e_a, e_g)
    now = float(r.decision.ts)
    r_a = head.read(model, tok, co.h, [acts], e_a, torch.tensor([now], dtype=torch.float64))
    o = head(head.first_input(z, e_a), r_a)
    cp = o.class_probs()[0]
    out = {"exp_id": r.exp_id, "decision_id": r.decision.decision_id, "objective_id": r.objective_id,
           "b": co.b[0].float().clone(), "z": z[0].float().clone(), "r": r_a[0].float().clone(),
           "p_ok": cp[:, 0].double().clone(), "p_refused": cp[:, 1].double().clone(), "p_new": o.p_new()[0].double().clone(),
           "chosen_index": int(r.decision.chosen_index)}
    # world model on every query the candidate was asked (canonical metric names), the network alone (no fast layer)
    canon = [[canonical_query(p.query, [a.action_id]) for p in c.predictions
              if p.query is not None and not p.query.metric.startswith(("action.ok.consequence",))] for a, c in zip(acts, cands)]
    wm = [dict() for _ in acts]
    if any(canon):
        wb = world_batch(model, heads, z[0], [[(q, None) for q in row] for row in canon])
        mean, epi = ps._means(ps._view(wb), None)
        for i, row in enumerate(canon):
            for j, q in enumerate(row):
                wm[i][q.metric] = (float(mean[i, j]), float(epi[i, j]))
    out["wm"] = wm
    horizon = torch.tensor([3600.0], dtype=torch.float64)
    ev = heads.evaluator.forward_candidates(z, e_g, horizon, scale=torch.tensor([1.0]))
    out["eval_logit"] = ev.success_logit[0].double().clone()
    pol = heads.policy(z, torch.ones(1, len(acts), dtype=torch.bool), co.b)
    lg = getattr(pol, "logits", pol[0] if isinstance(pol, tuple) else pol)
    out["policy_logit"] = lg[0].double().clone()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--conds", default=",".join(CONDS))
    ap.add_argument("--cache", default=X + "/emb_cache_xa.pt")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--tag", default="", help="output tag (default: the weights name)")
    ap.add_argument("--collect-missing", default="", help="only list the texts missing from the cache (pickle)")
    ap.add_argument("--state", default="", help="a trainable_state() .pt instead of --weights (replay-trained arms)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cfg = load_cfg()
    model, heads, head, rep = build_model(cfg, WEIGHTS.get(a.weights), a.cache)
    if a.state:
        rep = {k: len(v) for k, v in model.load_trainable_state(torch.load(a.state, map_location="cpu"), strict=False).items()}
        model.eval()
    print(a.weights, "loaded", rep, flush=True)
    ps = _pred_self(cfg)
    from eu_replay import executed
    missing = {}
    if a.collect_missing:
        from cam_live.nn.backbone import _sha
        bb, orig = model.backbone, model.backbone.embed

        def emb(texts, **kw):
            for t in texts:
                if _sha(t) not in bb._cache:
                    missing[_sha(t)] = t
            return orig(texts, **kw)
        bb.embed = emb
    os.makedirs(X + "/feats", exist_ok=True)
    for name in a.datasets.split(","):
        st = open_store(store_path(name))
        recs = [r for r in executed(sorted(st.all(), key=lambda r: (r.decision.ts, r.exp_id)))
                if r.decision is not None and len(r.decision.candidates) >= 1]
        t0 = time.time()
        res = {"weights": a.weights, "state": a.state, "dataset": name, "loaded": rep, "conds": {}}
        for cond in a.conds.split(","):
            res["conds"][cond] = [record_feats(model, heads, head, st, r, cond, ps) for r in recs]
        res["misses"] = model.backbone.misses
        if a.collect_missing:
            import pickle
            pickle.dump({"name": "missing", "rows": [], "items": {i: {"text": t} for i, t in enumerate(missing.values())}},
                        open(a.collect_missing, "wb"))
            print(name, len(missing), "missing texts so far", flush=True)
            continue
        tag = a.tag or (a.weights if not a.state else os.path.splitext(os.path.basename(a.state))[0])
        torch.save(res, f"{X}/feats/{tag}__{name}.pt")
        print(name, len(recs), "records", round(time.time() - t0, 1), "s, misses", model.backbone.misses, flush=True)


if __name__ == "__main__":
    main()
