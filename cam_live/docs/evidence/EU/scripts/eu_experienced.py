"""EU: an experienced learner checkpoint for LA / LL - live attempt 4's final checkpoint (ckpt_00000093) with the
consequence head (readout + linear read-out, section consequence defaults) trained by replay on CAM's recorded
stores through the agent's own provider (predict.consequence.ConsequenceLoss), the experiential network frozen at
attempt 4's weights (so everything attempt 4 learned is kept; only the new head is fitted).

Protocol:
  1. inner validation (train-minus-inner -> inner) chooses the number of epochs;
  2. held-out report: trained on TRAIN, measured on HELD (never trained on), per objective family, against the
     heuristics (last outcome of the operation, the write rule, the repeat rule);
  3. the shipped checkpoint: the same recipe on all stores, written with save_checkpoint_at (manifest, sha256s,
     arch signature incl. the new head), optimizer states left out (stale after the head was added), plus a
     weights-only export.

    python eu_experienced.py --out-root runs/cam_live/eu/experienced
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List

import torch

sys.path.insert(0, os.path.dirname(__file__))
from eu_common import auc, brier, build, nll_bin, open_store  # noqa: E402
from eu_replay import executed, heuristics, novelty_targets, store_path  # noqa: E402

SRC = "/workspace/camlive/runs/cam_live/live/discord-100-planning-20261128T223555Z/checkpoints/ckpt_00000093"
ALL = ["live_104208Z", "live_144554Z", "live_223555Z", "stg_ev_EV0_s0", "stg_ev_EV0_s1", "stg_ev_EV0_s2",
       "stg_ev_EV1_s0", "stg_ev_EV1_s1", "stg_ev_EV1_s2", "stg_ev_EX_s0", "stg_ev_EX_s1", "stg_ev_EX_s2",
       "stg_gpu_A_s0", "stg_gpu_B_s0", "stg_gpu_Bp_s0", "stg_gpu_head_A_s1", "stg_gpu_head_B_s1", "stg_gpu_head_Bp_s1",
       "stg_gpu_sustained_Bp_s0", "stg_staging_Bp_s0"]
HELD = ["live_223555Z", "stg_gpu_head_A_s1", "stg_gpu_head_B_s1", "stg_gpu_head_Bp_s1", "stg_ev_EX_s2"]
INNER = ["live_144554Z", "stg_gpu_B_s0", "stg_ev_EX_s1"]


def family(r: Any, store: str) -> str:
    f = r.objective_family or "?"
    return ("live:" if store.startswith("live") else "workshop:" if store.startswith("la_") else "staging:") + f


def train_head(model, heads, stores, recs, names, epochs, lr, wd, seed, ccfg, eval_sets=None):
    from cam_live.predict.consequence import ConsequenceHead, ConsequenceLoss, HEAD_CONSEQUENCE
    head = model.head(HEAD_CONSEQUENCE)
    with torch.random.fork_rng(devices=[]):                       # a fresh head per protocol step (seeded)
        torch.manual_seed(6_000_011 + seed)
        fresh = ConsequenceHead(model.d_model, ccfg).to(model.device)
    head.load_state_dict(fresh.state_dict())
    lp = ConsequenceLoss(heads, ccfg)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    rng = random.Random(seed)
    curve = []
    for ep in range(epochs):
        batches = []
        for n in names:
            rs = list(recs[n])
            rng.shuffle(rs)
            batches += [(n, rs[i:i + 16]) for i in range(0, len(rs), 16)]
        rng.shuffle(batches)
        head.train()
        for n, chunk in batches:
            loss, _ = lp.loss(model, type("B", (), {"records": chunk})(), stores[n])
            if loss is None:
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
        if eval_sets:
            curve.append(measure(model, stores, recs, eval_sets)["_pooled_ok_nll"])
    return curve


@torch.no_grad()
def predict(model, store, recs):
    from cam_live.predict.consequence import C_OK, C_REFUSED, HEAD_CONSEQUENCE, consequence_forward
    head = model.head(HEAD_CONSEQUENCE)
    head.eval()
    out = {}
    for i in range(0, len(recs), 16):
        ch = recs[i:i + 16]
        o = consequence_forward(model, head, store, ch)
        cp, pn = o.class_probs()[:, 0].cpu(), o.p_new()[:, 0].cpu()
        for k, r in enumerate(ch):
            out[r.exp_id] = {"ok": float(cp[k, C_OK]), "ref": float(cp[k, C_REFUSED]), "new": float(pn[k])}
    return out


def measure(model, stores, recs, names):
    fam = defaultdict(lambda: defaultdict(list))
    for n in names:
        pr = predict(model, stores[n], recs[n])
        hh = heuristics(recs[n])
        nov = novelty_targets(recs[n])
        for idx, r in enumerate(recs[n]):
            f = family(r, n)
            y = int(str(r.result.status) == "ok")
            yr = int(str(r.result.status) == "denied")
            e = r.exp_id
            for key, val in (("ok", (pr[e]["ok"], y)), ("ref", (pr[e]["ref"], yr)), ("new", (pr[e]["new"], int(nov[e]))),
                             ("h_op_last", (hh[e]["op_last"], y)), ("h_rule", (hh[e]["rule"], y)),
                             ("h_rep", (hh[e]["rep_seen_new"], int(nov[e])))):
                fam[f][key].append(val)
                fam["_pooled"][key].append(val)
                if n.startswith("la_") and idx >= 6:      # past the decisions paired runs can share
                    fam[f + ":after_first_6"][key].append(val)
    res = {}
    for f, d in fam.items():
        res[f] = {"n": len(d["ok"]), "base_ok": sum(y for _, y in d["ok"]) / len(d["ok"]),
                  "ok_auc": auc(d["ok"]), "ok_brier": brier(d["ok"]), "ok_nll": nll_bin(d["ok"]),
                  "refused_auc": auc(d["ref"]), "new_auc": auc(d["new"]), "new_brier": brier(d["new"]),
                  "op_last_auc": auc(d["h_op_last"]), "op_last_brier": brier(d["h_op_last"]),
                  "rule_auc": auc(d["h_rule"]), "rep_seen_auc": auc(d["h_rep"]),
                  "base_brier": brier([(sum(y for _, y in d["ok"]) / len(d["ok"]), y) for _, y in d["ok"]])}
    res["_pooled_ok_nll"] = res["_pooled"]["ok_nll"]
    return res


def main():
    global ALL, HELD, INNER, SRC
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="/workspace/camlive/runs/cam_live/eu/experienced")
    ap.add_argument("--max-epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache", default="/workspace/camlive/runs/cam_live/eu/emb_cache.pt")
    ap.add_argument("--name", default="ckpt_00000094")
    ap.add_argument("--calibrate", action="store_true", help="temperatures fitted on the inner held-out split")
    ap.add_argument("--add", default="", help="further stores (comma-separated names)")
    ap.add_argument("--held-add", default="", help="further held-out stores")
    ap.add_argument("--inner-add", default="", help="further inner-validation stores")
    ap.add_argument("--src", default=SRC, help="source checkpoint (e.g. BB's Ornith agent_checkpoint; with EU_SET)")
    ap.add_argument("--all", default="", help="replace the store list (comma-separated names)")
    ap.add_argument("--held", default="", help="replace the held-out list")
    ap.add_argument("--inner", default="", help="replace the inner-validation list")
    a = ap.parse_args()
    SRC = a.src
    if a.all:
        ALL = [x for x in a.all.split(",") if x]
    if a.held:
        HELD = [x for x in a.held.split(",") if x]
    if a.inner:
        INNER = [x for x in a.inner.split(",") if x]
    ALL = ALL + [x for x in a.add.split(",") if x]
    HELD = HELD + [x for x in a.held_add.split(",") if x]
    INNER = INNER + [x for x in a.inner_add.split(",") if x]
    from cam_live.config import CamLiveConfig
    from cam_live.credit.checkpoint import export_weights, load_checkpoint, load_weights, save_checkpoint_at
    from cam_live.predict.consequence import ConsequenceConfig, HEAD_CONSEQUENCE
    from cam_live.predict.content import ensure_content_head
    from cam_live.predict.heads import attach_heads
    os.makedirs(a.out_root, exist_ok=True)
    src = os.path.join(a.out_root, "source_" + os.path.basename(os.path.normpath(SRC)))
    if not os.path.isdir(src):
        shutil.copytree(SRC, src)
    cfg = __import__("eu_common").load_cfg()
    cfg.device = "cuda"
    cfg.sections["consequence"] = {"enabled": True}
    ccfg = ConsequenceConfig.from_cfg(cfg)
    torch.manual_seed(a.seed)
    model = build(cfg, a.cache, "cuda")
    heads = attach_heads(model)
    ensure_content_head(model)
    state = load_checkpoint(src, map_location="cpu")
    rep = load_weights(model, state.weights, strict=False)
    report = {"source": SRC, "load_report": {k: (len(v) if isinstance(v, (list, dict)) else v)
                                             for k, v in getattr(rep, "__dict__", {}).items()}}
    for n, p in model.named_parameters():                   # the experiential network stays at attempt 4's weights
        p.requires_grad_(n.startswith("heads." + HEAD_CONSEQUENCE + "."))
    model.eval()
    stores = {n: open_store(store_path(n)) for n in ALL}
    recs = {n: executed(sorted(stores[n].all(), key=lambda r: (r.decision.ts, r.exp_id))) for n in ALL}
    train = [n for n in ALL if n not in HELD]
    t0 = time.time()
    inner_train = [n for n in train if n not in INNER]
    curve = train_head(model, heads, stores, recs, inner_train, a.max_epochs, a.lr, a.wd, a.seed, ccfg,
                       eval_sets=INNER)
    e_star = 1 + min(range(len(curve)), key=lambda i: curve[i])
    report.update({"inner_curve_ok_nll": curve, "epochs": e_star, "t_inner": time.time() - t0})
    print(json.dumps({"inner": [round(x, 4) for x in curve], "epochs": e_star}), flush=True)
    temp = None
    if a.calibrate:          # the temperatures of a head trained for e_star epochs, fitted where it was held out
        from cam_live.predict.consequence import consequence_forward, fit_temperature
        train_head(model, heads, stores, recs, inner_train, e_star, a.lr, a.wd, a.seed, ccfg)
        head = model.head(HEAD_CONSEQUENCE)
        head.eval()
        cl, nl, yc, yn = [], [], [], []
        lp = __import__("cam_live.predict.consequence", fromlist=["ConsequenceLoss"]).ConsequenceLoss(heads, ccfg)
        with torch.no_grad():
            for n in INNER:
                for i in range(0, len(recs[n]), 16):
                    ch = recs[n][i:i + 16]
                    o = consequence_forward(model, head, stores[n], ch)
                    c_, mc, n_, mn = lp.targets(stores[n], ch)
                    cl.append(o.cls[:, :, 0].cpu()); nl.append(o.novel[:, :, 0].cpu())
                    yc.append(c_); yn.append(n_)
        temp = fit_temperature(torch.cat(cl, 1), torch.cat(yc), torch.cat(nl, 1), torch.cat(yn))
        report["temperature"] = temp
        print(json.dumps({"temperature": temp}), flush=True)

    def set_temp():
        if temp is not None:
            model.head(HEAD_CONSEQUENCE).temp.copy_(torch.tensor(temp, device=model.device))
    train_head(model, heads, stores, recs, train, e_star, a.lr, a.wd, a.seed, ccfg)
    set_temp()
    held = measure(model, stores, recs, HELD)
    report["held_out"] = held
    for f, v in held.items():
        if isinstance(v, dict):
            print(f, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v.items()}, flush=True)
    train_head(model, heads, stores, recs, ALL, e_star, a.lr, a.wd, a.seed, ccfg)   # shipped: every store
    set_temp()
    names = {id(p): n for n, p in model.named_parameters()}
    new = {n: p.detach().cpu().contiguous().clone() for n, p in model.named_parameters()
           if n.startswith("heads." + HEAD_CONSEQUENCE + ".")}
    state.weights.setdefault("heads", {}).update(new)
    state.weights.setdefault("buffers", {})["heads." + HEAD_CONSEQUENCE + ".temp"] = \
        model.head(HEAD_CONSEQUENCE).temp.detach().cpu().clone()
    state.optimizers = {}
    sig = dict(state.arch_signature)
    hs = dict(sig.get("heads") or {})
    hs[HEAD_CONSEQUENCE] = {"group": "heads", "params": int(sum(t.numel() for t in new.values())),
                            "type": "ConsequenceHead"}
    sig["heads"] = hs
    state.arch_signature = sig
    state.extra = dict(state.extra or {})
    state.extra["eu_experienced"] = {"consequence_config": ccfg.__dict__, "trained_on": ALL, "held_out": HELD,
                                     "inner": INNER, "epochs": e_star,
                                     "held_out_report": "held_out_report.json", "frozen": "experiential network"}
    path = os.path.join(a.out_root, a.name)
    if os.path.exists(path):
        shutil.rmtree(path)
    info = save_checkpoint_at(path, state, parent=state.extra.get("checkpoint_id", "ckpt_00000093"),
                              notes="EU: attempt 4 + consequence head trained by replay on 20 stores")
    report["checkpoint"] = path
    ex = os.path.join(a.out_root, "weights_only_" + a.name.split("_")[-1])
    if os.path.exists(ex):
        shutil.rmtree(ex)
    report["weights_only"] = export_weights(path, ex)
    json.dump(report, open(os.path.join(a.out_root, f"held_out_report_{a.name}.json"), "w"), indent=1, default=str)
    print("saved", path, ex, flush=True)


if __name__ == "__main__":
    main()
