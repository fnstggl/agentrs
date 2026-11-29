"""EU §1 replay: multi-horizon action-conditioned prediction of what the environment will show (predict.horizon) on
CAM's live stores, held out by run (train on two, measure on the third), full-size experiential network trained with
the agent's frequent prediction providers (world model, fast prior, content) + HorizonLoss, configured learning rates.

Arms (same seed, same batches):
  hz        full window, z_t + later actions
  hz_free   history-free: windows cut to goal / tools
  hz_noact  action-free: the belief b instead of z_t, no later actions
  hz_shuf   shuffled history: the window's items in random order (times re-sorted)
  hz_ac     hz + VICReg anti-collapse on the beliefs (collapse_weight 0.04)
Baselines on the same rows: unconditional (train mean / variance per horizon), copy-last (the previous window of the
same length, y_{t-k,k}, train-fitted variance). Collapse: CT's pairwise relative distance and effective rank of the
test store's beliefs before / after training.

    python eu_horizon.py --test live_223555Z --arms hz,hz_free,hz_noact,hz_shuf,hz_ac --epochs 6 --out OUT.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List

import torch

sys.path.insert(0, os.path.dirname(__file__))
from eu_common import Cut, Shuffle, build, open_store  # noqa: E402
from eu_replay import executed, store_path  # noqa: E402

LIVE = ("live_104208Z", "live_144554Z", "live_223555Z")


def stats(u: torch.Tensor) -> Dict[str, float]:
    u = u.double()
    n = u.shape[0]
    d = torch.cdist(u, u)
    pair = float(d.sum() / (n * (n - 1))) / max(float(u.norm(dim=1).mean()), 1e-12)
    c = u - u.mean(0, keepdim=True)
    s = torch.linalg.svdvals(c)
    return {"pairwise_rel_distance": pair, "effective_rank": float((s.pow(2).sum() ** 2) / s.pow(4).sum().clamp_min(1e-30))}


@torch.no_grad()
def beliefs(model: Any, store: Any, recs: List[Any]) -> torch.Tensor:
    from cam_live.learning_api import encode_decisions
    out = []
    for i in range(0, len(recs), 16):
        out.append(encode_decisions(model, store, recs[i:i + 16], grad=False).b.float().cpu())
    return torch.cat(out)


def gauss_nll(y: torch.Tensor, mu: torch.Tensor, var: torch.Tensor) -> float:
    return float((0.5 * ((y - mu) ** 2 / var + torch.log(2 * math.pi * var))).mean())


def baselines(rows_tr: List[Dict[str, Any]], rows_te: List[Dict[str, Any]], prev: Dict[Any, torch.Tensor]):
    """Unconditional and copy-last NLL per horizon (per dimension, nats)."""
    out = {}
    for k in sorted({r["k"] for r in rows_te}):
        tr = torch.stack([r["y"] for r in rows_tr if r["k"] == k]).double()
        te = [r for r in rows_te if r["k"] == k]
        Y = torch.stack([r["y"] for r in te]).double()
        mu, var = tr.mean(0), tr.var(0).clamp_min(1e-6)
        out[k] = {"n": len(te), "uncond": gauss_nll(Y, mu, var)}
        pr_tr = [(r["y"].double(), prev.get((r["exp_id"], k))) for r in rows_tr if r["k"] == k]
        pr_tr = [(y, p) for y, p in pr_tr if p is not None]
        pr_te = [(r["y"].double(), prev.get((r["exp_id"], k))) for r in te]
        if pr_tr:
            v = torch.stack([(y - p.double()) ** 2 for y, p in pr_tr]).mean(0).clamp_min(1e-6)
            yy = torch.stack([y for y, p in pr_te if p is not None])
            pp = torch.stack([p.double() for y, p in pr_te if p is not None])
            out[k]["copy_last"] = gauss_nll(yy, pp, v)
            out[k]["copy_last_n"] = len(yy)
    return out


def previous_windows(model: Any, store: Any, recs: List[Any], horizons) -> Dict[Any, torch.Tensor]:
    """y_{t-k,k} for every record t: the content of the k decisions before t (copy-last baseline)."""
    from cam_live.predict.content import content_target_for, returned_items
    by_obj = defaultdict(list)
    for r in recs:
        by_obj[r.objective_id].append(r)
    out = {}
    for rs in by_obj.values():
        rs.sort(key=lambda r: (r.decision.ts, r.exp_id))
        for i, r in enumerate(rs):
            for k in horizons:
                if i - k < 0:
                    continue
                items = [it for x in rs[i - k:i] for it in returned_items(store, x)]
                if items:
                    y, m = content_target_for(model)(model, [items])
                    if bool(m[0]):
                        out[(r.exp_id, k)] = y[0]
    return out


def run_arm(a: Any, cfg: Any, arm: str, train: List[str], test: str) -> Dict[str, Any]:
    from cam_live.learning_api import encode_decisions
    from cam_live.nn.api import GROUP_EXPERIENTIAL, GROUP_HEADS
    from cam_live.predict.content import ContentLoss, ensure_content_head
    from cam_live.predict.heads import attach_heads
    from cam_live.predict.horizon import HorizonConfig, HorizonLoss, Timeline, ensure_horizon_head, horizon_nll
    from cam_live.predict.providers import FastPriorLoss, WorldModelLoss
    torch.manual_seed(a.seed)
    model = build(cfg, a.cache, a.device)
    heads = attach_heads(model)
    ensure_content_head(model)
    hcfg = HorizonConfig(enabled=True, action_free=arm.startswith("hz_noact"), recent_skip=a.skip,
                         inputs="belief" if arm.startswith("hzb") else "z",
                         collapse_weight=a.collapse if arm.endswith(("_ac", "_acb")) else 0.0, seed=a.seed)
    ensure_horizon_head(model, hcfg)
    cut = 0 if arm.endswith("_free") else None
    shuf = arm.endswith("_shuf")
    import zlib

    import cam_live.predict.horizon as HZ

    def ctx_filter(c):
        fixed = [it for it in c if it.kind in ("goal", "tool")]
        rest = [it for it in c if it.kind not in ("goal", "tool")]
        if cut is not None:
            return fixed + (rest[-cut:] if cut > 0 else [])
        if shuf:
            import random as _r
            rng = _r.Random(zlib.crc32(("%d|%d|" % (a.seed, len(rest)) + "|".join(it.ref for it in rest[-3:])).encode()))
            rest = list(rest)
            rng.shuffle(rest)
            return fixed + rest
        return c
    HZ.CONTEXT_FILTER = ctx_filter if (cut is not None or shuf) else None
    provs = [WorldModelLoss(heads), FastPriorLoss(heads), ContentLoss(heads), HorizonLoss(heads, hcfg)]
    groups = model.param_groups()
    o = cfg.optim
    pe = [p for p in groups[GROUP_EXPERIENTIAL] if p.requires_grad]
    ph = [p for p in groups[GROUP_HEADS] if p.requires_grad]
    opt = torch.optim.AdamW([{"params": pe, "lr": o.lr_experiential}, {"params": ph, "lr": o.lr_heads}],
                            weight_decay=0.0)
    stores = {n: open_store(store_path(n)) for n in train + [test]}
    recs = {n: executed(sorted(stores[n].all(), key=lambda r: (r.decision.ts, r.exp_id))) for n in stores}
    t0 = time.time()
    with Cut(model, cut), Shuffle(model, shuf, a.seed):
        b0 = beliefs(model, stores[test], recs[test])
    res = {"arm": arm, "train": train, "test": test, "epochs": a.epochs, "seed": a.seed,
           "collapse_before": stats(b0), "curve": []}
    rng = random.Random(a.seed)
    tr = [(n, r) for n in train for r in recs[n]]
    for ep in range(a.epochs):
        rng.shuffle(tr)
        by = defaultdict(list)
        for n, r in tr:
            by[n].append(r)
        batches = [(n, rs[i:i + a.batch]) for n, rs in by.items() for i in range(0, len(rs), a.batch)]
        rng.shuffle(batches)
        for n, chunk in batches:
            with Cut(model, cut), Shuffle(model, shuf, a.seed):
                batch = encode_decisions(model, stores[n], chunk, with_next=True)
                opt.zero_grad(set_to_none=True)
                total = None
                for p in provs:
                    l, _m = p.loss(model, batch, stores[n])
                    if l is not None:
                        total = p.weight * l if total is None else total + p.weight * l
            if total is None:
                continue
            total.backward()
            torch.nn.utils.clip_grad_norm_(pe, 1.0)
            torch.nn.utils.clip_grad_norm_(ph, 1.0)
            opt.step()
        if (ep + 1) in a.eval_at:
            model.eval()
            with Cut(model, cut), Shuffle(model, shuf, a.seed):
                te = horizon_nll(model, stores[test], recs[test], hcfg, Timeline())
            per_k = defaultdict(list)
            for r in te:
                per_k[r["k"]].append(r["nll"])
            res["curve"].append({"epoch": ep + 1, "nll": {k: sum(v) / len(v) for k, v in per_k.items()},
                                 "n": {k: len(v) for k, v in per_k.items()}, "t": time.time() - t0})
            print(json.dumps({"arm": arm, "test": test, "epoch": ep + 1,
                              "nll": {k: round(v, 4) for k, v in res["curve"][-1]["nll"].items()}}), flush=True)
            model.train()
    model.eval()
    with Cut(model, cut), Shuffle(model, shuf, a.seed):
        te = horizon_nll(model, stores[test], recs[test], hcfg, Timeline())
        trr = []
        for n in train:
            trr += horizon_nll(model, stores[n], recs[n], hcfg, Timeline())
        b1 = beliefs(model, stores[test], recs[test])
    prev = {}
    for n in train + [test]:
        prev.update(previous_windows(model, stores[n], recs[n], hcfg.horizons))
    res["baselines"] = baselines(trr, te, prev)
    # the model's mean with a train-fitted per-dimension variance (the same treatment as the baselines), and MSEs
    cal = {}
    for k in hcfg.horizons:
        tr_k = [r for r in trr if r["k"] == k and r["mean"] is not None]
        te_k = [r for r in te if r["k"] == k and r["mean"] is not None]
        if not tr_k or not te_k:
            continue
        v = torch.stack([(r["y"].double() - r["mean"].double()) ** 2 for r in tr_k]).mean(0).clamp_min(1e-6)
        Y = torch.stack([r["y"].double() for r in te_k])
        M = torch.stack([r["mean"].double() for r in te_k])
        mu_tr = torch.stack([r["y"].double() for r in tr_k]).mean(0)
        cp = [(r["y"].double(), prev.get((r["exp_id"], k))) for r in te_k]
        cp = [(y, p_.double()) for y, p_ in cp if p_ is not None]
        cal[k] = {"nll_calibrated": gauss_nll(Y, M, v), "mse_model": float(((Y - M) ** 2).mean()),
                  "mse_uncond": float(((Y - mu_tr) ** 2).mean()),
                  "mse_copy_last": float(torch.stack([((y - p_) ** 2).mean() for y, p_ in cp]).mean()) if cp else None,
                  "n": len(te_k)}
    res["calibrated"] = cal
    res["final_nll"] = {k: sum(r["nll"] for r in te if r["k"] == k) / max(1, sum(1 for r in te if r["k"] == k))
                        for k in hcfg.horizons}
    res["per_row"] = [{"exp_id": r["exp_id"], "k": r["k"], "nll": r["nll"]} for r in te]
    res["collapse_after"] = stats(b1)
    print(json.dumps({"arm": arm, "test": test, "final": {k: round(v, 4) for k, v in res["final_nll"].items()},
                      "baselines": {k: {kk: round(vv, 4) if isinstance(vv, float) else vv for kk, vv in v.items()}
                                    for k, v in res["baselines"].items()},
                      "calibrated": {k: {kk: round(vv, 4) if isinstance(vv, float) else vv for kk, vv in v.items()}
                                     for k, v in res["calibrated"].items()},
                      "collapse": [res["collapse_before"], res["collapse_after"]]}), flush=True)
    del model, opt
    torch.cuda.empty_cache()
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--arms", default="hz,hz_free,hz_noact,hz_shuf,hz_ac")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--eval-at", default="2,4,6")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--collapse", type=float, default=0.04)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-skip", dest="skip", action="store_false")
    ap.add_argument("--cache", default="/workspace/camlive/runs/cam_live/eu/emb_cache.pt")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    a.eval_at = {int(x) for x in a.eval_at.split(",") if x}
    from cam_live.config import CamLiveConfig
    cfg = __import__("eu_common").load_cfg()
    cfg.device = a.device
    cfg.seed = a.seed
    train = [n for n in LIVE if n != a.test]
    results = []
    for arm in a.arms.split(","):
        results.append(run_arm(a, cfg, arm, train, a.test))
        json.dump(results, open(a.out, "w"), indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
