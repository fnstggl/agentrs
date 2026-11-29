"""EU fast probe: the consequence head (readout + MLP) on CAM's real records with the experiential network's encoding
FROZEN (at its seeded initialisation, or at saved weights), all inputs precomputed once. Isolates whether the
readout over CAM's item tokens can learn the history-dependent consequences and transfer across runs.

    python eu_probe.py --train a,b --test c --arms ro,z,ro_cut3,ro_free --epochs 40 --out OUT.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections import defaultdict
from typing import Any, Dict, List

import torch

sys.path.insert(0, os.path.dirname(__file__))
from eu_common import auc, boot_auc_diff, brier, build, nll_bin, open_store  # noqa: E402
from eu_replay import executed, heuristics, novelty_targets, store_path  # noqa: E402


@torch.no_grad()
def precompute(model: Any, store: Any, recs: List[Any]) -> List[Dict[str, Any]]:
    from cam_live.predict.consequence import outcome_class
    out = []
    for i in range(0, len(recs), 16):
        chunk = recs[i:i + 16]
        ctx = [store.items(r.context_item_refs) for r in chunk]
        tok = model.tokenize(ctx)
        co = model.core_forward(tok, None)
        acts = [[r.decision.chosen] for r in chunk]
        e_a, _ = model.encode_actions(acts)
        e_g = model.encode_goals([r.goal_text for r in chunk])
        z = model.decision_latent(co.b, e_a, e_g)
        c_a, _ = model.action_content(acts)
        for k, r in enumerate(chunk):
            n = int(tok.pad_mask[k].sum())
            kinds = [it.kind for it in ctx[k]][-n:] if n else []
            fixed = torch.tensor([kd in ("goal", "tool") for kd in kinds], dtype=torch.bool)
            out.append({"exp_id": r.exp_id, "c": tok.content[k, :n].half().cpu(), "x": tok.x[k, :n].half().cpu(),
                        "h": co.h[k, :n].half().cpu(), "time": tok.time[k, :n].cpu(), "fixed": fixed,
                        "kind": tok.kind_ids[k, :n].cpu(),
                        "z": z[k, 0].cpu(), "e_a": e_a[k, 0].cpu(), "c_a": c_a[k, 0].cpu(), "now": float(r.decision.ts),
                        "y": outcome_class(r.result.status)})
    return out


def collate(rows: List[Dict[str, Any]], cut: Any, dev: str):
    T = max(1, max(len(r["c"]) for r in rows))
    B, D = len(rows), rows[0]["z"].shape[-1]
    c = torch.zeros(B, T, D)
    x = torch.zeros(B, T, D)
    h = torch.zeros(B, T, D)
    pad = torch.zeros(B, T, dtype=torch.bool)
    dt = torch.zeros(B, T, dtype=torch.float64)
    kind = torch.zeros(B, T, dtype=torch.long)
    for i, r in enumerate(rows):
        n = len(r["c"])
        c[i, :n], x[i, :n], h[i, :n] = r["c"].float(), r["x"].float(), r["h"].float()
        keep = torch.ones(n, dtype=torch.bool)
        if cut is not None:
            keep = r["fixed"].clone()
            rest = (~r["fixed"]).nonzero().flatten()
            if cut > 0 and len(rest):
                keep[rest[-cut:]] = True
        pad[i, :n] = keep
        dt[i, :n] = (r["now"] - r["time"].double()).clamp_min(0.0)
        kind[i, :n] = r["kind"]
    z = torch.stack([r["z"] for r in rows])[:, None]
    e_a = torch.stack([r["e_a"] for r in rows])[:, None]
    c_a = torch.stack([r["c_a"] for r in rows])[:, None]
    return [t.to(dev) for t in (c_a, e_a, c, h, x, pad, dt, z, kind)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--arms", default="ro,z,ro_cut3,ro_free")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache", default="/workspace/camlive/runs/cam_live/eu/emb_cache.pt")
    ap.add_argument("--weights", default="", help="trainable state to load into the model before precomputing")
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    from cam_live.config import CamLiveConfig
    from cam_live.predict.consequence import C_OK, C_REFUSED, ConsequenceConfig, ConsequenceHead
    cfg = __import__("eu_common").load_cfg()
    cfg.device = "cuda"
    cfg.seed = a.seed
    torch.manual_seed(a.seed)
    model = build(cfg, a.cache, "cuda")
    model.keep_content = True
    if a.weights:
        rep = model.load_trainable_state(torch.load(a.weights, map_location="cuda"), strict=False)
        print("loaded", {k: len(v) for k, v in rep.items()}, flush=True)
    model.eval()
    train, test = a.train.split(","), a.test.split(",")
    data, recs = {}, {}
    for n in train + test:
        st = open_store(store_path(n))
        recs[n] = executed(sorted(st.all(), key=lambda r: (r.decision.ts, r.exp_id)))
        data[n] = precompute(model, st, recs[n])
        nov = novelty_targets(recs[n])
        for row in data[n]:
            row["new"] = nov[row["exp_id"]]
    print("precomputed", {n: len(v) for n, v in data.items()}, flush=True)
    extra = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        extra[k] = json.loads(v)
    results = []
    for arm in a.arms.split(","):
        torch.manual_seed(a.seed)
        rng = random.Random(a.seed)
        cut = 3 if "cut3" in arm else (0 if "free" in arm else None)
        arm_kw = {}
        if "_ev" in arm:
            arm_kw["values"] = "event"
        if "_kd" in arm:
            arm_kw["values"] = "kind"
            arm_kw["d_head"] = 8
        if "_act" in arm:
            arm_kw["head_input"] = "action"
        if "_lin" in arm:
            arm_kw["hidden"] = 0
        if "_zd" in arm:
            arm_kw["z_dropout"] = 0.5
        ccfg = ConsequenceConfig(enabled=True, readout=arm.startswith("ro"), **{**extra, **arm_kw})
        head = ConsequenceHead(model.d_model, ccfg).cuda()
        opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=a.wd)
        tr = [r for n in train for r in data[n]]
        hist = []
        for ep in range(a.epochs):
            head.train()
            rng.shuffle(tr)
            tot = 0.0
            for i in range(0, len(tr), 32):
                rows = tr[i:i + 32]
                c_a, e_a, c, h, x, pad, dt, z, kind = collate(rows, cut, "cuda")
                r_a = head.readout(c_a, e_a, c, h, x, pad, dt, kind) if head.readout is not None else None
                o = head(head.first_input(z, e_a), r_a)
                yc = torch.tensor([r["y"] for r in rows], device="cuda")
                yn = torch.tensor([r["new"] for r in rows], device="cuda", dtype=torch.float64)
                lc = -torch.log_softmax(o.cls[:, :, 0].double(), -1).gather(
                    -1, yc[None, :, None].expand(o.n_members, -1, 1)).mean()
                ln = torch.nn.functional.binary_cross_entropy_with_logits(
                    o.novel[:, :, 0].double(), yn[None].expand(o.n_members, -1))
                loss = lc + ln
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                opt.step()
                tot += float(loss.detach())
            if (ep + 1) % max(1, a.epochs // 8) == 0 or ep + 1 == a.epochs:
                head.eval()
                ev = {}
                for n in test:
                    pred = {}
                    with torch.no_grad():
                        for i in range(0, len(data[n]), 32):
                            rows = data[n][i:i + 32]
                            c_a, e_a, c, h, x, pad, dt, z, kind = collate(rows, cut, "cuda")
                            r_a = head.readout(c_a, e_a, c, h, x, pad, dt, kind) if head.readout is not None else None
                            o = head(head.first_input(z, e_a), r_a)
                            cp, pn = o.class_probs()[:, 0].cpu(), o.p_new()[:, 0].cpu()
                            for k, r in enumerate(rows):
                                pred[r["exp_id"]] = {"ok": float(cp[k, C_OK]), "ref": float(cp[k, C_REFUSED]),
                                                     "new": float(pn[k])}
                    rs = recs[n]
                    hh = heuristics(rs)
                    nov = novelty_targets(rs)
                    y = {r.exp_id: int(str(r.result.status) == "ok") for r in rs}
                    yr = {r.exp_id: int(str(r.result.status) == "denied") for r in rs}
                    es = [r.exp_id for r in rs]
                    ev[n] = {"ok_auc": auc([(pred[e]["ok"], y[e]) for e in es]),
                             "ok_nll": nll_bin([(pred[e]["ok"], y[e]) for e in es]),
                             "ok_brier": brier([(pred[e]["ok"], y[e]) for e in es]),
                             "refused_auc": auc([(pred[e]["ref"], yr[e]) for e in es]),
                             "new_auc": auc([(pred[e]["new"], int(nov[e])) for e in es]),
                             "new_nll": nll_bin([(pred[e]["new"], int(nov[e])) for e in es]),
                             "h_op_last_auc": auc([(hh[e]["op_last"], y[e]) for e in es]),
                             "h_rule_auc": auc([(hh[e]["rule"], y[e]) for e in es]),
                             "h_rep_seen_new_auc": auc([(hh[e]["rep_seen_new"], int(nov[e])) for e in es]),
                             "h_count_novelty_auc": auc([(hh[e]["count_novelty"], int(nov[e])) for e in es
                                                         if hh[e]["count_novelty"] is not None]),
                             "ok_minus_op_last": boot_auc_diff([pred[e]["ok"] for e in es],
                                                               [hh[e]["op_last"] for e in es], [y[e] for e in es],
                                                               n=300),
                             "pred": pred}
                hist.append({"epoch": ep + 1, "train_loss": tot / max(1, len(tr) // 32), "eval": ev})
                print(json.dumps({"arm": arm, "epoch": ep + 1, "loss": round(tot / max(1, len(tr) // 32), 4),
                                  **{n: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in ev[n].items()
                                         if k.endswith("auc") or k.endswith("nll")} for n in ev}}), flush=True)
        results.append({"arm": arm, "train": train, "test": test, "cut": cut, "history": hist,
                        "cfg": ccfg.__dict__})
        json.dump(results, open(a.out, "w"), indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
