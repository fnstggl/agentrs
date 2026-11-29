"""EU §6: can the consequence head learn WITHIN a run at a useful rate, and keep what it knew? Prequential over live
attempt 4 in decision order (each record scored before any training on it), the experiential encoding frozen at
attempt 4's weights (inputs precomputed, as eu_probe.py), the consequence head trained online with ``steps`` updates
per decision on a batch of the newest record + replay of this run's earlier records (+ a share ``retain`` of
retention replay from earlier runs), learning rate ``lr``.

  fresh        a fresh head (what LA's C arm starts from)
  experienced  a head pretrained on the first 70 % of live runs 2 and 3 (forgetting is measured on their last 30 %,
               never trained on: AUC before vs after the attempt-4 run)

    python eu_online.py --out OUT.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import sys

import torch

DEV = os.environ.get("EU_DEVICE", "cuda")

sys.path.insert(0, os.path.dirname(__file__))
from eu_common import auc, brier, build, open_store  # noqa: E402
from eu_probe import collate, precompute  # noqa: E402
from eu_replay import executed, novelty_targets, store_path  # noqa: E402
from eu_rotate import arm_cfg  # noqa: E402

W4 = "/workspace/camlive/runs/cam_live/eu/data/live/discord-100-planning-20261128T223555Z/checkpoints/ckpt_00000093/weights"


def step(head, opt, rows):
    c_a, e_a, c, h, x, pad, dt, z, kind = collate(rows, None, DEV)
    r_a = head.readout(c_a, e_a, c, h, x, pad, dt, kind)
    o = head(head.first_input(z, e_a), r_a)
    yc = torch.tensor([r["y"] for r in rows], device=DEV)
    yn = torch.tensor([r["new"] for r in rows], device=DEV, dtype=torch.float64)
    lc = -torch.log_softmax(o.cls[:, :, 0].double(), -1).gather(-1, yc[None, :, None].expand(o.n_members, -1, 1)).mean()
    ln = torch.nn.functional.binary_cross_entropy_with_logits(o.novel[:, :, 0].double(), yn[None].expand(o.n_members, -1))
    opt.zero_grad()
    (lc + ln).backward()
    torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
    opt.step()


@torch.no_grad()
def pred(head, rows):
    head.eval()
    c_a, e_a, c, h, x, pad, dt, z, kind = collate(rows, None, DEV)
    o = head(head.first_input(z, e_a), head.readout(c_a, e_a, c, h, x, pad, dt, kind))
    head.train()
    return o.p_ok()[:, 0].cpu().tolist(), o.p_new()[:, 0].cpu().tolist()


def score(head, rows):
    out = {"ok": [], "new": []}
    for i in range(0, len(rows), 64):
        po, pn = pred(head, rows[i:i + 64])
        out["ok"] += list(zip(po, [int(r["y"] == 0) for r in rows[i:i + 64]]))
        out["new"] += list(zip(pn, [int(r["new"]) for r in rows[i:i + 64]]))
    return {"ok_auc": auc(out["ok"]), "ok_brier": brier(out["ok"]), "new_auc": auc(out["new"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/workspace/camlive/runs/cam_live/eu/emb_cache.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--run", default="live_223555Z")
    ap.add_argument("--old", default="live_104208Z,live_144554Z")
    ap.add_argument("--grid", default="full", help="full | best")
    a = ap.parse_args()
    from safetensors.torch import load_file
    from cam_live.config import CamLiveConfig
    from cam_live.predict.consequence import ConsequenceHead
    cfg = __import__("eu_common").load_cfg()
    cfg.device = DEV
    model = build(cfg, a.cache, DEV)
    model.keep_content = True
    sd = load_file(os.path.join(W4, "experiential.safetensors"), device=DEV)
    model.load_trainable_state(sd, strict=False)
    model.eval()
    data = {}
    olds = a.old.split(",")
    for n in olds + [a.run]:
        st = open_store(store_path(n))
        rs = executed(sorted(st.all(), key=lambda r: (r.decision.ts, r.exp_id)))
        data[n] = precompute(model, st, rs)
        nov = novelty_targets(rs)
        for x in data[n]:
            x["new"] = nov[x["exp_id"]]
    old_tr = [x for n in olds for x in data[n][:int(0.7 * len(data[n]))]]
    old_te = [x for n in olds for x in data[n][int(0.7 * len(data[n])):]]
    run = data[a.run]
    ccfg, _ = arm_cfg("ro_kd_lin", {})
    results = []
    for seed in [int(s) for s in a.seeds.split(",")]:
        torch.manual_seed(seed)
        base = ConsequenceHead(model.d_model, ccfg).to(DEV)
        pre = ConsequenceHead(model.d_model, ccfg).to(DEV)
        pre.load_state_dict(base.state_dict())
        opt = torch.optim.AdamW(pre.parameters(), lr=2e-4, weight_decay=0.1)
        rng = random.Random(seed)
        for _ in range(14):                                   # the measured offline recipe
            tr = list(old_tr)
            rng.shuffle(tr)
            for i in range(0, len(tr), 32):
                step(pre, opt, tr[i:i + 32])
        pre_old = score(pre, old_te)
        grid = list(itertools.product(("fresh", "experienced"), (1, 4, 8), (2e-4, 1e-3, 3e-3), (0.0, 0.5))) \
            if a.grid == "full" else [("fresh", 0, 2e-4, 0.0), ("fresh", 4, 1e-3, 0.0), ("experienced", 0, 2e-4, 0.0),
                                      ("experienced", 4, 1e-3, 0.5), ("experienced", 1, 2e-4, 0.5)]
        for start, steps, lr, retain in grid:
            if start == "fresh" and retain > 0:
                continue
            head = ConsequenceHead(model.d_model, ccfg).to(DEV)
            head.load_state_dict((base if start == "fresh" else pre).state_dict())
            opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.0)
            rng = random.Random(seed + 7)
            ok_pairs, new_pairs = [], []
            for t, r in enumerate(run):
                po, pn = pred(head, [r])
                ok_pairs.append((po[0], int(r["y"] == 0)))
                new_pairs.append((pn[0], int(r["new"])))
                for _ in range(steps):
                    n_ret = int(round(retain * 15))
                    batch = [r] + rng.sample(run[:t], min(t, 15 - n_ret)) + rng.sample(old_tr, n_ret)
                    step(head, opt, batch)
            h = len(run) // 2
            row = {"seed": seed, "start": start, "steps": steps, "lr": lr, "retain": retain,
                   "preq_ok_auc": auc(ok_pairs), "preq_ok_auc_first_half": auc(ok_pairs[:h]),
                   "preq_ok_auc_second_half": auc(ok_pairs[h:]), "preq_ok_brier": brier(ok_pairs),
                   "preq_new_auc": auc(new_pairs), "preq_new_auc_second_half": auc(new_pairs[h:]),
                   "old_held_out_before": pre_old if start == "experienced" else None,
                   "old_held_out_after": score(head, old_te)}
            results.append(row)
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()
                              if not isinstance(v, dict)},) + " old " + json.dumps(
                {k: round(v, 3) for k, v in row["old_held_out_after"].items()}), flush=True)
            json.dump(results, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
