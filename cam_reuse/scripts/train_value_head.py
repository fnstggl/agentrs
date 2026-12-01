"""Does Ornith's contextual state carry predictive knowledge of the consequences of its own actions? (CAM Reuse,
mechanism III.) A small trainable head on frozen Ornith hidden states predicts, for a decision (s, a), its verified
consequences: immediate verified progress, failure class, return-to-go and eventual achievement. Trained on some
environment instances, scored on disjoint held-out instances (split by (family, seed)).

Representations compared (same head, same data):
  sa_L{l}     Ornith hidden state at the last response token, layer l (4096-d)
  sa_multi    concatenation of the chosen layers (trainable projection)
  sa_pca128   the multi-layer state compressed by PCA to 128 dimensions (Path B's representation budget)
  s_multi     the state before the action only (what a value function of s alone can know)
  time_only   family one-hot + step fraction (what the clock alone predicts)

    python train_value_head.py --states states.pt --out heads.json [--save head.pt]
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


def auc(y, p):
    y, p = np.asarray(y), np.asarray(p)
    pos, neg = p[y > 0.5], p[y <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


class Head(nn.Module):
    def __init__(self, d, n_fail, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hidden), nn.GELU(), nn.Dropout(0.1),
                                 nn.Linear(hidden, hidden), nn.GELU())
        self.rtg, self.prog, self.ach = nn.Linear(hidden, 1), nn.Linear(hidden, 1), nn.Linear(hidden, 1)
        self.fail = nn.Linear(hidden, n_fail)

    def forward(self, x):
        h = self.net(x)
        return self.rtg(h).squeeze(-1), self.prog(h).squeeze(-1), self.ach(h).squeeze(-1), self.fail(h)


def fit(Xtr, Ytr, Xte, Yte, n_fail, epochs=40, seed=0, device="cpu"):
    torch.manual_seed(seed)
    m = Head(Xtr.shape[1], n_fail).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
    Xtr, Xte = Xtr.to(device), Xte.to(device)
    Y = {k: v.to(device) for k, v in Ytr.items()}
    n = Xtr.shape[0]
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, 256):
            b = perm[i:i + 256]
            rtg, prog, ach, fail = m(Xtr[b])
            loss = (nn.functional.mse_loss(rtg, Y["rtg"][b]) +
                    nn.functional.binary_cross_entropy_with_logits(prog, Y["progress"][b]) +
                    nn.functional.binary_cross_entropy_with_logits(ach, Y["ach"][b]) +
                    nn.functional.cross_entropy(fail, Y["fail"][b]))
            opt.zero_grad()
            loss.backward()
            opt.step()
    m.eval()
    with torch.no_grad():
        rtg, prog, ach, fail = m(Xte)
    yr = Yte["rtg"].numpy()
    pr = rtg.cpu().numpy()
    r2 = 1 - float(((yr - pr) ** 2).sum()) / max(1e-12, float(((yr - yr.mean()) ** 2).sum()))
    return m, {"rtg_r2": r2, "progress_auc": auc(Yte["progress"].numpy(), prog.cpu().numpy()),
               "achieved_auc": auc(Yte["ach"].numpy(), ach.cpu().numpy()),
               "fail_acc": float((fail.argmax(-1).cpu() == Yte["fail"]).float().mean())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save", default="")
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    D = torch.load(a.states, weights_only=False)
    meta, layers = D["meta"], D["layers"]
    fails = D["fail_classes"]
    inst = sorted({(m["family"], m["seed"]) for m in meta})
    random.Random(a.seed).shuffle(inst)
    test_inst = set(inst[:int(len(inst) * a.test_frac)])
    te = np.array([(m["family"], m["seed"]) in test_inst for m in meta])
    fams = sorted({m["family"] for m in meta})
    Y = {"rtg": torch.tensor([m["rtg"] for m in meta], dtype=torch.float32),
         "progress": torch.tensor([m["progress"] for m in meta], dtype=torch.float32),
         "ach": torch.tensor([m["ep_achieved"] for m in meta], dtype=torch.float32),
         "fail": torch.tensor([fails.index(m["fail"]) if m["fail"] in fails else 0 for m in meta])}
    sa, s = D["sa"].float(), D["s"].float()
    reps = {f"sa_L{l}": sa[:, i] for i, l in enumerate(layers)}
    reps["sa_multi"] = sa.reshape(sa.shape[0], -1)
    reps["s_multi"] = s.reshape(s.shape[0], -1)
    X = reps["sa_multi"]
    Xc = X - X[~te].mean(0)
    U, S, V = torch.pca_lowrank(Xc[~te], q=128, center=False)
    reps["sa_pca128"] = Xc @ V[:, :128]
    reps["time_only"] = torch.tensor([[float(m["family"] == f) for f in fams] + [m["t_frac"]] for m in meta])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = {"n_train": int((~te).sum()), "n_test": int(te.sum()), "test_instances": len(test_inst), "layers": layers}
    best = None
    for name, Xr in reps.items():
        Xr = (Xr - Xr[~te].mean(0)) / (Xr[~te].std(0) + 1e-6)
        ytr = {k: v[~te] for k, v in Y.items()}
        yte = {k: v[te] for k, v in Y.items()}
        m, r = fit(Xr[~te], ytr, Xr[te], yte, len(fails), device=dev)
        per = {}
        for f in fams:                                   # per family on held-out instances
            idx = np.array([mm["family"] == f for mm in meta])[te]
            if idx.sum() > 20:
                with torch.no_grad():
                    rtg, prog, ach, fail = m(Xr[te][torch.tensor(idx)].to(dev))
                yr = yte["rtg"][torch.tensor(idx)].numpy()
                per[f] = {"n": int(idx.sum()), "rtg_r2": 1 - float(((yr - rtg.cpu().numpy()) ** 2).sum()) /
                          max(1e-12, float(((yr - yr.mean()) ** 2).sum())),
                          "progress_auc": auc(yte["progress"][torch.tensor(idx)].numpy(), prog.cpu().numpy())}
        res[name] = dict(r, per_family=per)
        print(name, json.dumps(r), flush=True)
        if name == "sa_multi":
            best = (m, Xr[~te].mean(0), Xr[~te].std(0))
    json.dump(res, open(a.out, "w"), indent=1)
    if a.save and best is not None:
        torch.save({"state_dict": best[0].state_dict(), "layers": layers, "fail_classes": fails,
                    "d": reps["sa_multi"].shape[1],
                    "mu": (reps["sa_multi"][~te].mean(0)), "sd": (reps["sa_multi"][~te].std(0) + 1e-6)}, a.save)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
