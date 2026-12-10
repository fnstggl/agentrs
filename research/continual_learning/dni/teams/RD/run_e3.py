"""E3 — Theorem RD-2 test: inside the exact archive-free class, "representation learning" = learning the prior/metric
over a fixed dictionary from the cumulative statistics alone. Does that prior improve FEW-SHOT accuracy on held-out
classes as more classes are seen (while the full-data probe, whose limit is M-independent, gains less)?

Dictionary psi: frozen random CNN (mono architecture, c=--cm, pool 2) — fixed forever, so statistics are exact.
Stream: split_cifar100(seed, 10): tasks 0-7 add (S, B, n) cumulatively; tasks 8-9 (20 classes) held out.
At checkpoint r (after r tasks) the metric M_r is computed ONLY from (S, B, n):
  none       z = psi - mean
  white      z = (Sigma_tot + eps I)^{-1/2} (psi - mean)          (unsupervised second moment)
  wc-white   z = (Sigma_w + eps I)^{-1/2} (psi - mean)            (within-class scatter from per-class sums in B)
Few-shot probe on held-out classes: k in {1, 5, 10} shots, 20 draws, nearest-class-mean (parameter-free) and ridge;
full-data probe (450/class) with ridge.  Usage: python run_e3.py SEED [--cm 45]
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from rdlib import HERE, Family, Stats, Timer, feats
from dni.lab.streams import split_cifar100


def inv_sqrt(C, eps):
    ev, Q = np.linalg.eigh(C)
    return (Q / np.sqrt(np.maximum(ev, 0) + eps)) @ Q.T


def ncm_acc(Ztr, ytr, Zva, yva):
    cls = np.unique(ytr)
    mu = np.stack([Ztr[ytr == c].mean(0) for c in cls])
    d = (Zva ** 2).sum(1)[:, None] - 2 * Zva @ mu.T + (mu ** 2).sum(1)[None]
    return float((cls[d.argmin(1)] == yva).mean())


def ridge_acc(Ztr, ytr, Zva, yva, lam):
    cls, yi = np.unique(ytr, return_inverse=True)
    Y = np.eye(len(cls))[yi]
    m = Ztr.mean(0)
    A, Bt = Ztr - m, Zva - m
    if A.shape[0] < A.shape[1]:
        K = A @ A.T
        alpha = np.linalg.solve(K + lam * np.trace(K) / len(K) * np.eye(len(K)), Y - Y.mean(0))
        P = Bt @ A.T @ alpha
    else:
        G = A.T @ A
        W = np.linalg.solve(G + lam * np.trace(G) / len(G) * np.eye(len(G)), A.T @ (Y - Y.mean(0)))
        P = Bt @ W
    return float((cls[P.argmax(1)] == yva).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seed", type=int)
    ap.add_argument("--cm", type=int, default=45)
    ap.add_argument("--eps", type=float, default=1e-2)
    a = ap.parse_args()
    timer = Timer()
    torch.manual_seed(a.seed)
    tasks = split_cifar100(a.seed, n_tasks=10)
    tr, held = tasks[:8], tasks[8:]
    net = Family(a.cm, 2)
    fz = lambda x: net(x)[0]
    z = feats(fz, tr[0]["x_train"][:2000])
    net.scale.fill_(float(np.sqrt((z ** 2).mean())))
    Ztr = [feats(fz, t["x_train"]) for t in tr]
    hx = np.concatenate([t["x_train"] for t in held]); hy = np.concatenate([t["y_train"] for t in held])
    vx = np.concatenate([t["x_val"] for t in held]); vy = np.concatenate([t["y_val"] for t in held])
    H, V = feats(fz, hx), feats(fz, vx)
    D = H.shape[1]
    st = Stats(D)
    rng = np.random.default_rng([a.seed, 3])
    draws = {k: [np.concatenate([rng.choice(np.flatnonzero(hy == c), k, replace=False) for c in np.unique(hy)])
                 for _ in range(20)] for k in (1, 5, 10)}
    res = {"seed": a.seed, "D": D, "rows": []}
    for r in range(9):
        if r:
            st.add(Ztr[r - 1], tr[r - 1]["y_train"])
        metrics = {"none": None}
        if st.n:
            S0 = st.S[1:, 1:] / st.n
            mean = st.S[0, 1:] / st.n
            seen = np.flatnonzero(st.B[0] > 0)
            nc = st.B[0, seen]
            mu = (st.B[1:, seen] / nc).T
            Sig_tot = S0 - np.outer(mean, mean)
            Sig_w = S0 - (nc[:, None, None] * np.einsum("ci,cj->cij", mu, mu)).sum(0) / st.n
            sc = np.trace(Sig_tot) / D
            metrics["white"] = inv_sqrt(Sig_tot, a.eps * sc)
            metrics["wc-white"] = inv_sqrt(Sig_w, a.eps * sc)
            ref_mean = mean
        else:
            ref_mean = H.mean(0) * 0
        row = {"r": r, "n_seen_classes": int((st.B[0] > 0).sum())}
        for name, M in metrics.items():
            Hz = (H - ref_mean) if M is None else (H - ref_mean) @ M
            Vz = (V - ref_mean) if M is None else (V - ref_mean) @ M
            for k, dl in draws.items():
                row[f"{name}_ncm{k}"] = float(np.mean([ncm_acc(Hz[i], hy[i], Vz, vy) for i in dl]))
                row[f"{name}_ridge{k}"] = float(np.mean([ridge_acc(Hz[i], hy[i], Vz, vy, 1.0) for i in dl[:5]]))
            row[f"{name}_ridge_full"] = ridge_acc(Hz, hy, Vz, vy, 1e-3)
            row[f"{name}_ncm_full"] = ncm_acc(Hz, hy, Vz, vy)
        res["rows"].append(row)
        print(r, {k: round(v, 3) for k, v in row.items() if "1" in k[-2:] or "full" in k or k == "r"}, flush=True)
    res["cpu_s"] = timer()
    os.makedirs(os.path.join(HERE, "runs"), exist_ok=True)
    json.dump(res, open(os.path.join(HERE, "runs", f"e3_s{a.seed}.json"), "w"))
    print("cpu", timer())


if __name__ == "__main__":
    main()
