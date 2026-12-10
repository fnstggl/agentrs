"""Numerical check for THEOREMS.md H-T3 (growth + exact statistics: what can co-exist archive-free).

Split CIFAR-100 (seed 0, 10 tasks x 10 classes, class-incremental) over frozen CLIP ViT-B/32 features (the given lower
level h; training-split images only, evaluation on the lab's validation split). Blocks of width 256 on top of h:
random ReLU blocks, or LEARNED blocks (hidden layer of a 512-256-10 MLP trained on the current task only).
Heads are exact ridge heads over [1, blocks] (lambda = 1e-3 n, float64 statistics).

Arms
  P    pre-declared random bank (10 blocks tracked from t = 0)                         exact, archive-free, no growth
  G0   grown random blocks, zero-padded old statistics (Thm 7.2a)                      archive-free, inexact
  GL   grown random blocks, linN transport (RD-4)                                      archive-free, approximate
  LL   grown LEARNED blocks, linN transport                                            archive-free, approximate
  LA   grown LEARNED blocks, exact backfill from a latent archive of h (RD-3)          exact, needs N x 512 floats
  V    versioned: per-task frozen readout over the learned blocks born <= t, fit on task t only;
       selection by the pre-declared exact head P (label-free) or by an oracle task id   exact per version
  FR   fresh learner per task (ridge over its own learned block, task t only)           acquisition reference
Run:  taskset -c 49 /workspace/venvs/clr/bin/python dni/teams/H/growth_check.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hlab as H  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

T, W = 10, 256
LAM = 1e-3


class Stats:
    def __init__(self, D, C):
        self.S = np.zeros((D + 1, D + 1))
        self.B = np.zeros((D + 1, C))
        self.n = 0

    def add(self, Z, Y1, chunk=4096):
        for i in range(0, len(Z), chunk):
            Za = np.c_[np.ones(len(Z[i:i + chunk])), Z[i:i + chunk]]
            self.S += Za.T @ Za
            self.B += Za.T @ Y1[i:i + chunk]
        self.n += len(Z)

    def solve(self):
        P = np.eye(len(self.S)); P[0, 0] = 1e-8
        return np.linalg.solve(self.S + LAM * max(self.n, 1) * P, self.B)

    def grow(self, d_new, mode, Zold_cur=None, Gcur=None):
        """Append d_new features whose statistics on the OLD data are unknown. mode: 'zero' | 'linN' (T fitted on the
        current task's data: g ~ [1, old] T, residual covariance charged n_old Sigma_e)."""
        D1 = len(self.S)
        S = np.zeros((D1 + d_new, D1 + d_new)); S[:D1, :D1] = self.S
        B = np.zeros((D1 + d_new, self.B.shape[1])); B[:D1] = self.B
        if mode == "linN" and self.n > 0:
            Xa = np.c_[np.ones(len(Zold_cur)), Zold_cur]
            Tm = np.linalg.lstsq(Xa, Gcur, rcond=None)[0]                  # (D1, d_new)
            E = Gcur - Xa @ Tm
            Se = E.T @ E / len(E)
            S[D1:, :D1] = Tm.T @ self.S
            S[:D1, D1:] = S[D1:, :D1].T
            S[D1:, D1:] = Tm.T @ self.S @ Tm + self.n * Se
            B[D1:] = Tm.T @ self.B
        self.S, self.B = S, B


def onehot(y, C):
    Y = np.zeros((len(y), C)); Y[np.arange(len(y)), y] = 1; return Y


def learned_block(f, y, cls, seed):
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Linear(512, W), nn.ReLU(), nn.Linear(W, len(cls)))
    lab = torch.as_tensor(np.searchsorted(cls, y))
    X = torch.as_tensor(f)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
    g = torch.Generator().manual_seed(seed)
    for _ in range(15):
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), 128):
            b = perm[i:i + 128]
            loss = nn.functional.cross_entropy(m(X[b]), lab[b])
            opt.zero_grad(); loss.backward(); opt.step()
    Wt, bt = m[0].weight.detach().numpy().astype(np.float64), m[0].bias.detach().numpy().astype(np.float64)
    return lambda z: np.maximum(z @ Wt.T + bt, 0)


def main():
    t0 = time.time()
    C = H.clip_cifar()
    order = np.random.default_rng([0, 13]).permutation(100)            # split_cifar100(seed 0) class order
    tasks = [np.sort(order[t * 10:(t + 1) * 10]) for t in range(T)]
    norm = lambda a: (a / np.linalg.norm(a, axis=1, keepdims=True)).astype(np.float64) * np.sqrt(512)
    ftr, fva = norm(C["f_train"]), norm(C["f_val"])
    ytr, yva = C["y_train"], C["y_val"]
    tr = [np.flatnonzero(np.isin(ytr, c)) for c in tasks]
    va = [np.flatnonzero(np.isin(yva, c)) for c in tasks]
    rng = np.random.default_rng(0)
    rand = [(rng.normal(size=(512, W)) / np.sqrt(512), rng.uniform(-1, 1, W)) for _ in range(T)]
    rblk = [lambda z, R=R, c=c: np.maximum(z @ R + c, 0) for R, c in rand]
    lblk = []
    NC = 100
    arms = ["P", "G0", "GL", "LL", "LA", "V_sel", "V_oracle", "FR"]
    A = {a: np.full((T, T), np.nan) for a in arms}
    TIL = {a: np.full((T, T), np.nan) for a in arms}                   # task-IL (argmax within the task's classes)
    st = {"P": Stats(T * W, NC), "G0": Stats(0, NC), "GL": Stats(0, NC), "LL": Stats(0, NC), "LA": Stats(0, NC)}
    readouts, ro_hash = [], []
    checks = {}

    def feats(blks, z):
        return np.concatenate([b(z) for b in blks], 1) if blks else np.zeros((len(z), 0))

    def evaluate(arm, scores_fn, r):
        for t in range(r + 1):
            s = scores_fn(fva[va[t]])
            seen = np.concatenate(tasks[:r + 1])
            A[arm][r, t] = float((seen[np.argmax(s[:, seen], 1)] == yva[va[t]]).mean())
            TIL[arm][r, t] = float((tasks[t][np.argmax(s[:, tasks[t]], 1)] == yva[va[t]]).mean())

    for r in range(T):
        zc, yc = ftr[tr[r]], ytr[tr[r]]
        Yc = onehot(yc, NC)
        lblk.append(learned_block(ftr[tr[r]].astype(np.float32), yc, tasks[r], seed=r))
        # ---- P: pre-declared random bank
        st["P"].add(feats(rblk, zc), Yc)
        Wp = st["P"].solve()
        scP = lambda z: np.c_[np.ones(len(z)), feats(rblk, z)] @ Wp
        evaluate("P", scP, r)
        # ---- grown arms
        for arm, blks, mode in (("G0", rblk, "zero"), ("GL", rblk, "linN"), ("LL", lblk, "linN"), ("LA", lblk, "archive")):
            s = st[arm]
            if mode == "archive":
                old_idx = np.concatenate(tr[:r]) if r else np.zeros(0, int)
                s2 = Stats(W * (r + 1), NC)                                   # exact backfill from the latent archive
                for i in range(0, len(old_idx), 4096):
                    oi = old_idx[i:i + 4096]
                    s2.add(feats(blks[:r + 1], ftr[oi]), onehot(ytr[oi], NC))
                st[arm] = s = s2
            else:
                s.grow(W, mode, feats(blks[:r], zc), blks[r](zc))
            s.add(feats(blks[:r + 1], zc), Yc)
            Wa = s.solve()
            evaluate(arm, lambda z, Wa=Wa, blks=blks: np.c_[np.ones(len(z)), feats(blks[:r + 1], z)] @ Wa, r)
        # ---- exactness checks (batch ridge on all data so far, from scratch)
        if r in (1, T - 1):
            allx = np.concatenate(tr[:r + 1])
            for arm, blks in (("P", rblk), ("LA", lblk), ("G0", rblk), ("GL", rblk)):
                nb = (len(blks) if arm == "P" else r + 1) * W
                sb = Stats(nb, NC)
                for i in range(0, len(allx), 4096):
                    oi = allx[i:i + 4096]
                    sb.add(feats(blks if arm == "P" else blks[:r + 1], ftr[oi]), onehot(ytr[oi], NC))
                Wb = sb.solve()
                Wa = st[arm].solve()
                checks[f"{arm}_t{r}_max_abs_head_diff_vs_batch"] = float(np.abs(Wa - Wb).max())
        # ---- versioned readout for task r (fit on task r only, over learned blocks born <= r), frozen afterwards
        sv = Stats(W * (r + 1), 10)
        sv.add(feats(lblk[:r + 1], zc), onehot(np.searchsorted(tasks[r], yc), 10))
        Wv = sv.solve()
        readouts.append((r, Wv))
        sc = np.c_[np.ones(len(va[r])), feats(lblk[:r + 1], fva[va[r]])] @ Wv
        ro_hash.append(hashlib.sha256(sc.tobytes()).hexdigest())
        # fresh learner: ridge over its own block only
        sf = Stats(W, 10); sf.add(lblk[r](zc), onehot(np.searchsorted(tasks[r], yc), 10))
        Wf = sf.solve()
        for t in range(r + 1):
            zv = fva[va[t]]
            tl, Wv_t = readouts[t]
            within = tasks[t][np.argmax(np.c_[np.ones(len(zv)), feats(lblk[:tl + 1], zv)] @ Wv_t, 1)]
            TIL["V_oracle"][r, t] = A["V_oracle"][r, t] = float((within == yva[va[t]]).mean())
            # label-free selection by the pre-declared exact head P (task with the highest class score)
            sP = scP(zv)
            seen = np.concatenate(tasks[:r + 1])
            sel_task = np.argmax(np.stack([sP[:, tasks[k]].max(1) for k in range(r + 1)], 1), 1)
            pred = np.empty(len(zv), int)
            for k in range(r + 1):
                m = sel_task == k
                if m.any():
                    tk, Wk = readouts[k]
                    pred[m] = tasks[k][np.argmax(np.c_[np.ones(m.sum()), feats(lblk[:tk + 1], zv[m])] @ Wk, 1)]
            A["V_sel"][r, t] = float((pred == yva[va[t]]).mean())
            TIL["V_sel"][r, t] = TIL["V_oracle"][r, t]
        zv = fva[va[r]]
        TIL["FR"][r, r] = A["FR"][r, r] = float((tasks[r][np.argmax(np.c_[np.ones(len(zv)), lblk[r](zv)] @ Wf, 1)] == yva[va[r]]).mean())
        print(r, {a: round(float(np.nanmean(A[a][r, :r + 1])), 4) for a in arms}, round(time.time() - t0, 1), flush=True)
    # bitwise retention of every versioned readout on its own validation inputs (recomputed at the end)
    ok = []
    for (tl, Wv), h in zip(readouts, ro_hash):
        sc = np.c_[np.ones(len(va[tl])), feats(lblk[:tl + 1], fva[va[tl]])] @ Wv
        ok.append(hashlib.sha256(sc.tobytes()).hexdigest() == h)
    checks["V_readouts_bitwise_retained"] = f"{sum(ok)}/{len(ok)}"
    from dni.lab.scorecard import scorecard
    fresh = [TIL["FR"][t, t] for t in range(T)]
    cards = {}
    for a in arms:
        if a == "FR":
            continue
        c = scorecard(A[a], list(range(T)), fresh=None, total_params=None)
        til_acq = [TIL[a][t, t] for t in range(T)]
        c["learning"]["taskIL_acquisition"] = float(np.mean(til_acq))
        c["learning"]["taskIL_plasticity_vs_fresh"] = float(np.mean(np.array(til_acq) / np.array(fresh)))
        c["learning"]["taskIL_late_plasticity"] = float(np.mean(np.array(til_acq[-2:]) / np.array(fresh[-2:])))
        c["retention"]["taskIL_final_avg"] = float(np.mean(TIL[a][-1]))
        cards[a] = c
    out = {"stream": "split CIFAR-100 seed 0, 10 x 10 classes, class-IL, frozen CLIP ViT-B/32 features (train split), val eval",
           "fresh_taskIL": fresh, "checks": checks, "A": {a: A[a].tolist() for a in arms},
           "TIL": {a: TIL[a].tolist() for a in arms}, "cards": cards, "sec": round(time.time() - t0, 1)}
    with open(os.path.join(H.HERE, "runs", "t3_growth.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(checks, indent=1))
    for a, c in cards.items():
        print(a, "final", round(c["retention"]["final_avg"], 4), "forg", round(c["retention"]["avg_forgetting"] or 0, 4),
              "acq", round(c["learning"]["acquisition"], 4), "TIL acq", round(c["learning"]["taskIL_acquisition"], 4),
              "TIL plast", round(c["learning"]["taskIL_plasticity_vs_fresh"], 3), "TIL final", round(c["retention"]["taskIL_final_avg"], 4))


if __name__ == "__main__":
    main()
