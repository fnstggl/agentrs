"""H-H7: versioned growth on smooth-rotation mnist_shift (domain-IL: 10 shared classes, one rotation per task).

  taskset -c 48 /workspace/venvs/clr/bin/python dni/teams/H/sel_rot.py SEED [N_TASKS]

Version v: block = hidden layer of a 784-256-10 MLP trained on task v's fit split (900 images), exact readout over its
OWN block; per-version statistics; calibration on the held-out 100 images of task v. Selectors are archive-free.
Baselines: one global exact head over pre-declared random features of equal width, replay at equal bytes (and at
2,000 images), NC-route (nearest task centroid -> that task's column). Validation images only for scoring.
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sel_lab as S  # noqa: E402
import hlab as H  # noqa: E402
import numpy as np  # noqa: E402
from dni.lab.streams import mnist_shift  # noqa: E402

W = 256
G_TASK, G_POOL, G_OWN = 0.1, 0.05, 0.1


def main(seed, T):
    t0 = time.time()
    tasks = mnist_shift(seed, T, "rot", per_task=1000, val_per_task=200, rot_mode="smooth")
    angles = [t["transform"][1] for t in tasks]
    X = [t["x_train"].astype(np.float64) / 255 for t in tasks]; Y = [t["y_train"] for t in tasks]
    Xv = [t["x_val"].astype(np.float64) / 255 for t in tasks]; Yv = [t["y_val"] for t in tasks]
    print("stream", round(time.time() - t0), flush=True)
    rng = np.random.default_rng(300 + seed)
    rr = np.random.default_rng(seed)
    rand = [(rr.normal(size=(784, W)) / np.sqrt(784 / 4), rr.uniform(-1, 1, W)) for _ in range(T)]
    Pf = lambda Z: np.concatenate([np.maximum(Z @ R + c, 0) for R, c in rand], 1)
    ridgeP, ridgeT = S.Ridge(T * W, 10), S.Ridge(T * W, T)
    blocks, readouts, gown, gx, cal_e, cal_o, cal_q, cent, nparam = [], [], [], [], [], [], [], [], 0
    pool_scatter, pool_n = np.zeros((784, 784)), 0
    names = ["oracle", "energy_z", "energy_q", "own_z", "own_q", "qda_task", "qda_task_z", "lda_taskclass",
             "ridgeT", "nc_route", "comb_z"]
    A = {k: np.full((T, T), np.nan) for k in names + ["ridgeP_10"]}
    SEL = {k: np.full((T, T), np.nan) for k in names}
    fresh = []
    for r in range(T):
        p = rng.permutation(1000); fi, ca = np.sort(p[:900]), np.sort(p[900:])
        blk, npar = S.train_mlp_block(X[r][fi], Y[r][fi], 10, width=W, seed=1000 * seed + r)
        blocks.append(blk); nparam += npar
        rd = S.Ridge(W, 10); rd.add(blk(X[r][fi]), S.onehot(Y[r][fi], 10)); readouts.append(rd.solve())
        gown.append(S.Gauss(blk(X[r][fi]), Y[r][fi], np.arange(10), G_OWN))
        g = S.Gauss(X[r][fi], Y[r][fi], np.arange(10), G_TASK); gx.append(g)
        pool_scatter += g.scatter; pool_n += len(fi)
        cal_e.append(S.Calib(S.Ridge.score(readouts[r], blk(X[r][ca])).max(1)))
        cal_o.append(S.Calib(gown[r].loglik(blk(X[r][ca])).max(1)))
        cal_q.append(S.Calib(S.lse(gx[r].loglik(X[r][ca]))))
        cent.append(X[r][fi].mean(0))
        Pr = Pf(X[r]); ridgeP.add(Pr, S.onehot(Y[r], 10)); ridgeT.add(Pr, S.onehot(np.full(1000, r), T))
        WP, WT = ridgeP.solve(), ridgeT.solve()
        gpool = S.Gauss.__new__(S.Gauss)
        gpool.mu = np.concatenate([gx[v].mu for v in range(r + 1)])
        gpool.set_cov(S.shrink(pool_scatter / (pool_n - len(gpool.mu)), G_POOL))
        for j in range(r + 1):
            Z, yj = Xv[j], Yv[j]
            fz = [blocks[v](Z) for v in range(r + 1)]
            Rs = [S.Ridge.score(readouts[v], fz[v]) for v in range(r + 1)]
            within = np.stack([R.argmax(1) for R in Rs], 1)
            emax = np.stack([R.max(1) for R in Rs], 1)
            omax = np.stack([gown[v].loglik(fz[v]).max(1) for v in range(r + 1)], 1)
            ez = np.stack([cal_e[v].z(emax[:, v]) for v in range(r + 1)], 1)
            eq = np.stack([cal_e[v].q(emax[:, v]) for v in range(r + 1)], 1)
            oz = np.stack([cal_o[v].z(omax[:, v]) for v in range(r + 1)], 1)
            oq = np.stack([cal_o[v].q(omax[:, v]) for v in range(r + 1)], 1)
            qt = np.stack([S.lse(gx[v].loglik(Z)) for v in range(r + 1)], 1)
            qz = np.stack([cal_q[v].z(qt[:, v]) for v in range(r + 1)], 1)
            PZ = Pf(Z)
            choice = {"oracle": np.full(len(yj), j), "energy_z": ez.argmax(1), "energy_q": (eq + 1e-6 * ez).argmax(1),
                      "own_z": oz.argmax(1), "own_q": (oq + 1e-6 * oz).argmax(1), "qda_task": qt.argmax(1),
                      "qda_task_z": qz.argmax(1), "lda_taskclass": gpool.loglik(Z).argmax(1) // 10,
                      "ridgeT": S.Ridge.score(WT, PZ)[:, :r + 1].argmax(1),
                      "nc_route": ((Z[:, None, :] - np.stack(cent)[None]) ** 2).sum(2).argmin(1),
                      "comb_z": (ez + oz + qz).argmax(1)}
            for k, ch in choice.items():
                A[k][r, j] = float((within[np.arange(len(yj)), ch] == yj).mean()); SEL[k][r, j] = float((ch == j).mean())
            A["ridgeP_10"][r, j] = float((S.Ridge.score(WP, PZ).argmax(1) == yj).mean())
        fresh.append(A["oracle"][r, r])
        print(r, round(angles[r], 1), {k: round(float(np.nanmean(A[k][r, :r + 1])), 4) for k in A}, round(time.time() - t0), flush=True)
    fin = {"angles": angles}
    # ---- witnesses (evaluator side)
    Xall = np.concatenate(X).astype(np.float32); tall = np.repeat(np.arange(T), 1000)
    tw = S.train_mlp_classifier(Xall, tall, T, seed=seed, epochs=20)
    fin["witness_taskid_err"] = float(np.mean([(tw(Xv[j].astype(np.float32)).argmax(1) != j).mean() for j in range(T)]))
    prs = np.random.default_rng(seed).permutation([(i, j) for i in range(T) for j in range(i + 1, T)])[:40]
    lb, pairs = S.pairwise_witness_error([x.astype(np.float32) for x in X], seed=seed, pairs=[tuple(map(int, p)) for p in prs])
    fin["pairwise_LB_hat_40pairs"] = lb
    # ---- replay baselines (MLP 784-256-10, raw images at 785 B)
    bytes_core = 4 * (nparam + sum(w.size for w in readouts) + T * 10 * 784 + 784 * 784)
    fin["bytes_core"] = bytes_core
    for tag, items in (("er_equal_bytes", int(bytes_core // 785)), ("er_2000", 2000)):
        def ev_factory(r):
            return lambda f: [float((f(Xv[j].astype(np.float32)).argmax(1) == Yv[j]).mean()) for j in range(r + 1)]
        rows = S.er_mlp([(X[r].astype(np.float32), Y[r], ev_factory(r)) for r in range(T)], 784, 10, items, seed=seed)
        Ar = np.full((T, T), np.nan)
        for r, row in enumerate(rows):
            Ar[r, :r + 1] = row
        A[tag] = Ar; fin[f"{tag}_items"] = items
    from dni.lab.scorecard import scorecard
    cards = {k: scorecard(v, list(range(T)), fresh=fresh) for k, v in A.items()}
    out = {"seed": seed, "T": T, "fin": fin, "pairwise": pairs, "A": {k: v.tolist() for k, v in A.items()},
           "SEL": {k: v.tolist() for k, v in SEL.items()},
           "final": {k: c["retention"]["final_avg"] for k, c in cards.items()},
           "forgetting": {k: c["retention"]["avg_forgetting"] for k, c in cards.items()},
           "sel_final": {k: float(np.mean(v[-1])) for k, v in SEL.items()}, "cards": cards, "sec": round(time.time() - t0)}
    with open(os.path.join(H.HERE, "runs", f"w2_rot_s{seed}_T{T}.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({"final": out["final"], "sel_final": out["sel_final"], "fin": {k: v for k, v in fin.items() if k != "angles"}}, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 20)
