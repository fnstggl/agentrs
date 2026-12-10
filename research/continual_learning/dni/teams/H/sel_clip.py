"""H-H4 / H-H5: label-free selectors for versioned growth on CLIP Split CIFAR-100 (10 x 10, class-IL).

  taskset -c 48 /workspace/venvs/clr/bin/python dni/teams/H/sel_clip.py SEED

Per task v: a block psi_v (hidden layer of a 512-256-10 MLP trained on task v's fit split, 90 %), an exact readout over
[psi_1..psi_v] on the fit split, per-version statistics (shared-space Gaussian in CLIP space h, own-space Gaussian in
psi_v space) and score calibration on the held-out 10 % of task v's own training data. Validation split for scoring.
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

T, NC, W = 10, 100, 256
G_TASK, G_POOL, G_CLASS, G_OWN = 0.1, 0.05, 0.5, 0.1      # shrinkage, fixed a priori (not tuned on validation)


def main(seed):
    t0 = time.time()
    C = H.clip_cifar()
    norm = lambda a: (a / np.linalg.norm(a, axis=1, keepdims=True)).astype(np.float64) * np.sqrt(512)
    htr, hva, ytr, yva = norm(C["f_train"]), norm(C["f_val"]), C["y_train"], C["y_val"]
    order = np.random.default_rng([seed, 13]).permutation(100)
    tasks = [np.sort(order[t * 10:(t + 1) * 10]) for t in range(T)]
    task_of = np.empty(100, int)
    for t, c in enumerate(tasks):
        task_of[c] = t
    rng = np.random.default_rng(100 + seed)
    tr_all = [np.flatnonzero(np.isin(ytr, c)) for c in tasks]
    va = [np.flatnonzero(np.isin(yva, c)) for c in tasks]
    fit, cal = [], []
    for ix in tr_all:
        p = rng.permutation(ix); k = int(0.9 * len(p)); fit.append(np.sort(p[:k])); cal.append(np.sort(p[k:]))
    # ---- pre-declared random bank P (equal width 10 x 256) + joint exact heads
    rr = np.random.default_rng(seed)
    rand = [(rr.normal(size=(512, W)) / np.sqrt(512), rr.uniform(-1, 1, W)) for _ in range(T)]
    Pf = lambda Z: np.concatenate([np.maximum(Z @ R + c, 0) for R, c in rand], 1)
    ridgeP, ridgeH = S.Ridge(T * W, NC), S.Ridge(512, NC)
    blocks, readouts, gown, gh, cal_e, cal_o, cal_q, nparam = [], [], [], [], [], [], [], 0
    pool_scatter, pool_n, means, mean_cls = np.zeros((512, 512)), 0, [], []
    sel_names = ["oracle", "energy_z", "energy_q", "own_z", "own_q", "qda_task", "qda_task_z", "lda_shared",
                 "ridgeP_max", "ridgeP_sum", "ridgeH_max", "nc_route", "synth_head", "comb_z", "poe_P", "poe_H"]
    A = {k: np.full((T, T), np.nan) for k in sel_names + ["ridgeH_100", "ridgeP_100", "lda_100"]}
    SEL = {k: np.full((T, T), np.nan) for k in sel_names}
    for r in range(T):
        yl = np.searchsorted(tasks[r], ytr[fit[r]])
        blk, npar = S.train_mlp_block(htr[fit[r]], yl, 10, width=W, seed=1000 * seed + r)
        blocks.append(blk); nparam += npar
        feats = lambda Z, v: np.concatenate([blocks[u](Z) for u in range(v + 1)], 1)
        rd = S.Ridge(W * (r + 1), 10); rd.add(feats(htr[fit[r]], r), S.onehot(yl, 10)); readouts.append(rd.solve())
        zo = blocks[r](htr[fit[r]])
        gown.append(S.Gauss(zo, ytr[fit[r]], tasks[r], G_OWN))
        g = S.Gauss(htr[fit[r]], ytr[fit[r]], tasks[r], G_TASK); gh.append(g)
        pool_scatter += g.scatter; pool_n += len(fit[r]); means.append(g.mu); mean_cls.append(tasks[r])
        # own-task calibration (held-out 10 %)
        hc = htr[cal[r]]
        cal_e.append(S.Calib(S.Ridge.score(readouts[r], feats(hc, r)).max(1)))
        cal_o.append(S.Calib(gown[r].loglik(blocks[r](hc)).max(1)))
        cal_q.append(S.Calib(S.lse(gh[r].loglik(hc))))
        ridgeP.add(Pf(htr[tr_all[r]]), S.onehot(ytr[tr_all[r]], NC)); WP = ridgeP.solve()
        ridgeH.add(htr[tr_all[r]], S.onehot(ytr[tr_all[r]], NC)); WH = ridgeH.solve()
        gpool = S.Gauss.__new__(S.Gauss)
        gpool.mu, gpool.classes = np.concatenate(means), np.concatenate(mean_cls)
        gpool.set_cov(S.shrink(pool_scatter / (pool_n - len(gpool.mu)), G_POOL))
        cent = np.stack([htr[fit[v]].mean(0) for v in range(r + 1)])   # NC-route: one mean per task (a statistic)

        def summary(Z):
            """per-version calibrated scores (n, 3 (r+1)) + the pieces the selectors need"""
            fz = [blocks[u](Z) for u in range(r + 1)]
            R = [S.Ridge.score(readouts[v], np.concatenate(fz[:v + 1], 1)) for v in range(r + 1)]
            within = np.stack([tasks[v][R[v].argmax(1)] for v in range(r + 1)], 1)
            emax = np.stack([R[v].max(1) for v in range(r + 1)], 1)
            omax = np.stack([gown[v].loglik(fz[v]).max(1) for v in range(r + 1)], 1)
            qt = np.stack([S.lse(gh[v].loglik(Z)) for v in range(r + 1)], 1)
            ez = np.stack([cal_e[v].z(emax[:, v]) for v in range(r + 1)], 1)
            eq = np.stack([cal_e[v].q(emax[:, v]) for v in range(r + 1)], 1)
            oz = np.stack([cal_o[v].z(omax[:, v]) for v in range(r + 1)], 1)
            oq = np.stack([cal_o[v].q(omax[:, v]) for v in range(r + 1)], 1)
            qz = np.stack([cal_q[v].z(qt[:, v]) for v in range(r + 1)], 1)
            return within, {"energy_z": ez, "energy_q": eq + 1e-6 * ez, "own_z": oz, "own_q": oq + 1e-6 * oz,
                            "qda_task": qt, "qda_task_z": qz, "comb_z": ez + oz + qz}, np.concatenate([ez, oz, qz], 1), R

        # synthetic-sample selector head: Gaussian draws from stored per-version statistics -> logistic over summaries
        from sklearn.linear_model import LogisticRegression
        srng = np.random.default_rng(10_000 + 100 * seed + r)
        Xs, ts = [], []
        for v in range(r + 1):
            x, _ = gh[v].sample(60, srng); Xs.append(x); ts.append(np.full(len(x), v))
        Xs, ts = np.concatenate(Xs), np.concatenate(ts)
        sh = LogisticRegression(max_iter=2000, C=1.0).fit(summary(Xs)[2], ts) if r > 0 else None
        seen = np.concatenate(tasks[:r + 1])
        for j in range(r + 1):
            Z, yj = hva[va[j]], yva[va[j]]
            within, sc, U, Rv = summary(Z)
            sP = S.Ridge.score(WP, Pf(Z)); sH = S.Ridge.score(WH, Z)
            sL = gpool.loglik(Z)                                               # pooled LDA over all seen classes
            per_task = lambda s, f: np.stack([f(s[:, tasks[v]]) for v in range(r + 1)], 1)
            choice = {"oracle": np.full(len(Z), j),
                      **{k: v.argmax(1) for k, v in sc.items()},
                      "lda_shared": task_of[gpool.classes[sL.argmax(1)]],
                      "ridgeP_max": per_task(sP, lambda a: a.max(1)).argmax(1),
                      "ridgeP_sum": per_task(sP, lambda a: a.sum(1)).argmax(1),
                      "ridgeH_max": per_task(sH, lambda a: a.max(1)).argmax(1),
                      "nc_route": ((Z[:, None, :] - cent[None]) ** 2).sum(2).argmin(1),
                      "synth_head": sh.predict(U) if sh is not None else np.zeros(len(Z), int)}
            for k, ch in choice.items():
                A[k][r, j] = float((within[np.arange(len(Z)), ch] == yj).mean())
                SEL[k][r, j] = float((ch == j).mean())
            for tag, sJ in (("poe_P", sP), ("poe_H", sH)):        # soft: joint class score + the class's version score
                full = np.full((len(Z), NC), -np.inf)
                for v in range(r + 1):
                    full[:, tasks[v]] = sJ[:, tasks[v]] + Rv[v]
                pc = full.argmax(1)
                A[tag][r, j] = float((pc == yj).mean()); SEL[tag][r, j] = float((task_of[pc] == j).mean())
            A["ridgeH_100"][r, j] = float((seen[sH[:, seen].argmax(1)] == yj).mean())
            A["ridgeP_100"][r, j] = float((seen[sP[:, seen].argmax(1)] == yj).mean())
            A["lda_100"][r, j] = float((gpool.classes[sL.argmax(1)] == yj).mean())
        print(r, {k: round(float(np.nanmean(A[k][r, :r + 1])), 4) for k in A}, round(time.time() - t0), flush=True)
    # ---- final-only: per-class shrunk covariances (FeCAM-like), as a selector and as a 100-way classifier
    fin = {}
    gcls = []
    for v in range(T):
        for c in tasks[v]:
            Zc = htr[fit[v]][ytr[fit[v]] == c]
            gc = S.Gauss(Zc, np.full(len(Zc), c), [c], G_CLASS); gcls.append(gc)
    cls_order = np.concatenate(tasks)
    qa, qs, q100 = [], [], []
    for j in range(T):
        Z, yj = hva[va[j]], yva[va[j]]
        L = np.concatenate([gc.loglik(Z) for gc in gcls], 1)
        r = T - 1
        within, _, _, _ = summary(Z)
        ch = task_of[cls_order[L.argmax(1)]]
        qa.append(float((within[np.arange(len(Z)), ch] == yj).mean())); qs.append(float((ch == j).mean()))
        q100.append(float((cls_order[L.argmax(1)] == yj).mean()))
    fin["qda_class"] = {"versioned_acc": float(np.mean(qa)), "sel_acc": float(np.mean(qs)), "acc_100way": float(np.mean(q100))}
    # ---- witnesses (evaluator side, all data): task-ID MLP, 100-way MLP, pairwise plug-in bound
    Xall, yall = htr, ytr
    m = np.isin(yall, order)
    tw = S.train_mlp_classifier(Xall[m], task_of[yall[m]], T, seed=seed)
    fin["witness_taskid_err"] = float((tw(hva).argmax(1) != task_of[yva]).mean())
    cw = S.train_mlp_classifier(Xall, yall, NC, seed=seed)
    fin["joint_mlp_100way_acc"] = float((cw(hva).argmax(1) == yva).mean())
    lb, pairs = S.pairwise_witness_error([htr[tr_all[t]] for t in range(T)], seed=seed)
    fin["pairwise_LB_hat"] = lb
    # ---- replay at equal bytes (MLP 512-256-100 over CLIP features, 2,052 B per stored item)
    bytes_core = 4 * (nparam + sum(w.size for w in readouts)) + 4 * (NC * 512 + 512 * 512)       # blocks, readouts, means, pooled cov
    bytes_full = bytes_core + 4 * (T * 512 * 512 + T * (W * W + 10 * W))                          # + per-version covs
    fin["bytes_core"], fin["bytes_full"] = bytes_core, bytes_full
    for tag, b in (("er_core", bytes_core), ("er_full", bytes_full)):
        items = int(b // (512 * 4 + 4))

        def ev_factory(r):
            def ev(f):
                seen = np.concatenate(tasks[:r + 1])
                return [float((seen[f(hva[va[j]])[:, seen].argmax(1)] == yva[va[j]]).mean()) for j in range(r + 1)]
            return ev
        rows = S.er_mlp([(htr[tr_all[r]].astype(np.float32), ytr[tr_all[r]], ev_factory(r)) for r in range(T)], 512, NC,
                        items, seed=seed)
        Ar = np.full((T, T), np.nan)
        for r, row in enumerate(rows):
            Ar[r, :r + 1] = row
        A[tag] = Ar
        fin[f"{tag}_items"] = items
    from dni.lab.scorecard import scorecard
    cards = {k: scorecard(v, list(range(T))) for k, v in A.items()}
    out = {"seed": seed, "fin": fin, "pairwise": pairs, "A": {k: v.tolist() for k, v in A.items()},
           "SEL": {k: v.tolist() for k, v in SEL.items()},
           "final": {k: c["retention"]["final_avg"] for k, c in cards.items()},
           "forgetting": {k: c["retention"]["avg_forgetting"] for k, c in cards.items()},
           "sel_final": {k: float(np.mean(v[-1])) for k, v in SEL.items()}, "cards": cards, "sec": round(time.time() - t0)}
    with open(os.path.join(H.HERE, "runs", f"w2_clip_s{seed}.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({"final": out["final"], "sel_final": out["sel_final"], "fin": fin}, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]))
