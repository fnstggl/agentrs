"""H-H6: versioned growth with LEARNED frozen blocks on Split CIFAR-100 from scratch (RD's stream:
split_cifar100(0, 10), tasks 0-7, 10 classes each, class-IL), label-free selectors vs the killer baseline.

  taskset -c 49 /workspace/venvs/clr/bin/python dni/teams/H/sel_scratch.py SEED

Version v: an RD Family(16, 2) conv block (256-d) trained with cross-entropy on task v's fit split (90 %, flip + crop
augmentation, 10 epochs), frozen, scale fixed at birth; exact readout over [psi_1..psi_v] on the fit split.
Pre-declared random features: 8 random Family(16, 2) (RD/K-RD seeding), scales fixed on task 0 (archive-free at t=0).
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
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, os.path.join(H.ROOT, "dni", "teams", "RD"))
from rdlib import Family, feats, to_t, augment  # noqa: E402  (RD code, read-only)
from dni.lab.streams import split_cifar100  # noqa: E402

T, NC, W = 8, 80, 256
G_TASK, G_POOL, G_OWN = 0.1, 0.05, 0.1


def train_block(X, yl, seed, epochs=10, bs=64):
    torch.manual_seed(seed)
    fam = Family(16, 2)
    head = torch.nn.Linear(fam.dim, 10)
    opt = torch.optim.Adam(list(fam.parameters()) + list(head.parameters()), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    Xt, yt = to_t(X), torch.as_tensor(yl)
    for _ in range(epochs):
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), bs):
            b = perm[i:i + bs]
            loss = F.cross_entropy(head(fam(augment(Xt[b], g))[0]), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
    fam.eval()
    for p in fam.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        z = feats(lambda x: fam(x)[0], X[:2000])
        fam.scale.fill_(float(np.sqrt((z ** 2).mean())))
    return fam


def main(seed):
    t0 = time.time()
    tasks = split_cifar100(seed, n_tasks=10)[:T]
    cls = [np.sort(np.array(t["classes"])) for t in tasks]
    task_of = {int(c): v for v, cs in enumerate(cls) for c in cs}
    rng = np.random.default_rng(200 + seed)
    fit, cal = [], []
    for t in tasks:
        p = rng.permutation(len(t["y_train"])); k = int(0.9 * len(p)); fit.append(np.sort(p[:k])); cal.append(np.sort(p[k:]))
    # ---- pre-declared random families (declared at t = 0; scales fixed on task 0's training images)
    with torch.no_grad():
        rf = []
        for j in range(T):
            torch.manual_seed(seed * 1000 + j)
            fam = Family(16, 2)
            z = feats(lambda x: fam(x)[0], tasks[0]["x_train"][:2000]); fam.scale.fill_(float(np.sqrt((z ** 2).mean())))
            rf.append(fam)
        Rf = lambda X: np.concatenate([feats(lambda x, f=f: f(x)[0], X) for f in rf], 1).astype(np.float64)
        Rtr = [Rf(t["x_train"]) for t in tasks]; Rva = [Rf(t["x_val"]) for t in tasks]
    print("random features", round(time.time() - t0), flush=True)
    ridgeP = S.Ridge(T * W, 100)
    blocks, readouts, gown, gr, cal_e, cal_o, cal_q = [], [], [], [], [], [], []
    PSI_tr, PSI_va = {}, {}            # (block u, task v) -> features
    pool_scatter, pool_n, means, mean_cls = np.zeros((T * W, T * W)), 0, [], []
    names = ["oracle", "energy_z", "energy_q", "own_z", "own_q", "qda_task_rand", "lda_rand", "ridgeP_max",
             "ridgeP_sum", "nc_pixel", "nc_rand", "comb_z"]
    A = {k: np.full((T, T), np.nan) for k in names + ["ridgeP_100", "lda_100"]}
    SEL = {k: np.full((T, T), np.nan) for k in names}
    cent_px, cent_rf = [], []
    for r in range(T):
        tk = tasks[r]
        yl = np.searchsorted(cls[r], tk["y_train"])
        fam = train_block(tk["x_train"][fit[r]], yl[fit[r]], seed=seed * 1000 + 100 + r)
        blocks.append(fam)
        with torch.no_grad():
            f = lambda X: feats(lambda x: fam(x)[0], X).astype(np.float64)
            for v in range(r, T):
                PSI_tr[(r, v)] = f(tasks[v]["x_train"])
            for v in range(T):
                PSI_va[(r, v)] = f(tasks[v]["x_val"])
        Ztr = lambda v, idx: np.concatenate([PSI_tr[(u, v)][idx] for u in range(v + 1)], 1)
        rd = S.Ridge(W * (r + 1), 10); rd.add(Ztr(r, fit[r]), S.onehot(yl[fit[r]], 10)); readouts.append(rd.solve())
        gown.append(S.Gauss(PSI_tr[(r, r)][fit[r]], tk["y_train"][fit[r]], cls[r], G_OWN))
        g = S.Gauss(Rtr[r][fit[r]], tk["y_train"][fit[r]], cls[r], G_TASK); gr.append(g)
        pool_scatter += g.scatter; pool_n += len(fit[r]); means.append(g.mu); mean_cls.append(cls[r])
        cal_e.append(S.Calib(S.Ridge.score(readouts[r], Ztr(r, cal[r])).max(1)))
        cal_o.append(S.Calib(gown[r].loglik(PSI_tr[(r, r)][cal[r]]).max(1)))
        cal_q.append(S.Calib(S.lse(gr[r].loglik(Rtr[r][cal[r]]))))
        ridgeP.add(Rtr[r], S.onehot(tk["y_train"], 100)); WP = ridgeP.solve()
        gpool = S.Gauss.__new__(S.Gauss)
        gpool.mu, gpool.classes = np.concatenate(means), np.concatenate(mean_cls)
        gpool.set_cov(S.shrink(pool_scatter / (pool_n - len(gpool.mu)), G_POOL))
        cent_px.append(tk["x_train"][fit[r]].astype(np.float64).mean(0)); cent_rf.append(Rtr[r][fit[r]].mean(0))
        seen = np.concatenate(cls[:r + 1])
        for j in range(r + 1):
            yj = tasks[j]["y_val"]
            fz = [PSI_va[(u, j)] for u in range(r + 1)]
            Rs = [S.Ridge.score(readouts[v], np.concatenate(fz[:v + 1], 1)) for v in range(r + 1)]
            within = np.stack([cls[v][Rs[v].argmax(1)] for v in range(r + 1)], 1)
            emax = np.stack([Rs[v].max(1) for v in range(r + 1)], 1)
            omax = np.stack([gown[v].loglik(fz[v]).max(1) for v in range(r + 1)], 1)
            ez = np.stack([cal_e[v].z(emax[:, v]) for v in range(r + 1)], 1)
            eq = np.stack([cal_e[v].q(emax[:, v]) for v in range(r + 1)], 1)
            oz = np.stack([cal_o[v].z(omax[:, v]) for v in range(r + 1)], 1)
            oq = np.stack([cal_o[v].q(omax[:, v]) for v in range(r + 1)], 1)
            qt = np.stack([S.lse(gr[v].loglik(Rva[j])) for v in range(r + 1)], 1)
            qz = np.stack([cal_q[v].z(qt[:, v]) for v in range(r + 1)], 1)
            sP = S.Ridge.score(WP, Rva[j]); sL = gpool.loglik(Rva[j])
            per_task = lambda s, fn: np.stack([fn(s[:, cls[v]]) for v in range(r + 1)], 1)
            xpx = tasks[j]["x_val"].astype(np.float64)
            choice = {"oracle": np.full(len(yj), j), "energy_z": ez.argmax(1), "energy_q": (eq + 1e-6 * ez).argmax(1),
                      "own_z": oz.argmax(1), "own_q": (oq + 1e-6 * oz).argmax(1), "qda_task_rand": qt.argmax(1),
                      "lda_rand": np.array([task_of[int(c)] for c in gpool.classes[sL.argmax(1)]]),
                      "ridgeP_max": per_task(sP, lambda a: a.max(1)).argmax(1),
                      "ridgeP_sum": per_task(sP, lambda a: a.sum(1)).argmax(1),
                      "nc_pixel": ((xpx[:, None, :] - np.stack(cent_px)[None]) ** 2).sum(2).argmin(1),
                      "nc_rand": ((Rva[j][:, None, :] - np.stack(cent_rf)[None]) ** 2).sum(2).argmin(1),
                      "comb_z": (ez + oz + qz).argmax(1)}
            for k, ch in choice.items():
                A[k][r, j] = float((within[np.arange(len(yj)), ch] == yj).mean()); SEL[k][r, j] = float((ch == j).mean())
            A["ridgeP_100"][r, j] = float((seen[sP[:, seen].argmax(1)] == yj).mean())
            A["lda_100"][r, j] = float((gpool.classes[sL.argmax(1)] == yj).mean())
        print(r, {k: round(float(np.nanmean(A[k][r, :r + 1])), 4) for k in A}, round(time.time() - t0), flush=True)
    # ---- witnesses: information (CLIP witness on the same images) and representation-matched (random features)
    fin = {}
    C = H.clip_cifar()
    d = H.cifar()
    norm = lambda a: (a / np.linalg.norm(a, axis=1, keepdims=True)).astype(np.float64) * np.sqrt(512)
    allc = np.concatenate(cls)
    mtr, mva = np.isin(C["y_train"], allc), np.isin(C["y_val"], allc)
    tid = lambda y: np.array([task_of[int(c)] for c in y])
    tw = S.train_mlp_classifier(norm(C["f_train"][mtr]), tid(C["y_train"][mtr]), T, seed=seed)
    fin["witness_taskid_err_clip"] = float((tw(norm(C["f_val"][mva])).argmax(1) != tid(C["y_val"][mva])).mean())
    Rall = np.concatenate(Rtr); yall = np.concatenate([t["y_train"] for t in tasks])
    tw2 = S.train_mlp_classifier(Rall.astype(np.float32), tid(yall), T, seed=seed)
    fin["witness_taskid_err_randfeat"] = float(np.mean([(tw2(Rva[j].astype(np.float32)).argmax(1) != j).mean() for j in range(T)]))
    lb, pairs = S.pairwise_witness_error([norm(C["f_train"][np.isin(C["y_train"], cls[t])]) for t in range(T)], seed=seed)
    fin["pairwise_LB_hat_clip"] = lb
    nparam = sum(p.numel() for b in blocks for p in b.parameters())
    fin["bytes_versions"] = 4 * (nparam + sum(w.size for w in readouts) + T * (W * W + 10 * W))
    fin["bytes_randfeat_stats_fp32"] = 4 * ((T * W + 1) ** 2 + (T * W + 1) * 100)
    from dni.lab.scorecard import scorecard
    cards = {k: scorecard(v, list(range(T))) for k, v in A.items()}
    out = {"seed": seed, "fin": fin, "pairwise": pairs, "A": {k: v.tolist() for k, v in A.items()},
           "SEL": {k: v.tolist() for k, v in SEL.items()},
           "final": {k: c["retention"]["final_avg"] for k, c in cards.items()},
           "forgetting": {k: c["retention"]["avg_forgetting"] for k, c in cards.items()},
           "sel_final": {k: float(np.mean(v[-1])) for k, v in SEL.items()}, "cards": cards, "sec": round(time.time() - t0),
           "ref_RD_runs": {"replay_5500_imgs_16.8MB_own_head": 0.3915, "joint_unbounded_replay": 0.4593,
                           "iff_rand_birth_scales": 0.4035}}
    with open(os.path.join(H.HERE, "runs", f"w2_scratch_s{seed}.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({"final": out["final"], "sel_final": out["sel_final"], "fin": fin}, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]))
