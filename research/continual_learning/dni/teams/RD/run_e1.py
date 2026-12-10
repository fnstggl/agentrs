"""E1/E2 discovery runs on split_cifar100 (10 tasks of 10 classes; tasks 0-7 trained, tasks 8-9 = 20 HELD-OUT classes).

Arms
  iff-ce     immutable feature families: one new 3-conv family per task, trained with CE on that task, then frozen
  iff-res    same, but each new family is fitted (MSE) to the RESIDUAL of the current archive-free cumulative head
  iff-lat    iff-ce + lateral 1x1 inputs from all earlier (frozen) families: psi_t(phi_<t maps, x)
  iff-rand   same-size random families, never trained (H-B3 control: random expansion)
  mono-ft    one CNN (conv params matched to 8 families), sequential fine-tuning, CE over seen classes
  mono-rep   same + class-balanced replay buffer of --mem images (equal compute: half of each batch is replay)
  mono-joint same, batches drawn uniformly from ALL data seen so far (unbounded replay, equal compute; reference)
  mono-rand  the mono CNN at random init, never trained (frozen random features + exact head)
  mono-fd    mono-ft + feature distillation to the previous encoder (beta * MSE on current data): "plastic but
             transportable" regime for the transported head (PROPOSAL_RD3 T4)

Measured at checkpoints r = 0 (init) .. 8 (after task 7):
  acc[v][r][t]  class-incremental accuracy (argmax over all seen classes) on task t's validation images, per head v
  probe[r]      ridge linear probe on the 20 held-out classes (their train split -> their val split); lambda chosen
                by an internal split of the probe's train data
  probe10[r]    10-shot version (mean of 5 draws, fixed lambda)
Heads v: iff-*: zero / lin / linN (archive-free transports) and oracle (archive backfill = exact joint ridge)
         mono-*: own (its softmax head) / stale / lin / linN (archive-free statistic transport across encoder changes)
                 and oracle (exact ridge on all seen data with the current encoder = what is linearly decodable)

Usage: python run_e1.py ARM SEED [--epochs 8] [--mem 2000] [--lam 1.0] [--c 16] [--cm 45]
"""
from __future__ import annotations

import argparse
import copy
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rdlib import (HERE, Bank, Family, Stats, Timer, aug1, augment, feats, kshot_probe, nparams, predict, probe,
                   solve, to_t)
from dni.lab.streams import split_cifar100

N_TRAIN_TASKS = 8


def train_net(net_fn, params, X, Y, steps, seed, loss_fn, bs=128, lr=1e-3, extra=None, n_extra=0):
    """Adam for `steps` minibatches of bs current samples (+ n_extra samples from extra(n_extra, gen))."""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(params, lr=lr)
    n, done, seen = len(X), 0, 0
    while done < steps:
        perm = torch.randperm(n, generator=gen).numpy()
        for i in range(0, n - bs + 1 if n >= bs else 1, bs):
            idx = perm[i:i + bs]
            xb, yb = to_t(X[idx]), Y[idx]
            if extra is not None and n_extra > 0:
                ex, ey = extra(n_extra, gen)
                xb, yb = torch.cat([xb, to_t(ex)]), np.concatenate([yb, ey])
            loss = loss_fn(net_fn(augment(xb, gen)), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            seen += len(yb)
            done += 1
            if done >= steps:
                break
    return seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm")
    ap.add_argument("seed", type=int)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--mem", type=int, default=2000)
    ap.add_argument("--lam", type=float, default=1.0, help="head ridge lambda per 1,000 samples (features RMS ~ 1)")
    ap.add_argument("--c", type=int, default=16)
    ap.add_argument("--cm", type=int, default=45)
    ap.add_argument("--pool", type=int, default=2)
    ap.add_argument("--ntasks", type=int, default=N_TRAIN_TASKS)
    ap.add_argument("--beta", type=float, default=10.0, help="feature-distillation weight (mono-fd)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    timer = Timer()
    torch.manual_seed(a.seed)
    tasks = split_cifar100(a.seed, n_tasks=10)
    train_tasks, held = tasks[:N_TRAIN_TASKS], tasks[N_TRAIN_TASKS:]
    hx_tr = np.concatenate([t["x_train"] for t in held]); hy_tr = np.concatenate([t["y_train"] for t in held])
    hx_va = np.concatenate([t["x_val"] for t in held]); hy_va = np.concatenate([t["y_val"] for t in held])
    rng = np.random.default_rng([a.seed, 99])
    R = N_TRAIN_TASKS + 1
    out = {"arm": a.arm, "seed": a.seed, "args": vars(a), "probe": [None] * R, "probe10": [None] * R,
           "probe_lam": [None] * R, "acc": {}, "info": [], "family_probe": [None] * R,
           "split": "split_cifar100(seed, n_tasks=10): tasks 0-7 trained, 8-9 held out; validation split only"}
    steps_per_task = a.epochs * len(train_tasks[0]["y_train"]) // 128

    def lam_for(st):
        return a.lam * st.n / 1000.0

    def eval_head(st, Zva_list, classes, upto):
        W = solve(st, lam_for(st), classes)
        return [float((predict(W, Z, classes) == t["y_val"]).mean()) for Z, t in zip(Zva_list[:upto], train_tasks)]

    def set_acc(v, r, accs):
        out["acc"].setdefault(v, [[None] * N_TRAIN_TASKS for _ in range(R)])
        for t, x in enumerate(accs):
            out["acc"][v][r][t] = x

    def do_probe(r, Ftr, Fva):
        p, lam = probe(Ftr, hy_tr, Fva, hy_va, rng)
        out["probe"][r], out["probe_lam"][r] = p, lam
        out["probe10"][r] = kshot_probe(Ftr, hy_tr, Fva, hy_va, k=10, draws=5, seed=a.seed)

    def relerr(st, ref):
        return (float(np.linalg.norm(st.S - ref.S) / np.linalg.norm(ref.S)),
                float(np.linalg.norm(st.B - ref.B) / np.linalg.norm(ref.B)))

    if a.arm.startswith("iff"):
        mode = a.arm.split("-")[1]
        bank = Bank()
        va_fam, htr, hva = [], [], []
        old_full = None                       # all families' features on all PAST train data (oracle's archive)
        heads = {v: Stats(0) for v in ("oracle", "zero", "lin", "linN")}
        f0 = Family(a.c, a.pool)              # r = 0: an untrained family as the initial representation (probe only)
        z = feats(lambda x: f0(x)[0], hx_tr[:2000])
        f0.scale.fill_(float(np.sqrt((z ** 2).mean())))
        do_probe(0, feats(lambda x: f0(x)[0], hx_tr), feats(lambda x: f0(x)[0], hx_va))
        for t, task in enumerate(train_tasks[:a.ntasks]):
            classes = sorted(sum((tt["classes"] for tt in train_tasks[:t + 1]), []))
            torch.manual_seed(a.seed * 1000 + t)
            fam = Family(a.c, a.pool, n_prev=t, c_prev=a.c, lateral=(mode == "lat"))
            bank.fams.append(fam)
            X, Y = task["x_train"], task["y_train"]
            Zold_cur = feats(lambda x: torch.cat(bank.forward_maps(x, upto=t)[0], 1), X) if t else \
                np.zeros((len(Y), 0), np.float32)
            n_img = 0
            info = {"t": t}
            if mode in ("ce", "lat"):
                loc = {c: i for i, c in enumerate(task["classes"])}
                yl = np.array([loc[c] for c in Y])
                ro = nn.Linear(fam.dim, len(loc))
                n_img = train_net(lambda xb: ro(bank.forward_maps(xb)[0][-1]),
                                  list(fam.parameters()) + list(ro.parameters()), X, yl, steps_per_task, a.seed + t,
                                  lambda o, yb: F.cross_entropy(o, torch.from_numpy(yb)))
            elif mode == "res":
                st = heads["linN"].copy()     # deployed archive-free head, with the current data on OLD features
                st.add(Zold_cur, Y)
                W = solve(st, lam_for(st), classes)
                pred = aug1(Zold_cur.astype(np.float64)) @ W
                Yo = np.zeros((len(Y), len(classes)))
                Yo[np.arange(len(Y)), np.searchsorted(classes, Y)] = 1.0
                Rz = torch.from_numpy((Yo - pred).astype(np.float32))
                info["resid_mse_before"] = float(((Yo - pred) ** 2).mean())
                ro = nn.Linear(fam.dim, len(classes))
                n_img = train_net(lambda xb: ro(bank.forward_maps(xb)[0][-1]),
                                  list(fam.parameters()) + list(ro.parameters()), X, np.arange(len(Y)),
                                  steps_per_task, a.seed + t,
                                  lambda o, ib: F.mse_loss(o, Rz[torch.from_numpy(ib)]) * len(classes))
            info["imgs_trained"] = n_img
            for p in fam.parameters():
                p.requires_grad_(False)
            fnew = lambda x: bank.forward_maps(x)[0][-1]
            z = feats(fnew, X)
            fam.scale.fill_(float(np.sqrt((z ** 2).mean())))      # fixed at birth
            Gcur = feats(fnew, X)
            Zcur = np.concatenate([Zold_cur, Gcur], 1)
            va_fam.append([feats(fnew, tt["x_val"]) for tt in train_tasks])   # immutable: cache at birth
            Zva = [np.concatenate([va_fam[j][k] for j in range(t + 1)], 1) for k in range(t + 1)]
            htr.append(feats(fnew, hx_tr)); hva.append(feats(fnew, hx_va))
            # ---- heads: oracle first (its pre-current statistic is the reference for transport error)
            Gold = None
            if t > 0:
                Xold = np.concatenate([tt["x_train"] for tt in train_tasks[:t]])
                yold = np.concatenate([tt["y_train"] for tt in train_tasks[:t]])
                Gold = feats(fnew, Xold)                              # archive access: oracle + diagnostics only
                heads["oracle"].set_oracle_block(np.concatenate([old_full, Gold], 1), yold)
                for v in ("zero", "lin", "linN"):
                    i = heads[v].grow(v, Gcur.shape[1], Zold_cur, Gcur)
                    if "resid_frac" in i:
                        info["resid_frac"] = i["resid_frac"]
                    info[f"{v}_S_relerr"], info[f"{v}_B_relerr"] = relerr(heads[v], heads["oracle"])
            for v in heads:
                if t == 0:
                    heads[v] = Stats(Zcur.shape[1])
                heads[v].add(Zcur, Y)
                set_acc(v, t + 1, eval_head(heads[v], Zva, classes, t + 1))
            old_full = Zcur.copy() if t == 0 else np.concatenate([np.concatenate([old_full, Gold], 1), Zcur], 0)
            do_probe(t + 1, np.concatenate(htr, 1), np.concatenate(hva, 1))
            out["family_probe"][t + 1], _ = probe(htr[-1], hy_tr, hva[-1], hy_va, rng)
            info["cpu_s"] = timer()
            out["info"].append(info)
            print(f"[{a.arm} s{a.seed}] task {t}: probe {out['probe'][t + 1]:.3f} p10 {out['probe10'][t + 1]:.3f} "
                  f"fam {out['family_probe'][t + 1]:.3f} | "
                  + " ".join(f"{v} {np.mean(out['acc'][v][t + 1][:t + 1]):.3f}" for v in heads)
                  + f" | {timer():.0f}s", flush=True)
        out["arch"] = {"total_params": sum(nparams(f) for f in bank.fams), "feature_dim": int(Zcur.shape[1]),
                       "head_state_bytes_fp32": int(4 * (heads["linN"].S.size + heads["linN"].B.size)),
                       "families": len(bank.fams)}
    else:
        mode = a.arm.split("-")[1]
        net = Family(a.cm, a.pool)
        head = nn.Linear(net.dim, 100)
        fz = lambda x: net(x)[0]
        z = feats(fz, train_tasks[0]["x_train"][:2000])
        net.scale.fill_(float(np.sqrt((z ** 2).mean())))
        do_probe(0, feats(fz, hx_tr), feats(fz, hx_va))
        heads = {v: None for v in (("oracle", "stale", "lin", "linN") if mode != "rand" else ("oracle",))}
        buf_x, buf_y = np.zeros((0, 3072), np.uint8), np.zeros(0, np.int64)
        prev = None
        for t, task in enumerate(train_tasks[:a.ntasks]):
            classes = sorted(sum((tt["classes"] for tt in train_tasks[:t + 1]), []))
            mask = torch.full((100,), -1e9)
            mask[classes] = 0.0
            X, Y = task["x_train"], task["y_train"]
            n_img = 0
            if mode != "rand":
                net.train()
                bs, n_extra, extra = 128, 0, None
                if mode == "rep" and len(buf_y):
                    bs, n_extra = 64, 64
                    extra = lambda m, gen: (lambda ii: (buf_x[ii], buf_y[ii]))(
                        torch.randint(0, len(buf_y), (m,), generator=gen).numpy())
                elif mode == "joint" and t > 0:
                    allx = np.concatenate([tt["x_train"] for tt in train_tasks[:t]])
                    ally = np.concatenate([tt["y_train"] for tt in train_tasks[:t]])
                    bs = max(8, int(round(128 / (t + 1))))
                    n_extra = 128 - bs
                    extra = lambda m, gen: (lambda ii: (allx[ii], ally[ii]))(
                        torch.randint(0, len(ally), (m,), generator=gen).numpy())
                if mode == "fd" and prev is not None:     # feature distillation to the previous encoder
                    def nf(xb):
                        z = net(xb)[0]
                        with torch.no_grad():
                            zp = prev(xb)[0]
                        return head(z) + mask, z, zp
                    lf = lambda o, yb: F.cross_entropy(o[0], torch.from_numpy(yb)) + a.beta * F.mse_loss(o[1], o[2])
                else:
                    nf = lambda xb: head(net(xb)[0]) + mask
                    lf = lambda o, yb: F.cross_entropy(o, torch.from_numpy(yb))
                n_img = train_net(nf, list(net.parameters()) + list(head.parameters()),
                                  X, Y, steps_per_task, a.seed + t, lf, bs=bs, extra=extra, n_extra=n_extra)
                net.eval()
                if t == 0:                                    # fix the feature scale once, after the first task
                    net.scale.fill_(1.0)
                    z = feats(fz, X[:2000])
                    net.scale.fill_(float(np.sqrt((z ** 2).mean())))
                if mode == "rep":                             # class-balanced buffer over all seen classes
                    q = a.mem // len(classes)
                    pool_x, pool_y = np.concatenate([buf_x, X]), np.concatenate([buf_y, Y])
                    keep = np.concatenate([np.flatnonzero(pool_y == c)[:q] for c in classes])
                    buf_x, buf_y = pool_x[keep], pool_y[keep]
            Zcur = feats(fz, X)
            Zva = [feats(fz, tt["x_val"]) for tt in train_tasks[:t + 1]]
            if mode != "rand":
                with torch.no_grad():
                    accs = [float(((head(torch.from_numpy(Z)) + mask).argmax(1).numpy() == tt["y_val"]).mean())
                            for Z, tt in zip(Zva, train_tasks)]
                set_acc("own", t + 1, accs)
            info = {"t": t, "imgs_trained": n_img}
            if t:
                Xold = np.concatenate([tt["x_train"] for tt in train_tasks[:t]])
                yold = np.concatenate([tt["y_train"] for tt in train_tasks[:t]])
                Zold_new = feats(fz, Xold)                    # archive: oracle + diagnostics only
                Zprev_cur = feats(lambda x: prev(x)[0], X) if mode != "rand" else None
            for v in heads:
                if heads[v] is None:
                    heads[v] = Stats(Zcur.shape[1])
                elif v == "oracle":
                    heads[v] = Stats(Zcur.shape[1]); heads[v].add(Zold_new, yold)
                elif v in ("lin", "linN"):
                    info["resid_frac"] = heads[v].transport(Zprev_cur, Zcur, noise=(v == "linN"))["resid_frac"]
                if t and v != "oracle":
                    info[f"{v}_S_relerr"], info[f"{v}_B_relerr"] = relerr(heads[v], heads["oracle"])
                heads[v].add(Zcur, Y)
                set_acc(v, t + 1, eval_head(heads[v], Zva, classes, t + 1))
            if mode != "rand":
                prev = copy.deepcopy(net).eval()
            do_probe(t + 1, feats(fz, hx_tr), feats(fz, hx_va))
            info["cpu_s"] = timer()
            out["info"].append(info)
            print(f"[{a.arm} s{a.seed}] task {t}: probe {out['probe'][t + 1]:.3f} p10 {out['probe10'][t + 1]:.3f} | "
                  + " ".join(f"{v} {np.mean(out['acc'][v][t + 1][:t + 1]):.3f}" for v in out["acc"])
                  + f" | {timer():.0f}s", flush=True)
        out["arch"] = {"total_params": nparams(net) + nparams(head), "feature_dim": int(net.dim),
                       "replay_bytes": int(buf_x.nbytes + buf_y.nbytes) if mode == "rep" else 0,
                       "head_state_bytes_fp32": int(4 * (heads["oracle"].S.size + heads["oracle"].B.size))}
    out["cpu_s"] = timer()
    os.makedirs(os.path.join(HERE, "runs"), exist_ok=True)
    fn = os.path.join(HERE, "runs", f"e1_{a.arm}_s{a.seed}{a.tag}.json")
    json.dump(out, open(fn, "w"))
    print("wrote", fn, f"cpu {timer():.0f}s")


if __name__ == "__main__":
    main()
