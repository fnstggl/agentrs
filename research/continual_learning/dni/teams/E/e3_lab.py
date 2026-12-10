"""E3 (HYPOTHESIS_CARD_E3.md): do slow-EMA-learned residual features ADD to a frozen random-2048 dictionary with an
exact cumulative head, against a WIDER random dictionary at matched persistent bytes?

    PYTHONPATH=. taskset -c 52 python dni/teams/E/e3_lab.py cifar 0 main     # continual learner + all heads
    PYTHONPATH=. taskset -c 53 python dni/teams/E/e3_lab.py cifar 0 joint    # joint reference at the same budget
    PYTHONPATH=. taskset -c 53 python dni/teams/E/e3_lab.py cifar 0 fresh    # fresh per-task nets (plasticity)

Stream / data: dni/lab/streams.py via cls_lab.load_stream (dev / validation only). CIFAR: split_cifar100(seed, 10),
tasks 0-7 trained class-incrementally, 8-9 never trained (novel-class probe). MNIST: mnist_shift(seed, 20, 'rot').
Random dictionary: K conv families (CIFAR: RD's rdlib.Family(16, 2), seeds seed*1000+j, the critic's construction;
MNIST: the same architecture for 1x28x28), each scale fixed on TASK-0 data, so the dictionary is declared at t = 0.
The first 8 families are the RF-2048 base; all K families are the byte-matched RF-wide control.
Slow learner psi: cls_lab.Net, ER (stream batch 32 + store batch 32) + stable EMA (tau = 0.6 task), SGD momentum 0.9,
wd 5e-4, cosine LR from 0.05 restarted per task; reservoir store M = 2,000 (insertion in the first epoch only).
Heads (exact cumulative ridge, bias unpenalised, lambda = n/1000), re-solved after every task:
  rf      ridge over phi_rf (exact)                      rfw   ridge over the K-family dictionary (exact)
  cat_t   ridge over [phi_rf || psi], psi-blocks moved by the affine anchor map at each consolidation (CAT-T)
  cat_tc  cat_t + anchor-fit residual covariance charge (linN-style)
  cat_s   ridge over [phi_rf || psi] with stale psi-blocks (no transport)
  psi_t   ridge over psi only (transported)              net   the slow (EMA) network's own head
Output: res_e3/<kind>_<part>_s<seed>.json
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "RD"))
import cls_lab as L  # noqa: E402
from randfeat_baseline import MnistFamily  # noqa: E402
from rdlib import Family  # noqa: E402  (read-only use of Team RD's module)

torch.set_num_threads(1)
OUT = os.path.join(HERE, "res_e3")
CFG = {
    "cifar": dict(epochs=10, bs=32, mbs=32, lr=0.05, mom=0.9, wd=5e-4, tau_s=0.6, M=2000, K=12, n_base=8),
    "mnist": dict(epochs=5, bs=32, mbs=32, lr=0.05, mom=0.9, wd=5e-4, tau_s=0.6, M=2000, K=10, n_base=8),
}
CFG["mnists"] = dict(CFG["mnist"])   # MNIST rotations with anti-aliased rotation (rot_mode="smooth", Team H control)
LAM_A = 1e-3          # anchor-map ridge, relative to the mean eigenvalue of the anchor Gram
PROBE_SHRINK = 0.1    # novel-class ridge probe: lambda = 0.1 * trace(S) / D


# ------------------------------------------------------------------------------------------------------ streams
def load_stream(kind, seed):
    """cls_lab streams; 'mnists' = the same mnist_shift stream with rot_mode='smooth' (no nearest-neighbour
    angle fingerprint; coordinator / Team H request)."""
    if kind != "mnists":
        return L.load_stream(kind, seed)
    from dni.lab.streams import mnist_shift
    tasks = mnist_shift(seed, n_tasks=20, kind="rot", per_task=1000, val_per_task=200, rot_mode="smooth")
    for t in tasks:
        t["X"], t["Y"] = L.to_tensor(t["x_train"], "mnist"), torch.from_numpy(t["y_train"])
        t["Xv"], t["Yv"] = L.to_tensor(t["x_val"], "mnist"), torch.from_numpy(t["y_val"])
    return tasks, 20, 10


def rotate_fn(kind):
    from dni.lab.streams import _rotate, _rotate_smooth
    return _rotate_smooth if kind == "mnists" else _rotate


# ------------------------------------------------------------------------------------------------ random dictionary
@torch.no_grad()
def feats(fn, X: torch.Tensor, bs: int = 500) -> np.ndarray:
    return np.concatenate([fn(X[i:i + bs]).numpy() for i in range(0, len(X), bs)]).astype(np.float32)


def families(kind, seed, tasks, K):
    fams = []
    for j in range(K):
        torch.manual_seed(seed * 1000 + j)
        if kind == "cifar":
            f = Family(16, 2, n_prev=j, c_prev=16, lateral=False).eval()
            g = (lambda f_: (lambda x: f_(x)[0]))(f)
        else:
            f = MnistFamily().eval()
            g = f
        z = feats(g, tasks[0]["X"][:2000])
        f.scale.fill_(float(np.sqrt((z ** 2).mean())))
        fams.append(g)

    def fn(x):
        return torch.cat([g(x) for g in fams], 1)
    return fn


# ---------------------------------------------------------------------------------------------------- ridge stats
class Ridge:
    """Cumulative ridge statistics over augmented features u = [1, z] (float64), global label columns."""

    def __init__(self, D, n_cls):
        self.S = np.zeros((D + 1, D + 1))
        self.B = np.zeros((D + 1, n_cls))
        self.n = 0

    @staticmethod
    def aug(Z):
        return np.concatenate([np.ones((len(Z), 1)), Z.astype(np.float64)], 1)

    def add(self, Z, y):
        U = self.aug(Z)
        self.S += U.T @ U
        Y = np.zeros((len(y), self.B.shape[1]))
        Y[np.arange(len(y)), y] = 1.0
        self.B += U.T @ Y
        self.n += len(y)

    def solve(self, classes, idx=None, extra=None):
        """idx: augmented indices to use (sub-block, must include 0); extra: matrix added to S[idx, idx]."""
        S = self.S if idx is None else self.S[np.ix_(idx, idx)]
        B = self.B if idx is None else self.B[idx]
        if extra is not None:
            S = S + extra
        P = np.eye(S.shape[0])
        P[0, 0] = 1e-8
        return np.linalg.solve(S + (self.n / 1000.0) * P, B[:, classes])


def scores(W, Z):
    return Ridge.aug(Z) @ W


# -------------------------------------------------------------------------------------------------------- training
def make_opt(net, cfg):
    return torch.optim.SGD(net.parameters(), lr=cfg["lr"], momentum=cfg["mom"], weight_decay=cfg["wd"])


def set_lr(opt, cfg, step, total):
    lr = 0.5 * cfg["lr"] * (1 + math.cos(math.pi * step / total))
    for g in opt.param_groups:
        g["lr"] = lr


@torch.no_grad()
def psi_of(net, X, scale=1.0):
    return L.predict(net, X)[1].numpy().astype(np.float32) / scale


def seen_mask(kind, tasks, t, n_out):
    m = torch.zeros(n_out, dtype=torch.bool)
    if kind == "cifar":
        for k in range(t + 1):
            m[torch.tensor(tasks[k]["classes"])] = True
    else:
        m[:] = True
    return m


def bytes_of(D_rf, d_psi, n_cls, net_params, n_nets, M, item_bytes):
    gram = lambda D: (D + 1) ** 2 * 4 + (D + 1) * n_cls * 4          # fp32 Gram + B
    return {"rf_head": gram(D_rf), "cat_head": gram(D_rf + d_psi), "nets": net_params * 4 * n_nets,
            "store": M * item_bytes, "anchors": M * d_psi * 4,
            "learned_total": gram(D_rf + d_psi) + net_params * 4 * n_nets + M * item_bytes + M * d_psi * 4}


SMOKE = False


def main_run(kind, seed):
    cfg = CFG[kind]
    t0 = time.process_time()
    tasks, n_train, n_out = load_stream(kind, seed)
    if SMOKE:
        n_train = 3
    fn = families(kind, seed, tasks, cfg["K"])
    RFtr = [feats(fn, T["X"]) for T in tasks]
    RFva = [feats(fn, T["Xv"]) for T in tasks]
    D_base = 256 * cfg["n_base"]
    D_wide = RFtr[0].shape[1]
    print(f"[{kind} s{seed}] random features {D_wide}-d in {time.process_time() - t0:.0f}s", flush=True)

    torch.manual_seed(seed * 1000 + 7)
    gen = torch.Generator().manual_seed(seed * 1000 + 11)
    pgen = torch.Generator().manual_seed(seed * 1000 + 13)
    net = L.Net(kind, n_out)
    ema = copy.deepcopy(net)
    opt = make_opt(net, cfg)
    d_psi = net.feat_dim
    store = L.Reservoir(cfg["M"], tuple(tasks[0]["X"].shape[1:]), n_out, seed)
    aug = kind == "cifar"
    psi_idx = np.arange(1 + D_base, 1 + D_base + d_psi)
    rf_idx = np.arange(0, 1 + D_base)
    psi_only_idx = np.concatenate([[0], psi_idx])

    cat = Ridge(D_base + d_psi, n_out)       # transported
    stale = Ridge(D_base + d_psi, n_out)     # stale
    wide = Ridge(D_wide, n_out)              # exact RF-wide
    charge = np.zeros((d_psi, d_psi))
    s_psi = None
    anc = None                                # (ver, psi_{t-1}) for every store slot at the last consolidation
    heads = ("rf", "rfw", "cat_t", "cat_tc", "cat_s", "psi_t", "net")
    A = {h: np.zeros((n_train, len(tasks))) for h in heads}
    Atil = {h: np.zeros((n_train, len(tasks))) for h in heads}
    transport_log = []
    for t in range(n_train):
        T = tasks[t]
        seen = seen_mask(kind, tasks, t, n_out)
        n = len(T["Y"])
        spt = cfg["epochs"] * math.ceil(n / cfg["bs"])
        a_s = 1 - 1 / max(2.0, cfg["tau_s"] * spt)
        step = 0
        for ep in range(cfg["epochs"]):
            perm = torch.randperm(n, generator=pgen)
            for b in range(0, n, cfg["bs"]):
                idx = perm[b:b + cfg["bs"]]
                xb, yb = T["X"][idx], T["Y"][idx]
                xin, yin = (L.augment(xb, gen) if aug else xb), yb
                if store.size() > 0:
                    xm, ym, _ = store.sample(cfg["mbs"], gen)
                    xin = torch.cat([xin, L.augment(xm, gen) if aug else xm])
                    yin = torch.cat([yin, ym])
                set_lr(opt, cfg, step, spt)
                loss = F.cross_entropy(net(xin).masked_fill(~seen, -1e9), yin)
                opt.zero_grad()
                loss.backward()
                opt.step()
                L.ema_update(ema, net, a_s)
                step += 1
                if ep == 0:
                    store.add(xb, yb, torch.zeros(len(yb), n_out))
        # ---------------------------------------------------------------- consolidation into the exact heads
        if s_psi is None:
            s_psi = float(np.sqrt((psi_of(ema, T["X"][:2000]) ** 2).mean())) + 1e-8
        sz = store.size()
        psi_store = psi_of(ema, store.x[:sz], s_psi)
        if anc is not None:                                          # move old psi-statistics by anchor drift
            m = min(len(anc[1]), sz)                                 # slots that existed at the last step
            ok = (store.ver[:m] == anc[0][:m]).numpy()
            Xa = np.concatenate([anc[1][:m][ok], np.ones((ok.sum(), 1), np.float32)], 1).astype(np.float64)
            Ya = psi_store[:m][ok].astype(np.float64)
            G = Xa.T @ Xa
            Amap = np.linalg.solve(G + LAM_A * np.trace(G) / G.shape[0] * np.eye(G.shape[0]), Xa.T @ Ya)
            E = Ya - Xa @ Amap
            Aw, ab = Amap[:-1], Amap[-1]
            Q = np.zeros((d_psi, cat.S.shape[0]))
            Q[:, 0] = ab
            Q[:, psi_idx] = Aw.T
            PS = cat.S.copy()
            PS[psi_idx, :] = Q @ cat.S
            S2 = PS.copy()
            S2[:, psi_idx] = PS @ Q.T
            cat.S = S2
            cat.B[psi_idx, :] = Q @ cat.B
            charge = Aw.T @ charge @ Aw + cat.n * (E.T @ E) / len(E)
            transport_log.append({"task": t, "anchors": int(ok.sum()),
                                  "fit_r2": float(1 - (E ** 2).sum() / ((Ya - Ya.mean(0)) ** 2).sum())})
        psi_tr = psi_of(ema, T["X"], s_psi)
        Zcat = np.concatenate([RFtr[t][:, :D_base], psi_tr], 1)
        cat.add(Zcat, T["y_train"])
        stale.add(Zcat, T["y_train"])
        wide.add(RFtr[t], T["y_train"])
        anc = (store.ver.clone(), psi_store)
        # ---------------------------------------------------------------- evaluation (retrieval-off heads)
        classes = np.flatnonzero(seen.numpy())
        Cpad = np.zeros_like(cat.S)
        Cpad[np.ix_(psi_idx, psi_idx)] = charge
        W = {"rf": cat.solve(classes, rf_idx), "rfw": wide.solve(classes), "cat_t": cat.solve(classes),
             "cat_tc": cat.solve(classes, extra=Cpad), "cat_s": stale.solve(classes),
             "psi_t": cat.solve(classes, psi_only_idx)}
        for k, TT in enumerate(tasks):
            psi_v = psi_of(ema, TT["Xv"], s_psi)
            Zc = np.concatenate([RFva[k][:, :D_base], psi_v], 1)
            sc = {"rf": scores(W["rf"], RFva[k][:, :D_base]), "rfw": scores(W["rfw"], RFva[k]),
                  "cat_t": scores(W["cat_t"], Zc), "cat_tc": scores(W["cat_tc"], Zc), "cat_s": scores(W["cat_s"], Zc),
                  "psi_t": scores(W["psi_t"], psi_v)}
            zn = L.predict(ema, TT["Xv"])[0].masked_fill(~seen, -1e9).numpy()
            sc["net"] = zn[:, classes]
            y = TT["y_val"]
            tcls = np.array(TT["classes"])
            tm = np.isin(classes, tcls)
            for h in heads:
                A[h][t, k] = float((classes[sc[h].argmax(1)] == y).mean())
                Atil[h][t, k] = float((classes[tm][sc[h][:, tm].argmax(1)] == y).mean()) if tm.any() else 0.0
        print(f"[{kind} s{seed}] task {t} " + " ".join(f"{h}={A[h][t, :t + 1].mean():.3f}" for h in heads)
              + f" cpu={time.process_time() - t0:.0f}s", flush=True)

    out = {"kind": kind, "seed": seed, "cfg": cfg, "A": {h: A[h].tolist() for h in heads},
           "A_til": {h: Atil[h].tolist() for h in heads}, "transport": transport_log, "D_base": D_base,
           "D_wide": D_wide, "d_psi": d_psi, "net_params": L.n_params(net),
           "bytes": bytes_of(D_base, d_psi, n_out, L.n_params(net), 2, cfg["M"], 3072 if kind == "cifar" else 784)}
    out["bytes"]["rfw_head"] = (D_wide + 1) ** 2 * 4 + (D_wide + 1) * n_out * 4
    # ---------------------------------------------------------------- diagnostic ORACLE (needs the whole archive):
    # exact ridge over [phi_rf || psi_final] recomputed on ALL trained data with the FINAL features. It separates
    # representation forgetting (oracle low) from transport error (oracle high, cat_t low). Not a deployable arm.
    orc = Ridge(D_base + d_psi, n_out)
    for k in range(n_train):
        orc.add(np.concatenate([RFtr[k][:, :D_base], psi_of(ema, tasks[k]["X"], s_psi)], 1), tasks[k]["y_train"])
    classes = np.flatnonzero(seen_mask(kind, tasks, n_train - 1, n_out).numpy())
    Wo, Wpo = orc.solve(classes), orc.solve(classes, psi_only_idx)
    oc, op = [], []
    for k in range(n_train):
        pv = psi_of(ema, tasks[k]["Xv"], s_psi)
        oc.append(float((classes[scores(Wo, np.concatenate([RFva[k][:, :D_base], pv], 1)).argmax(1)] == tasks[k]["y_val"]).mean()))
        op.append(float((classes[scores(Wpo, pv).argmax(1)] == tasks[k]["y_val"]).mean()))
    out["oracle_archive"] = {"cat": oc, "psi": op}
    os.makedirs(os.path.join(HERE, "scratch", "e3_models"), exist_ok=True)
    torch.save(ema.state_dict(), os.path.join(HERE, "scratch", "e3_models", f"{kind}_ema_s{seed}.pt"))
    # ---------------------------------------------------------------- retrieval-on (store) at the final row
    sz = store.size()
    rf_store = feats(fn, store.x[:sz])
    ys = store.y[:sz]
    psi_store = psi_of(ema, store.x[:sz], s_psi)
    spaces = {"psi": (psi_store, lambda k: psi_of(ema, tasks[k]["Xv"], s_psi)),
              "rf": (rf_store[:, :D_base], lambda k: RFva[k][:, :D_base]),
              "cat": (np.concatenate([rf_store[:, :D_base], psi_store], 1),
                      lambda k: np.concatenate([RFva[k][:, :D_base], psi_of(ema, tasks[k]["Xv"], s_psi)], 1))}
    seen = seen_mask(kind, tasks, n_train - 1, n_out)
    ret = {}
    for name, (Fs, fq) in spaces.items():
        Fs_t = torch.from_numpy(Fs)
        kn, nc = [], []
        for k in range(n_train):
            Fq = torch.from_numpy(fq(k))
            kn.append(L.acc(L.knn_predict(Fs_t, ys, Fq, 5, n_out, seen), tasks[k]["Yv"]))
            nc.append(L.acc(L.ncm_predict(Fs_t, ys, Fq, n_out), tasks[k]["Yv"]))
        ret[name] = {"knn5": float(np.mean(kn)), "ncm": float(np.mean(nc))}
    out["retrieval_on"] = ret
    # ---------------------------------------------------------------- novel-class probe / unseen rotations
    if kind == "cifar":
        out["novel"] = novel_probe(tasks, n_train, {
            "rf": lambda X: feats(fn, X)[:, :D_base], "rfw": lambda X: feats(fn, X),
            "psi": lambda X: psi_of(ema, X, s_psi),
            "cat": lambda X: np.concatenate([feats(fn, X)[:, :D_base], psi_of(ema, X, s_psi)], 1)})
    else:
        out["angles"] = angle_grid(tasks, n_train, seed, fn, ema, s_psi, D_base, W, rot=rotate_fn(kind))
    out["cpu_s"] = time.process_time() - t0
    return out


def novel_probe(tasks, n_train, spaces, shots=(5, 50)):
    nov = tasks[n_train:]
    Xq = torch.cat([T["Xv"] for T in nov])
    yq = np.concatenate([T["y_val"] for T in nov])
    sup = {}
    for k in shots:
        xs, ys = [], []
        for T in nov:
            for c in T["classes"]:
                i = torch.nonzero(T["Y"] == c).flatten()[:k]
                xs.append(T["X"][i])
                ys.append(T["Y"][i])
        sup[k] = (torch.cat(xs), torch.cat(ys).numpy())
    res = {}
    for name, f in spaces.items():
        Fq = f(Xq)
        r = {}
        for k in shots:
            Fs = f(sup[k][0])
            ys = sup[k][1]
            r[f"ncm_{k}"] = L.acc(L.ncm_predict(torch.from_numpy(Fs), torch.from_numpy(ys), torch.from_numpy(Fq), 100),
                                  torch.from_numpy(yq))
            if k == max(shots):
                cls = np.unique(ys)
                U = Ridge.aug(Fs)
                S = U.T @ U
                Y = (ys[:, None] == cls[None]).astype(np.float64)
                lam = PROBE_SHRINK * np.trace(S) / S.shape[0]
                Pm = np.eye(S.shape[0])
                Pm[0, 0] = 1e-8
                Wp = np.linalg.solve(S + lam * Pm, U.T @ Y)
                r[f"ridge_{k}"] = float((cls[(Ridge.aug(Fq) @ Wp).argmax(1)] == yq).mean())
        res[name] = r
    return res


def angle_grid(tasks, n_train, seed, fn, ema, s_psi, D_base, W, n_img=500, rot=None):
    from dni.lab.data import load
    d = load("mnist")
    sel = np.random.default_rng([seed, 31]).permutation(len(d["y_val"]))[:n_img]
    xv, yv = d["x_val"][sel], d["y_val"][sel]
    trained = np.array([T["transform"][1] for T in tasks[:n_train]])
    classes = np.arange(10)
    rows = []
    for a in range(0, 360, 10):
        X = L.to_tensor((rot or L._rotate)(xv, float(a)), "mnist")
        rf = feats(fn, X)
        psi = psi_of(ema, X, s_psi)
        Zc = np.concatenate([rf[:, :D_base], psi], 1)
        sc = {"rf": scores(W["rf"], rf[:, :D_base]), "rfw": scores(W["rfw"], rf), "cat_t": scores(W["cat_t"], Zc),
              "psi_t": scores(W["psi_t"], psi), "net": L.predict(ema, X)[0].numpy()}
        dist = float(np.min(np.abs((trained - a + 180) % 360 - 180)))
        rows.append({"angle": a, "dist": dist, **{h: float((classes[s.argmax(1)] == yv).mean()) for h, s in sc.items()}})
    summ = {}
    for h in ("rf", "rfw", "cat_t", "psi_t", "net"):
        summ[h] = {"unseen": float(np.mean([r[h] for r in rows if r["dist"] >= 5])),
                   "far": float(np.mean([r[h] for r in rows if r["dist"] >= 15]))}
    return {"grid": rows, "summary": summ}


def joint_run(kind, seed):
    """Same network, optimiser and number of SGD steps / images, trained jointly on all trained tasks (one cosine
    schedule); stable EMA as in the continual run. Reports both heads and exact ridge over [phi_rf || psi_joint]."""
    cfg = CFG[kind]
    t0 = time.process_time()
    tasks, n_train, n_out = load_stream(kind, seed)
    X = torch.cat([tasks[t]["X"] for t in range(n_train)])
    Y = torch.cat([tasks[t]["Y"] for t in range(n_train)])
    seen = seen_mask(kind, tasks, n_train - 1, n_out)
    spt = cfg["epochs"] * math.ceil(len(tasks[0]["Y"]) / cfg["bs"])
    total = spt * n_train
    a_s = 1 - 1 / (cfg["tau_s"] * spt)
    torch.manual_seed(seed * 1000 + 3)
    gen = torch.Generator().manual_seed(seed * 1000 + 5)
    net = L.Net(kind, n_out)
    ema = copy.deepcopy(net)
    opt = make_opt(net, cfg)
    bs = cfg["bs"] + cfg["mbs"]
    for s in range(total):
        idx = torch.randint(0, len(Y), (bs,), generator=gen)
        xb = L.augment(X[idx], gen) if kind == "cifar" else X[idx]
        set_lr(opt, cfg, s, total)
        loss = F.cross_entropy(net(xb).masked_fill(~seen, -1e9), Y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        L.ema_update(ema, net, a_s)
    print(f"[{kind} s{seed}] joint trained cpu={time.process_time() - t0:.0f}s", flush=True)
    classes = np.flatnonzero(seen.numpy())
    out = {"kind": kind, "seed": seed, "cfg": cfg, "steps": total}
    for name, m in (("net", net), ("ema", ema)):
        accs = []
        for k in range(n_train):
            z = L.predict(m, tasks[k]["Xv"])[0].numpy()[:, classes]
            accs.append(float((classes[z.argmax(1)] == tasks[k]["y_val"]).mean()))
        out[f"head_{name}"] = accs
    fn = families(kind, seed, tasks, cfg["n_base"])
    s_psi = float(np.sqrt((psi_of(ema, tasks[0]["X"][:2000]) ** 2).mean())) + 1e-8
    D_base = 256 * cfg["n_base"]
    R = Ridge(D_base + ema.feat_dim, n_out)
    for k in range(n_train):
        R.add(np.concatenate([feats(fn, tasks[k]["X"]), psi_of(ema, tasks[k]["X"], s_psi)], 1), tasks[k]["y_train"])
    W = R.solve(classes)
    Wpsi = R.solve(classes, np.concatenate([[0], np.arange(1 + D_base, 1 + D_base + ema.feat_dim)]))
    cat, psi_only = [], []
    for k in range(n_train):
        pv = psi_of(ema, tasks[k]["Xv"], s_psi)
        cat.append(float((classes[scores(W, np.concatenate([feats(fn, tasks[k]["Xv"]), pv], 1)).argmax(1)]
                          == tasks[k]["y_val"]).mean()))
        psi_only.append(float((classes[scores(Wpsi, pv).argmax(1)] == tasks[k]["y_val"]).mean()))
    out["cat_exact"] = cat
    out["psi_exact"] = psi_only
    if kind == "cifar":
        out["novel"] = novel_probe(tasks, n_train, {"psi": lambda Xx: psi_of(ema, Xx, s_psi)})
    out["cpu_s"] = time.process_time() - t0
    return out


def fresh_run(kind, seed):
    """A fresh network per task, trained on that task only with the continual learner's per-task budget (stream
    share: batch 32, same steps / schedule); within-task (task-IL) accuracy = the plasticity reference."""
    cfg = CFG[kind]
    t0 = time.process_time()
    tasks, n_train, n_out = load_stream(kind, seed)
    which = list(range(n_train)) if kind == "cifar" else list(range(0, n_train, 4))
    out = {"kind": kind, "seed": seed, "tasks": which, "til": {}}
    for t in which:
        T = tasks[t]
        seen = torch.zeros(n_out, dtype=torch.bool)
        seen[torch.tensor(T["classes"])] = True
        spt = cfg["epochs"] * math.ceil(len(T["Y"]) / cfg["bs"])
        torch.manual_seed(seed * 1000 + 100 + t)
        gen = torch.Generator().manual_seed(seed * 1000 + 200 + t)
        net = L.Net(kind, n_out)
        ema = copy.deepcopy(net)
        opt = make_opt(net, cfg)
        a_s = 1 - 1 / (cfg["tau_s"] * spt)
        for s in range(spt):
            idx = torch.randint(0, len(T["Y"]), (cfg["bs"],), generator=gen)
            xb = L.augment(T["X"][idx], gen) if kind == "cifar" else T["X"][idx]
            set_lr(opt, cfg, s, spt)
            loss = F.cross_entropy(net(xb).masked_fill(~seen, -1e9), T["Y"][idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            L.ema_update(ema, net, a_s)
        z = L.predict(ema, T["Xv"])[0].masked_fill(~seen, -1e9)
        out["til"][t] = L.acc(z.argmax(1), T["Yv"])
        print(f"[{kind} s{seed}] fresh task {t}: {out['til'][t]:.3f} cpu={time.process_time() - t0:.0f}s", flush=True)
    out["cpu_s"] = time.process_time() - t0
    return out


if __name__ == "__main__":
    kind, seed, part = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    if len(sys.argv) > 4 and sys.argv[4] == "smoke":
        SMOKE = True
        for c in CFG.values():
            c["epochs"] = 1
        OUT = os.path.join(HERE, "scratch", "e3_smoke")
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"{kind}_{part}_s{seed}.json")
    o = {"main": main_run, "joint": joint_run, "fresh": fresh_run}[part](kind, seed)
    json.dump(o, open(p, "w"))
    print("wrote", p, f"cpu={o['cpu_s']:.0f}s", flush=True)
