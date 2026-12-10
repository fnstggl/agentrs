"""Team E (complementary learning systems) discovery lab: fast store + slow consolidated learner vs retrieval.

Question (RQ-D / H-D1): does a slow learner consolidated from a fast episodic store generalise to inputs the store does
NOT contain better than retrieval over the same store?

Streams (dev / validation data only, from dni/lab/streams.py):
  cifar : split_cifar100(seed, n_tasks=10); tasks 0..7 are trained (class-incremental, one head over all classes,
          prediction restricted to classes seen so far, no task id); tasks 8, 9 (20 classes) are NEVER trained and serve
          as novel-class probes (few-shot nearest-class-mean in the learner's feature space).
  mnist : mnist_shift(seed, 20, 'rot', 1000, 200) domain-incremental rotations; final evaluation also on a 36-angle
          grid of validation images (angles not in the stream = unseen transforms).

Learners (all with the same network, optimiser and stream; M = store size in items, reservoir sampling):
  ft      fine-tune, no store
  er      experience replay: CE on stream batch + store batch
  derpp   DER++: CE(stream) + alpha*MSE(store logits at insertion) + beta*CE(store labels) (one store batch)
  clser   CLS-ER: working model + plastic / stable EMA models, consistency MSE on store batch to the EMA model that is
          more confident on the true class; inference with the stable model
  sacls   PROPOSAL E1 (stream-anchored CLS): clser + the stable model's old-class logits distilled on the incoming
          stream inputs (every new input becomes a probe of the old function) [+ optional mixup probes]
  joint   all training data of the trained tasks, shuffled (reference)
  gdumb   a fresh network trained only on the final store (the strongest store-only learner)
Retrieval-only comparators over the same final store: kNN (k=1, 5) and nearest-class-mean (NCM) in raw pixel space
and in a random-init network's feature space. Retrieval-enabled inference of each learner: kNN / NCM over the store in
its own penultimate features. Retrieval-disabled inference: the parametric head only.

Threads: callers must set OMP/MKL/OPENBLAS/NUMEXPR=1 and run under taskset on the team's CPUs.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from dni.lab.streams import split_cifar100, mnist_shift, _rotate  # noqa: E402

torch.set_num_threads(1)
CIL = ("cifar", "clip")          # class-incremental streams (one head, prediction restricted to seen classes)
CIFAR_MEAN = np.array([0.507, 0.487, 0.441], np.float32)
CIFAR_STD = np.array([0.267, 0.256, 0.276], np.float32)


# ----------------------------------------------------------------------------------------------------------- data
def to_tensor(x: np.ndarray, kind: str) -> torch.Tensor:
    if kind == "cifar":
        t = x.reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
        t = (t - CIFAR_MEAN[None, :, None, None]) / CIFAR_STD[None, :, None, None]
    else:
        t = (x.reshape(-1, 1, 28, 28).astype(np.float32) / 255.0 - 0.1307) / 0.3081
    return torch.from_numpy(np.ascontiguousarray(t))


def augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Random crop (pad 4) + horizontal flip, vectorised (CIFAR only)."""
    B, C, H, W = x.shape
    xp = F.pad(x, (4, 4, 4, 4))
    dy = torch.randint(0, 9, (B,), generator=gen)
    dx = torch.randint(0, 9, (B,), generator=gen)
    ar = torch.arange(H)
    iy = (dy[:, None] + ar)[:, None, :, None].expand(B, C, H, W + 8)
    xr = xp.gather(2, iy)
    ix = (dx[:, None] + torch.arange(W))[:, None, None, :].expand(B, C, H, W)
    out = xr.gather(3, ix)
    flip = torch.rand(B, generator=gen) < 0.5
    return torch.where(flip[:, None, None, None], out.flip(3), out)


# ---------------------------------------------------------------------------------------------------------- model
class Net(nn.Module):
    def __init__(self, kind: str, n_out: int):
        super().__init__()
        if kind == "clip":      # slow learner on frozen CLIP ViT-B/32 features (512-d): a 2-hidden-layer MLP
            self.body = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU())
            self.head = nn.Linear(256, n_out)
            self.feat_dim = 256
            return
        if kind == "cifar":
            ch, inch, hw, fc = (32, 64, 128), 3, 32, 256
        else:
            ch, inch, hw, fc = (32, 64), 1, 28, 128
        L, i = [], inch
        for o in ch:
            L += [nn.Conv2d(i, o, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]
            i = o
        s = hw // (2 ** len(ch))
        self.body = nn.Sequential(*L, nn.Flatten(), nn.Linear(i * s * s, fc), nn.ReLU())
        self.head = nn.Linear(fc, n_out)
        self.feat_dim = fc

    def forward(self, x, feats: bool = False):
        h = self.body(x)
        z = self.head(h)
        return (z, h) if feats else z


def n_params(m: nn.Module) -> int:
    return int(sum(p.numel() for p in m.parameters()))


@torch.no_grad()
def predict(model: nn.Module, X: torch.Tensor, bs: int = 500):
    model.eval()
    Z, H = [], []
    for i in range(0, len(X), bs):
        z, h = model(X[i:i + bs], feats=True)
        Z.append(z)
        H.append(h)
    model.train()
    return torch.cat(Z), torch.cat(H)


@torch.no_grad()
def ema_update(ema: nn.Module, src: nn.Module, a: float):
    for pe, ps in zip(ema.parameters(), src.parameters()):
        pe.mul_(a).add_(ps, alpha=1 - a)


# ---------------------------------------------------------------------------------------------------------- store
class Reservoir:
    """Reservoir-sampled episodic store of (x, y, logits-at-insertion). Same contents for every learner given the
    same stream and seed (insertion decisions use a dedicated generator, independent of the learner)."""

    def __init__(self, M: int, x_shape, n_out: int, seed: int):
        self.M, self.n = M, 0
        self.x = torch.zeros((M,) + tuple(x_shape))
        self.y = torch.zeros(M, dtype=torch.long)
        self.z = torch.zeros(M, n_out)
        self.ver = torch.zeros(M, dtype=torch.long)      # write counter per slot (detects eviction)
        self.rng = np.random.default_rng([seed, 99])

    def add(self, xb, yb, zb):
        for i in range(len(yb)):
            if self.n < self.M:
                j = self.n
            else:
                j = int(self.rng.integers(0, self.n + 1))
                j = j if j < self.M else -1
            self.n += 1
            if j >= 0:
                self.x[j], self.y[j], self.z[j] = xb[i], yb[i], zb[i]
                self.ver[j] += 1

    def size(self):
        return min(self.n, self.M)

    def sample(self, k, gen):
        idx = torch.randint(0, self.size(), (k,), generator=gen)
        return self.x[idx], self.y[idx], self.z[idx]


# -------------------------------------------------------------------------------------------------- retrieval / probes
def _norm(a: torch.Tensor) -> torch.Tensor:
    return a / (a.norm(dim=1, keepdim=True) + 1e-8)


def knn_predict(Fs, ys, Fq, k: int, n_cls: int, allowed=None):
    """Cosine kNN with similarity-weighted votes. Returns predicted labels."""
    S = _norm(Fq) @ _norm(Fs).T
    k = min(k, S.shape[1])
    v, i = S.topk(k, dim=1)
    votes = torch.zeros(len(Fq), n_cls)
    votes.scatter_add_(1, ys[i], torch.ones_like(v) + 1e-3 * v)  # majority, ties broken by similarity
    if allowed is not None:
        votes[:, ~allowed] = -1
    return votes.argmax(1)


def ncm_predict(Fs, ys, Fq, n_cls: int):
    """Cosine nearest-class-mean over the classes present in the store."""
    Fs = _norm(Fs)
    cls = torch.unique(ys)
    mu = torch.stack([Fs[ys == c].mean(0) for c in cls])
    S = _norm(Fq) @ _norm(mu).T
    return cls[S.argmax(1)]


def acc(pred, y) -> float:
    return float((pred == y).float().mean())


# ----------------------------------------------------------------------------------------------------------- stream
def clip_stream(seed: int):
    """split_cifar100(seed, 10) with each image replaced by its frozen CLIP ViT-B/32 embedding (R8's cache, official
    TRAIN rows only; the test rows are never read). Rows are mapped through the same fixed validation hold-out as
    dni/lab/data.py and the same task / permutation logic as split_cifar100; labels are cross-checked."""
    from dni.lab.data import _cifar100_arrays
    a = _cifar100_arrays()
    y = a["y_train"]
    perm = np.random.default_rng(20261210).permutation(len(y))
    val = np.zeros(len(y), bool)
    for c in range(100):
        idx = perm[y[perm] == c]
        val[idx[-50:]] = True
    f = np.load(os.path.join(ROOT, "data", "clip_vitb32_cifar100.npz"))["f_train"]
    f = f / np.linalg.norm(f, axis=1, keepdims=True) * np.sqrt(f.shape[1])
    Ftr, Fva, ytr_all, yva_all = f[~val], f[val], y[~val], y[val]
    ref = split_cifar100(seed, n_tasks=10)
    order = np.random.default_rng([seed, 13]).permutation(100)
    tasks = []
    for t in range(10):
        cls = order[t * 10:(t + 1) * 10]
        mtr, mva = np.isin(ytr_all, cls), np.isin(yva_all, cls)
        xtr, ytr = Ftr[mtr], ytr_all[mtr]
        p = np.random.default_rng([seed, 17, t]).permutation(len(ytr))
        assert (ytr[p] == ref[t]["y_train"]).all() and (yva_all[mva] == ref[t]["y_val"]).all()
        tasks.append({"id": t, "classes": cls.tolist(), "transform": None, "X": torch.from_numpy(xtr[p].astype(np.float32)),
                      "Y": torch.from_numpy(ytr[p]), "Xv": torch.from_numpy(Fva[mva].astype(np.float32)),
                      "Yv": torch.from_numpy(yva_all[mva])})
    return tasks, 8, 100


def load_stream(kind: str, seed: int):
    if kind == "clip":
        return clip_stream(seed)
    if kind == "cifar":
        tasks = split_cifar100(seed, n_tasks=10)
        n_train_tasks, n_out = 8, 100
    elif kind == "mnists":   # anti-aliased rotations (Team H control for the nearest-neighbour angle fingerprint)
        tasks = mnist_shift(seed, n_tasks=20, kind="rot", per_task=1000, val_per_task=200, rot_mode="smooth")
        for t in tasks:
            t["rot_mode"] = "smooth"
        n_train_tasks, n_out = 20, 10
    else:
        tasks = mnist_shift(seed, n_tasks=20, kind="rot", per_task=1000, val_per_task=200)
        n_train_tasks, n_out = 20, 10
    for t in tasks:
        t["X"] = to_tensor(t["x_train"], kind)
        t["Y"] = torch.from_numpy(t["y_train"])
        t["Xv"] = to_tensor(t["x_val"], kind)
        t["Yv"] = torch.from_numpy(t["y_val"])
    return tasks, n_train_tasks, n_out


# ------------------------------------------------------------------------------------------------------------ train
DEFAULTS = dict(n_train=0, ins1=0, epochs=3, bs=32, mbs=32, lr=0.05, mom=0.0, derpp_alpha=0.3, derpp_beta=0.5, clser_lam=0.15,
                tau_p=0.25, tau_s=0.6, sa_lam=0.15, sa_feat=0.0, mix_lam=0.0)


def run_stream(kind: str, method: str, M: int, seed: int, tasks, n_train: int, n_out: int, cfg: dict,
               log=print) -> dict:
    """Train `method` on tasks[0:n_train]; return per-row evaluations and the final models / store."""
    torch.manual_seed(seed * 1000 + 7)
    gen = torch.Generator().manual_seed(seed * 1000 + 11)
    pgen = torch.Generator().manual_seed(seed * 1000 + 13)   # stream order only: identical for every learner
    net = Net(kind, n_out)
    opt = torch.optim.SGD(net.parameters(), lr=cfg["lr"], momentum=cfg["mom"])
    x_shape = tuple(tasks[0]["X"].shape[1:])
    store = Reservoir(M, x_shape, n_out, seed) if M > 0 else None
    aug = (kind == "cifar")
    ema_p = ema_s = None
    if method in ("clser", "sacls", "erema"):
        ema_p, ema_s = copy.deepcopy(net), copy.deepcopy(net)
    seen = torch.zeros(n_out, dtype=torch.bool)
    rows = []
    protos, anchors, scat = {}, {}, {}
    t0 = time.time()
    steps = 0
    for t in range(n_train):
        T = tasks[t]
        old_seen = seen.clone()
        if kind in CIL:
            seen[torch.tensor(T["classes"])] = True
        else:
            seen[:] = True
        if kind in CIL:
            old_only = old_seen.clone()
            old_only[torch.tensor(T["classes"])] = False
            old_idx = torch.nonzero(old_only).flatten()
        else:
            old_idx = torch.zeros(0, dtype=torch.long)
        X, Y = T["X"], T["Y"]
        n = len(Y)
        spt = cfg["epochs"] * math.ceil(n / cfg["bs"])
        a_p = 1 - 1 / max(2.0, cfg["tau_p"] * spt)
        a_s = 1 - 1 / max(2.0, cfg["tau_s"] * spt)
        for ep in range(cfg["epochs"]):
            perm = torch.randperm(n, generator=pgen)
            for b in range(0, n, cfg["bs"]):
                idx = perm[b:b + cfg["bs"]]
                xb, yb = X[idx], Y[idx]
                xb_in = augment(xb, gen) if aug else xb
                have_mem = store is not None and store.size() > 0 and method != "ft"
                loss = 0.0
                if have_mem:
                    xm, ym, zm = store.sample(cfg["mbs"], gen)
                    xm_in = augment(xm, gen) if aug else xm
                if method in ("ft",) or not have_mem:
                    z = net(xb_in)
                    loss = F.cross_entropy(z.masked_fill(~seen, -1e9), yb)
                    zb_store = z.detach()
                elif method in ("er", "erema"):
                    z = net(torch.cat([xb_in, xm_in]))
                    loss = F.cross_entropy(z.masked_fill(~seen, -1e9), torch.cat([yb, ym]))
                    zb_store = z[:len(yb)].detach()
                elif method == "derpp":
                    z = net(torch.cat([xb_in, xm_in]))
                    zb, zmm = z[:len(yb)], z[len(yb):]
                    loss = (F.cross_entropy(zb.masked_fill(~seen, -1e9), yb)
                            + cfg["derpp_alpha"] * F.mse_loss(zmm, zm)
                            + cfg["derpp_beta"] * F.cross_entropy(zmm.masked_fill(~seen, -1e9), ym))
                    zb_store = zb.detach()
                elif method in ("clser", "sacls"):
                    xin = torch.cat([xb_in, xm_in])
                    z, h = net(xin, feats=True)
                    zb, zmm = z[:len(yb)], z[len(yb):]
                    yall = torch.cat([yb, ym])
                    loss = F.cross_entropy(z.masked_fill(~seen, -1e9), yall)
                    with torch.no_grad():
                        zs_all, hs_all = ema_s(xin, feats=True)
                        zp_m = ema_p(xm_in)
                        zs_m = zs_all[len(yb):]
                        ps = F.softmax(zs_m.masked_fill(~seen, -1e9), 1).gather(1, ym[:, None]).squeeze(1)
                        pp = F.softmax(zp_m.masked_fill(~seen, -1e9), 1).gather(1, ym[:, None]).squeeze(1)
                        target = torch.where((pp > ps)[:, None], zp_m, zs_m)
                    loss = loss + cfg["clser_lam"] * F.mse_loss(zmm, target)
                    if method == "sacls" and len(old_idx) > 0:
                        # stream anchoring: the stable model's OLD-class logits on the incoming (new-class) inputs
                        loss = loss + cfg["sa_lam"] * F.mse_loss(zb[:, old_idx], zs_all[:len(yb)][:, old_idx])
                        if cfg["sa_feat"] > 0:
                            loss = loss + cfg["sa_feat"] * F.mse_loss(h[:len(yb)], hs_all[:len(yb)])
                    if method == "sacls" and cfg["mix_lam"] > 0:
                        lam = torch.rand(len(yb), 1, 1, 1, generator=gen)
                        k = min(len(yb), len(ym))
                        xmix = lam[:k] * xb_in[:k] + (1 - lam[:k]) * xm_in[:k]
                        with torch.no_grad():
                            zt = ema_s(xmix)
                        loss = loss + cfg["mix_lam"] * F.mse_loss(net(xmix).masked_fill(~seen, 0.0),
                                                                  zt.masked_fill(~seen, 0.0))
                    zb_store = zb.detach()
                else:
                    raise ValueError(method)
                opt.zero_grad()
                loss.backward()
                opt.step()
                steps += 1
                if ema_s is not None:
                    ema_update(ema_p, net, a_p)
                    ema_update(ema_s, net, a_s)
                if store is not None and (ep == 0 or not cfg.get("ins1")):
                    store.add(xb, yb, zb_store)
        infer = ema_s if ema_s is not None else net
        rows.append(eval_row(kind, infer, tasks, seen, n_out))
        if kind in CIL:
            # "stale prototype" fast memory: class means of ALL of task t's training images, computed once in the
            # features of the model at the end of task t and never refreshed (80 x 256 floats, no exemplars).
            _, Htr = predict(infer, X)
            Htr = _norm(Htr)
            for c in T["classes"]:
                protos[c] = Htr[Y == c].mean(0)
                d_ = Htr[Y == c] - protos[c]
                scat["S"] = scat.get("S", 0) + d_.T.double() @ d_.double()
                scat["n"] = scat.get("n", 0) + len(d_)
            cls = torch.tensor(sorted(protos))
            P = _norm(torch.stack([protos[int(c)] for c in cls]))
            # PROPOSAL E2 (prototype transport by stored anchors): remember the features of this task's stored items
            # now; later, move each stale prototype by the mean drift of its class's still-stored anchors.
            Pc = P
            Mc = torch.stack([protos[int(c)] for c in cls])          # unnormalised stale means (for SLDA)
            if store is not None and store.size() > 0:
                sz = store.size()
                _, Hs = predict(infer, store.x[:sz])
                Hs = _norm(Hs)
                for c in T["classes"]:
                    sl = torch.nonzero(store.y[:sz] == c).flatten()
                    anchors[c] = (sl, store.ver[sl].clone(), Hs[sl].clone())
                corr = []
                for c in cls.tolist():
                    p = protos[c]
                    if c in anchors:
                        sl, v0, h0 = anchors[c]
                        ok = store.ver[sl] == v0
                        if ok.any():
                            p = p + (Hs[sl[ok]] - h0[ok]).mean(0)
                    corr.append(p)
                Mc = torch.stack(corr)
                Pc = _norm(Mc)
            # E2b: exact all-data LDA (class means + pooled within-class scatter accumulated at acquisition, in the
            # features of that time) on the current features, with stale and with anchor-transported means
            Sg = scat["S"] / scat["n"]
            Sg = Sg + 0.1 * torch.trace(Sg) / Sg.shape[0] * torch.eye(Sg.shape[0], dtype=Sg.dtype)
            Ms = torch.stack([protos[int(c)] for c in cls]).double()
            Ws, Wt = torch.linalg.solve(Sg, Ms.T), torch.linalg.solve(Sg, Mc.double().T)
            bs_, bt_ = -0.5 * (Ms * Ws.T).sum(1), -0.5 * (Mc.double() * Wt.T).sum(1)
            sp, spc, ls, lt = [], [], [], []
            for TT in tasks:
                _, Hq = predict(infer, TT["Xv"])
                Hq = _norm(Hq)
                sp.append(acc(cls[(Hq @ P.T).argmax(1)], TT["Yv"]))
                spc.append(acc(cls[(Hq @ Pc.T).argmax(1)], TT["Yv"]))
                ls.append(acc(cls[(Hq.double() @ Ws + bs_).argmax(1)], TT["Yv"]))
                lt.append(acc(cls[(Hq.double() @ Wt + bt_).argmax(1)], TT["Yv"]))
            rows[-1]["stale_proto"] = sp
            rows[-1]["transported_proto"] = spc
            rows[-1]["slda_stale"] = ls
            rows[-1]["slda_transported"] = lt
        if ema_s is not None:
            rows[-1]["working"] = eval_row(kind, net, tasks, seen, n_out)["acc"]
        log(f"[{method} M={M} s={seed}] task {t} done {time.time() - t0:.0f}s "
            f"acc_seen={np.nanmean([a for a in rows[-1]['acc'][:t + 1]]):.3f}")
    infer = ema_s if ema_s is not None else net
    return {"rows": rows, "model": infer, "store": store, "seen": seen, "steps": steps,
            "train_s": time.time() - t0, "params": n_params(net),
            "n_models": 3 if ema_s is not None else 1}


def eval_row(kind, model, tasks, seen, n_out):
    """Class-IL (cifar) / domain-IL (mnist) accuracy on every task's validation set; plus task-IL (within-task) acc."""
    accs, til = [], []
    for T in tasks:
        Z, _ = predict(model, T["Xv"])
        accs.append(acc(Z.masked_fill(~seen, -1e9).argmax(1), T["Yv"]))
        if kind in CIL:
            m = torch.zeros(n_out, dtype=torch.bool)
            m[torch.tensor(T["classes"])] = True
            til.append(acc(Z.masked_fill(~m, -1e9).argmax(1), T["Yv"]))
    return {"acc": accs, "til": til}


def train_offline(kind, X, Y, n_out, seed, cfg, steps: int, seen, eval_fn=None, eval_every=None, log=print):
    """Fresh network trained on a fixed set (joint / GDumb / fresh-per-task)."""
    torch.manual_seed(seed * 1000 + 3)
    gen = torch.Generator().manual_seed(seed * 1000 + 5)
    net = Net(kind, n_out)
    opt = torch.optim.SGD(net.parameters(), lr=cfg["lr"], momentum=cfg["mom"])
    bs = cfg["bs"] + cfg["mbs"]
    hist = []
    for s in range(steps):
        idx = torch.randint(0, len(Y), (bs,), generator=gen)
        xb = augment(X[idx], gen) if kind == "cifar" else X[idx]
        loss = F.cross_entropy(net(xb).masked_fill(~seen, -1e9), Y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if eval_fn is not None and eval_every and ((s + 1) % eval_every == 0 or s + 1 == steps):
            hist.append((s + 1, eval_fn(net)))
    return net, hist


# ---------------------------------------------------------------------------------------------------- final analysis
def retrieval_eval(kind, tasks, n_train, store_x, store_y, seen, n_out, feat_fn=None):
    """kNN (k=1,5) and NCM over the store, per trained task, in raw space or the space given by feat_fn."""
    Fs = feat_fn(store_x) if feat_fn else store_x.flatten(1)
    allowed = seen
    res = {"knn1": [], "knn5": [], "ncm": []}
    for T in tasks[:n_train]:
        Fq = feat_fn(T["Xv"]) if feat_fn else T["Xv"].flatten(1)
        res["knn1"].append(acc(knn_predict(Fs, store_y, Fq, 1, n_out, allowed), T["Yv"]))
        res["knn5"].append(acc(knn_predict(Fs, store_y, Fq, 5, n_out, allowed), T["Yv"]))
        res["ncm"].append(acc(ncm_predict(Fs, store_y, Fq, n_out), T["Yv"]))
    return res


def novel_probe(tasks, n_train, feat_fn, shots=(5, 50)):
    """Few-shot NCM on the never-trained tasks' classes (cifar): support = first k train images per class, query =
    their validation images. Measures representation generalisation beyond trained classes."""
    out = {}
    nov = tasks[n_train:]
    if not nov:
        return out
    Xq = torch.cat([T["Xv"] for T in nov])
    Yq = torch.cat([T["Yv"] for T in nov])
    Fq = feat_fn(Xq)
    for k in shots:
        xs, ys = [], []
        for T in nov:
            for c in T["classes"]:
                i = torch.nonzero(T["Y"] == c).flatten()[:k]
                xs.append(T["X"][i])
                ys.append(T["Y"][i])
        Fs = feat_fn(torch.cat(xs))
        out[f"ncm_{k}shot"] = acc(ncm_predict(Fs, torch.cat(ys), Fq, 100), Yq)
    return out


def angle_grid(model_or_fn, tasks, n_train, seed, store=None, n_img=500, mode="param"):
    """MNIST: accuracy on n_img validation images rotated to 0,10,...,350 degrees, and each angle's distance to the
    nearest trained angle. mode: param | knn5 | ncm (store in feature space given by model_or_fn) | knn5raw | ncmraw."""
    from dni.lab.data import load
    d = load("mnist")
    sel = np.random.default_rng([seed, 31]).permutation(len(d["y_val"]))[:n_img]
    xv, yv = d["x_val"][sel], torch.from_numpy(d["y_val"][sel])
    trained = np.array([T["transform"][1] for T in tasks[:n_train]])
    from dni.lab.streams import _rotate_smooth
    rot = _rotate_smooth if tasks[0].get("rot_mode") == "smooth" else _rotate
    out = []
    fs_cache = None
    if mode != "param":                                   # store features computed once, not once per angle
        raw = mode.endswith("raw")
        fs_cache = store.x[:store.size()].flatten(1) if raw else model_or_fn(store.x[:store.size()])
    for a in range(0, 360, 10):
        X = to_tensor(rot(xv, float(a)), "mnist")
        dist = float(np.min(np.abs((trained - a + 180) % 360 - 180)))
        if mode == "param":
            Z, _ = predict(model_or_fn, X)
            p = Z.argmax(1)
        else:
            raw = mode.endswith("raw")
            fq = X.flatten(1) if raw else model_or_fn(X)
            fs = fs_cache
            ys = store.y[:store.size()]
            p = knn_predict(fs, ys, fq, 5, 10) if mode.startswith("knn5") else ncm_predict(fs, ys, fq, 10)
        out.append({"angle": a, "dist": dist, "acc": acc(p, yv)})
    return out


def feat_fn_of(model):
    def f(X):
        return predict(model, X)[1]
    return f


def analyse(kind, method, M, seed, tasks, n_train, n_out, res, cfg, log=print) -> dict:
    model, store, seen = res["model"], res["store"], res["seen"]
    out = {"kind": kind, "method": method, "M": M, "seed": seed, "cfg": cfg, "rows": res["rows"],
           "steps": res["steps"], "train_s": res["train_s"], "params": res["params"], "n_models": res["n_models"]}
    ff = feat_fn_of(model)
    if store is not None and store.size() > 0:
        sx, sy = store.x[:store.size()], store.y[:store.size()]
        out["store_classes"] = int(len(torch.unique(sy)))
        out["retrieval_enabled"] = retrieval_eval(kind, tasks, n_train, sx, sy, seen, n_out, ff)
        out["store_checksum"] = float(sx.sum()) + float(sy.sum())
    if kind in CIL:
        out["novel_probe"] = novel_probe(tasks, n_train, ff)
    else:
        out["angle_grid_param"] = angle_grid(model, tasks, n_train, seed)
        if store is not None and store.size() > 0:
            out["angle_grid_knn5feat"] = angle_grid(ff, tasks, n_train, seed, store, mode="knn5")
            out["angle_grid_ncmfeat"] = angle_grid(ff, tasks, n_train, seed, store, mode="ncm")
    return out


def run(kind, methods, Ms, seed, out_dir, cfg_over=None, do_store_only=True, gdumb_frac=1.0, log=print):
    cfg = dict(DEFAULTS)
    cfg.update(cfg_over or {})
    tasks, n_train, n_out = load_stream(kind, seed)
    if cfg.get("n_train"):          # smoke tests only
        n_train = int(cfg["n_train"])
    os.makedirs(out_dir, exist_ok=True)
    for M in Ms:
        for method in methods:
            tag = f"{kind}_{method}_M{M}_s{seed}" + (("_" + cfg_over.get("tag", "")) if cfg_over and
                                                       cfg_over.get("tag") else "")
            path = os.path.join(out_dir, tag + ".json")
            if os.path.exists(path):
                log(f"skip {tag} (exists)")
                continue
            t0 = time.process_time()
            if method == "joint":
                X = torch.cat([tasks[t]["X"] for t in range(n_train)])
                Y = torch.cat([tasks[t]["Y"] for t in range(n_train)])
                seen = torch.zeros(n_out, dtype=torch.bool)
                seen[torch.unique(Y)] = True
                steps = cfg["epochs"] * sum(math.ceil(len(tasks[t]["Y"]) / cfg["bs"]) for t in range(n_train))
                net, _ = train_offline(kind, X, Y, n_out, seed, cfg, steps, seen)
                res = {"rows": [eval_row(kind, net, tasks, seen, n_out)], "model": net, "store": None,
                       "seen": seen, "steps": steps, "train_s": 0, "params": n_params(net), "n_models": 1}
                o = analyse(kind, method, M, seed, tasks, n_train, n_out, res, cfg, log)
            elif method == "store":   # retrieval-only + GDumb on the item-identical final store
                o = run_store_only(kind, tasks, n_train, n_out, M, seed, cfg, cfg.get("gdumb_frac", gdumb_frac), log)
            elif method == "fresh":
                o = run_fresh(kind, tasks, n_train, n_out, seed, cfg, log)
            else:
                res = run_stream(kind, method, M, seed, tasks, n_train, n_out, cfg, log)
                o = analyse(kind, method, M, seed, tasks, n_train, n_out, res, cfg, log)
            o["cpu_s"] = time.process_time() - t0
            with open(path, "w") as f:
                json.dump(o, f)
            log(f"wrote {path} cpu={o['cpu_s']:.0f}s")


def final_store(kind, tasks, n_train, n_out, M, seed, cfg):
    """Rebuild exactly the store every stream learner ends with: same reservoir generator, same insertion order (the
    stream order comes from a dedicated generator shared by all learners), so the contents are item-identical."""
    gen = torch.Generator().manual_seed(seed * 1000 + 13)
    store = Reservoir(M, tuple(tasks[0]["X"].shape[1:]), n_out, seed)
    seen = torch.zeros(n_out, dtype=torch.bool)
    for t in range(n_train):
        T = tasks[t]
        if kind in CIL:
            seen[torch.tensor(T["classes"])] = True
        else:
            seen[:] = True
        n = len(T["Y"])
        for ep in range(cfg["epochs"]):
            perm = torch.randperm(n, generator=gen)
            for b in range(0, n, cfg["bs"]):
                idx = perm[b:b + cfg["bs"]]
                if ep == 0 or not cfg.get("ins1"):
                    store.add(T["X"][idx], T["Y"][idx], torch.zeros(len(idx), n_out))
    return store, seen


def exact_stats(tasks, n_train, shrink=0.1):
    """The lab's established frozen-feature comparator: exact cumulative sufficient statistics of ALL training data
    (no exemplars). stats_ncm = cosine nearest class mean; slda = LDA with the pooled within-class covariance
    (+ shrink * mean eigenvalue * I). Both are joint-equivalent, restart-safe streaming learners."""
    X = torch.cat([tasks[t]["X"] for t in range(n_train)]).double()
    Y = torch.cat([tasks[t]["Y"] for t in range(n_train)])
    cls = torch.unique(Y)
    mu = torch.stack([X[Y == c].mean(0) for c in cls])
    Xc = X - mu[torch.searchsorted(cls, Y)]
    S = Xc.T @ Xc / len(X)
    S = S + shrink * torch.trace(S) / S.shape[0] * torch.eye(S.shape[0], dtype=S.dtype)
    W = torch.linalg.solve(S, mu.T)                      # d x C
    b = -0.5 * (mu * W.T).sum(1)
    Pn = _norm(mu.float())
    out = {"stats_ncm": [], "slda": []}
    for T in tasks[:n_train]:
        Xq = T["Xv"]
        out["stats_ncm"].append(acc(cls[(_norm(Xq) @ Pn.T).argmax(1)], T["Yv"]))
        out["slda"].append(acc(cls[(Xq.double() @ W + b).argmax(1)], T["Yv"]))
    return out


def run_store_only(kind, tasks, n_train, n_out, M, seed, cfg, gdumb_frac, log):
    """Retrieval-only comparators and the GDumb store-only learner on the item-identical final store."""
    store, seen = final_store(kind, tasks, n_train, n_out, M, seed, cfg)
    sx, sy = store.x[:store.size()], store.y[:store.size()]
    o = {"kind": kind, "method": "store", "M": M, "seed": seed, "cfg": cfg, "store_classes": int(len(torch.unique(sy))),
         "store_checksum": float(sx.sum()) + float(sy.sum())}
    o["raw"] = retrieval_eval(kind, tasks, n_train, sx, sy, seen, n_out)
    torch.manual_seed(seed * 1000 + 999)
    rnet = Net(kind, n_out)
    o["randfeat"] = retrieval_eval(kind, tasks, n_train, sx, sy, seen, n_out, feat_fn_of(rnet))
    if kind == "clip":
        o["exact_stats"] = exact_stats(tasks, n_train)
    if kind in CIL:
        o["novel_probe_raw"] = novel_probe(tasks, n_train, lambda X: X.flatten(1))
        o["novel_probe_randfeat"] = novel_probe(tasks, n_train, feat_fn_of(rnet))
    else:
        o["angle_grid_knn5raw"] = angle_grid(None, tasks, n_train, seed, store, mode="knn5raw")
        o["angle_grid_ncmraw"] = angle_grid(None, tasks, n_train, seed, store, mode="ncmraw")
    # GDumb: fresh network on the store only; budget = the stream learners' step count (x gdumb_frac), with
    # checkpoints so the BEST (oracle, val-selected: favours the baseline) and the final are both reported
    steps = int(gdumb_frac * cfg["epochs"] * sum(math.ceil(len(tasks[t]["Y"]) / cfg["bs"]) for t in range(n_train)))

    def ev(net):
        return eval_row(kind, net, tasks, seen, n_out)["acc"][:n_train]
    net, hist = train_offline(kind, sx, sy, n_out, seed, cfg, steps, seen, ev, max(1, steps // 8), log)
    o["gdumb_hist"] = hist
    o["gdumb_final"] = hist[-1][1]
    o["gdumb_best"] = max(hist, key=lambda h: np.mean(h[1]))[1]
    o["gdumb_steps"] = steps
    if kind in CIL:
        o["novel_probe_gdumb"] = novel_probe(tasks, n_train, feat_fn_of(net))
    else:
        o["angle_grid_gdumb"] = angle_grid(net, tasks, n_train, seed)
    return o


def run_fresh(kind, tasks, n_train, n_out, seed, cfg, log, which=None):
    """Fresh learner per task (same per-task budget, own task data only) for forward transfer (within-task acc)."""
    which = which if which is not None else (list(range(n_train)) if kind in CIL else list(range(0, n_train, 4)))
    o = {"kind": kind, "method": "fresh", "seed": seed, "cfg": cfg, "tasks": which, "til": {}, "acc": {}}
    for t in which:
        T = tasks[t]
        seen = torch.zeros(n_out, dtype=torch.bool)
        if kind in CIL:
            seen[torch.tensor(T["classes"])] = True
        else:
            seen[:] = True
        steps = cfg["epochs"] * math.ceil(len(T["Y"]) / cfg["bs"])
        # fresh learner sees bs (not bs+mbs) per step like the stream learners' new-data share
        c2 = dict(cfg)
        c2["mbs"] = 0
        net, _ = train_offline(kind, T["X"], T["Y"], n_out, seed + 100 * t, c2, steps, seen)
        Z, _ = predict(net, T["Xv"])
        o["acc"][t] = acc(Z.masked_fill(~seen, -1e9).argmax(1), T["Yv"])
        log(f"[fresh s={seed}] task {t}: {o['acc'][t]:.3f}")
    return o


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["cifar", "mnist", "mnists", "clip"])
    ap.add_argument("--methods", default="er")
    ap.add_argument("--mem", default="720")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "res"))
    ap.add_argument("--cfg", default="{}", help="json overrides of DEFAULTS (+ optional 'tag')")
    ap.add_argument("--gdumb_frac", type=float, default=1.0)
    a = ap.parse_args()

    def log(s):
        print(time.strftime("%H:%M:%S"), s, flush=True)
    run(a.kind, a.methods.split(","), [int(m) for m in a.mem.split(",")], a.seed, a.out, json.loads(a.cfg),
        gdumb_frac=a.gdumb_frac, log=log)
