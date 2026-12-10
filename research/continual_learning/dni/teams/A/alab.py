"""Team A lab code: conformal region-gated developmental growth (CRG) + baselines on the shared DNI streams.

Discovery mode only: train / validation data from dni/lab/streams.py, never the official test sets.
Threads: one numerical thread per process (set below, before torch is imported).

Models (all single-sample inference; no task id at test unless the method is labelled ORACLE):
  ft        one MLP / CNN, sequential fine-tuning
  er        same + reservoir replay buffer (bytes-matched to CRG's non-parameter state unless told otherwise)
  er_large  wide static model with the same total parameters as CRG at the end of the stream, + the same replay
  knn       k-nearest-neighbour over the replay buffer (retrieval given the same memory)
  fresh     a new column per task trained on that task only (gives fresh[t]); as a system it needs the task id (ORACLE)
  pnn       progressive columns with lateral reads of ALL earlier columns; task id at test (ORACLE)
  crg       ours: columns read (never write) up to P parent columns; column t's output is mixed in by a gate that is
            exactly 0 on every earlier protected region R_j = {x : s_j(x) <= 1}; s_j is a PPCA Mahalanobis score
            normalised by a split-conformal quantile on held-out data of task j (PROPOSAL_A1.md).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import math
import time
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


# ----------------------------------------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------------------------------------
CIFAR_MEAN = np.array([0.507, 0.487, 0.441], np.float32)
CIFAR_STD = np.array([0.267, 0.256, 0.276], np.float32)


def to_tensor(x: np.ndarray, kind: str) -> torch.Tensor:
    x = torch.tensor(x, dtype=torch.float32) / 255.0
    if kind == "cifar":
        x = x.view(-1, 3, 32, 32)
        x = (x - torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1)) / torch.tensor(CIFAR_STD).view(1, 3, 1, 1)
    return x


def prep_tasks(tasks: list, kind: str, calib_frac: float = 0.2) -> list:
    out = []
    for t in tasks:
        xtr = to_tensor(t["x_train"], kind)
        ytr = torch.tensor(t["y_train"], dtype=torch.long)
        n_cal = int(round(calib_frac * len(ytr)))
        out.append({"id": t["id"], "classes": list(t["classes"]), "transform": t.get("transform"),
                    "x": xtr, "y": ytr, "x_fit": xtr[n_cal:], "y_fit": ytr[n_cal:], "x_cal": xtr[:n_cal],
                    "y_cal": ytr[:n_cal], "x_val": to_tensor(t["x_val"], kind),
                    "y_val": torch.tensor(t["y_val"], dtype=torch.long),
                    "x_raw": t["x_train"], "y_raw": t["y_train"]})
    return out


# ----------------------------------------------------------------------------------------------------------------
# networks
# ----------------------------------------------------------------------------------------------------------------
class MLPColumn(nn.Module):
    """h1 = relu(W1 x); h2 = relu(W2 h1 + U [h1 of parents]); z = W3 h2. Parents are read, never written."""

    def __init__(self, din: int, h: int, nout: int, n_par: int = 0):
        super().__init__()
        self.l1 = nn.Linear(din, h)
        self.l2 = nn.Linear(h, h)
        self.lat = nn.Linear(n_par * h, h, bias=False) if n_par else None
        if self.lat is not None:
            nn.init.zeros_(self.lat.weight)  # function-preserving start: laterals contribute 0 at birth
        self.out = nn.Linear(h, nout)

    def h1(self, x):
        return F.relu(self.l1(x.flatten(1)))

    def head(self, h1, par_h1: list):
        a = self.l2(h1)
        if self.lat is not None:
            a = a + self.lat(torch.cat(par_h1, 1))
        return self.out(F.relu(a))


class CNNColumn(nn.Module):
    """Small CNN column. h1 = conv block 1 (16x16 map); the rest reads h1 and parents' h1 (1x1 lateral conv)."""

    def __init__(self, c: int, nout: int, n_par: int = 0):
        super().__init__()
        self.c = c
        self.b1 = nn.Sequential(nn.Conv2d(3, c, 3, padding=1), nn.ReLU(), nn.Conv2d(c, c, 3, padding=1), nn.ReLU(),
                                nn.MaxPool2d(2))
        self.lat = nn.Conv2d(n_par * c, 2 * c, 1, bias=False) if n_par else None
        if self.lat is not None:
            nn.init.zeros_(self.lat.weight)
        self.c2 = nn.Conv2d(c, 2 * c, 3, padding=1)
        self.b2 = nn.Sequential(nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(2 * c, 4 * c, 3, padding=1), nn.ReLU(),
                                nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.out = nn.Linear(4 * c, nout)

    def h1(self, x):
        return self.b1(x)

    def head(self, h1, par_h1: list):
        a = self.c2(h1)
        if self.lat is not None:
            a = a + self.lat(torch.cat(par_h1, 1))
        return self.out(self.b2(a))


class MLP(nn.Module):
    def __init__(self, din: int, h: int, nout: int):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(din, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(),
                                 nn.Linear(h, nout))

    def forward(self, x):
        return self.net(x)


class CNN(nn.Module):
    def __init__(self, c: int, nout: int):
        super().__init__()
        self.col = CNNColumn(c, nout, 0)

    def forward(self, x):
        return self.col.head(self.col.h1(x), [])


def n_params(m: nn.Module) -> int:
    return int(sum(p.numel() for p in m.parameters()))


# ----------------------------------------------------------------------------------------------------------------
# protected regions (PPCA Mahalanobis score + split-conformal threshold)
# ----------------------------------------------------------------------------------------------------------------
class Region:
    """R = {x : s(x) <= 1}, s = d(x)/tau. d = PPCA Mahalanobis distance fitted on x_fit (flattened); tau = the
    ceil((m+1)(1-alpha))-th smallest d on the m held-out calibration points (split conformal: for an exchangeable
    new point of the same distribution, P(s <= 1) >= 1 - alpha, distribution-free)."""

    def __init__(self, x_fit: torch.Tensor, x_cal: torch.Tensor, k: int = 10, alpha: float = 0.01,
                 var_floor: float = 1e-3):
        X = x_fit.flatten(1).double()
        n, D = X.shape
        self.mu = X.mean(0)
        Xc = X - self.mu
        _, S, Vt = torch.linalg.svd(Xc, full_matrices=False)
        lam = S[:k] ** 2 / (n - 1)
        tot = (Xc ** 2).sum() / (n - 1)
        self.sigma2 = float(max((tot - lam.sum()) / (D - k), var_floor))
        self.lam = torch.clamp(lam, min=self.sigma2)
        self.V = Vt[:k].contiguous()
        self.k, self.D = k, D
        d = self.dist(x_cal)
        m = len(d)
        r = math.ceil((m + 1) * (1 - alpha))
        ds = np.sort(d.numpy())
        self.tau = float(ds[min(r, m) - 1]) if r <= m else float(ds[-1]) * 1.0000001
        self.alpha = alpha

    def dist(self, x: torch.Tensor) -> torch.Tensor:
        xc = x.flatten(1).double() - self.mu
        p = xc @ self.V.T
        return ((p ** 2 / self.lam).sum(1) + ((xc ** 2).sum(1) - (p ** 2).sum(1)) / self.sigma2).float()

    def s(self, x: torch.Tensor) -> torch.Tensor:
        return self.dist(x) / self.tau

    def state_floats(self) -> int:
        return self.D + self.k * self.D + self.k + 2


# ----------------------------------------------------------------------------------------------------------------
# training helpers
# ----------------------------------------------------------------------------------------------------------------
def batches(n: int, bs: int, g: torch.Generator):
    p = torch.randperm(n, generator=g)
    for i in range(0, n, bs):
        yield p[i:i + bs]


def class_mask(nout: int, seen: list) -> torch.Tensor:
    m = torch.full((nout,), -1e4)
    m[torch.tensor(sorted(set(seen)), dtype=torch.long)] = 0.0
    return m


@torch.no_grad()
def accuracy(predict, x: torch.Tensor, y: torch.Tensor, bs: int = 500) -> float:
    c = 0
    for i in range(0, len(y), bs):
        c += int((predict(x[i:i + bs]).argmax(1) == y[i:i + bs]).sum())
    return c / max(1, len(y))


# ----------------------------------------------------------------------------------------------------------------
# CRG: conformal region-gated developmental growth
# ----------------------------------------------------------------------------------------------------------------
class CRG:
    def __init__(self, kind: str, nout: int, h: int = 100, n_par: int = 3, k: int = 10, alpha: float = 0.01,
                 band: float = 1.0, grow_min_gain: float = 0.01, class_il: bool = False, cnn_c: int = 16):
        self.kind, self.nout, self.h, self.n_par, self.k, self.alpha, self.band = kind, nout, h, n_par, k, alpha, band
        self.grow_min_gain, self.class_il, self.cnn_c = grow_min_gain, class_il, cnn_c
        self.cols: list = []          # dict(net, parents, n_reg (regions existing at birth), mask, task)
        self.regions: list = []       # Region per learned task (protected unit = f_t restricted to R_t)
        self.seen: list = []
        self.events: list = []

    # ---- forward -------------------------------------------------------------------------------------------------
    def _scores(self, x):
        if not self.regions:
            return torch.zeros(len(x), 0)
        return torch.stack([r.s(x) for r in self.regions], 1)

    def gate(self, S: torch.Tensor, n_reg: int) -> torch.Tensor:
        if n_reg == 0:
            return torch.ones(S.shape[0])
        m = S[:, :n_reg].min(1).values
        return torch.clamp((m - 1.0) / self.band, 0.0, 1.0)

    def _h1_cache(self, x, need: set) -> dict:
        return {j: self.cols[j]["net"].h1(x) for j in sorted(need)}

    def probs(self, x: torch.Tensor, upto: Optional[int] = None, return_info: bool = False):
        """p_t = (1 - g_t) p_{t-1} + g_t softmax(z_t + mask_t), t = 1..upto. g_t(x) = 0 on every region that existed
        when column t was born, so f is bitwise unchanged there by every later column."""
        K = len(self.cols) if upto is None else upto
        S = self._scores(x)
        need = set(range(K))
        for j in range(K):
            need |= set(self.cols[j]["parents"])
        H1 = self._h1_cache(x, need)
        p = torch.full((len(x), self.nout), 1.0 / self.nout)
        weights = []
        for j in range(K):
            c = self.cols[j]
            g = self.gate(S, c["n_reg"])
            z = c["net"].head(H1[j], [H1[q] for q in c["parents"]]) + c["mask"]
            p = (1 - g)[:, None] * p + g[:, None] * F.softmax(z, 1)
            weights = [w * (1 - g) for w in weights] + [g]
        if return_info:
            return p, S, (torch.stack(weights, 1) if weights else torch.zeros(len(x), 0))
        return p

    def predict(self, x):
        return torch.log(self.probs(x) + 1e-12)

    # ---- growth --------------------------------------------------------------------------------------------------
    def _new_net(self, n_par):
        if self.kind == "cifar":
            return CNNColumn(self.cnn_c, self.nout, n_par)
        return MLPColumn(784, self.h, self.nout, n_par)

    def _choose_parents(self, x):
        if not self.cols or self.n_par == 0:
            return []
        med = []
        for j, c in enumerate(self.cols):
            med.append(float(self.regions[c["task_region"]].s(x).median()) if c["task_region"] is not None
                       else float("inf"))
        order = np.argsort(med)
        return [int(j) for j in order[:self.n_par]]

    def learn_task(self, task: dict, epochs: int, lr: float = 1e-3, bs: int = 64, seed: int = 0):
        t0 = time.time()
        self.seen = sorted(set(self.seen) | set(task["classes"]))
        x_fit, y_fit, x_cal, y_cal = task["x_fit"], task["y_fit"], task["x_cal"], task["y_cal"]
        parents = self._choose_parents(x_fit)
        net = self._new_net(len(parents))
        mask = class_mask(self.nout, self.seen) if self.class_il else torch.zeros(self.nout)
        col = {"net": net, "parents": parents, "n_reg": len(self.regions), "mask": mask, "task": task["id"],
               "task_region": len(self.regions)}
        K0 = len(self.cols)
        with torch.no_grad():
            S_fit = self._scores(x_fit)
            g_fit = self.gate(S_fit, col["n_reg"])
            p_old_fit = self.probs(x_fit) if K0 else torch.full((len(x_fit), self.nout), 1.0 / self.nout)
            par_h1 = [self.cols[q]["net"].h1(x_fit) for q in parents]
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        gen = torch.Generator().manual_seed(seed * 1000 + task["id"])
        for _ in range(epochs):
            for b in batches(len(y_fit), bs, gen):
                xb = x_fit[b]
                z = net.head(net.h1(xb), [h[b] for h in par_h1]) + mask
                g = g_fit[b][:, None]
                p = (1 - g) * p_old_fit[b] + g * F.softmax(z, 1)
                loss = F.nll_loss(torch.log(p + 1e-12), y_fit[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
        net.eval()
        for prm in net.parameters():
            prm.requires_grad_(False)
        # usefulness criterion: keep the column only if it improves the held-out calibration accuracy of the task
        acc_old = accuracy(self.predict, x_cal, y_cal) if K0 else 1.0 / len(task["classes"])
        self.cols.append(col)
        acc_new = accuracy(self.predict, x_cal, y_cal)
        grown = acc_new - acc_old >= self.grow_min_gain
        if not grown:
            self.cols.pop()
        with torch.no_grad():
            S_cal = self._scores(x_cal)
            blocked = float((S_cal.min(1).values <= 1.0).float().mean()) if S_cal.shape[1] else 0.0
        self.regions.append(Region(x_fit, x_cal, self.k, self.alpha))
        if not grown:
            pass  # region still added: it protects whatever the existing columns compute on this task
        self.events.append({"task": task["id"], "grown": bool(grown), "parents": parents, "acc_old_cal": acc_old,
                            "acc_new_cal": acc_new, "frac_cal_in_old_regions": blocked,
                            "sec": round(time.time() - t0, 2)})
        return self.events[-1]

    def total_params(self) -> int:
        return sum(n_params(c["net"]) for c in self.cols)

    def state_bytes(self) -> int:
        return 4 * sum(r.state_floats() for r in self.regions)

    @torch.no_grad()
    def active_params(self, x: torch.Tensor) -> float:
        """Mean over inputs of parameters touched: columns with a nonzero final mixture weight (full column) plus
        the first layers of their parents."""
        if not self.cols:
            return 0.0
        _, _, W = self.probs(x, return_info=True)
        h1p = [n_params(c["net"].l1) if self.kind != "cifar" else n_params(c["net"].b1) for c in self.cols]
        tot = 0.0
        for i in range(len(x)):
            act = set(np.flatnonzero(W[i].numpy() > 0).tolist())
            full = sum(n_params(self.cols[j]["net"]) for j in act)
            extra = sum(h1p[q] for q in set(sum((self.cols[j]["parents"] for j in act), [])) - act)
            tot += full + extra
        return tot / len(x)


# ----------------------------------------------------------------------------------------------------------------
# PNN (oracle task id) and fresh columns
# ----------------------------------------------------------------------------------------------------------------
class PNN:
    """Progressive columns; column t reads the h1 of ALL earlier columns (zero-initialised laterals). ORACLE task id."""

    def __init__(self, kind, nout, h=100, cnn_c=16, max_par: Optional[int] = None, class_il=False):
        self.kind, self.nout, self.h, self.cnn_c, self.max_par, self.class_il = kind, nout, h, cnn_c, max_par, class_il
        self.cols, self.task_col, self.seen = [], {}, []

    def _new(self, n_par):
        return CNNColumn(self.cnn_c, self.nout, n_par) if self.kind == "cifar" else MLPColumn(784, self.h, self.nout,
                                                                                             n_par)

    def learn_task(self, task, epochs, lr=1e-3, bs=64, seed=0, laterals=True):
        self.seen = sorted(set(self.seen) | set(task["classes"]))
        par = list(range(len(self.cols))) if laterals else []
        if self.max_par is not None:
            par = par[-self.max_par:]
        net = self._new(len(par))
        mask = class_mask(self.nout, task["classes"]) if self.class_il else torch.zeros(self.nout)
        x, y = task["x"], task["y"]
        with torch.no_grad():
            ph = [self.cols[q]["net"].h1(x) for q in par]
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        gen = torch.Generator().manual_seed(seed * 1000 + task["id"])
        for _ in range(epochs):
            for b in batches(len(y), bs, gen):
                z = net.head(net.h1(x[b]), [h[b] for h in ph]) + mask
                loss = F.cross_entropy(z, y[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
        self.cols.append({"net": net, "parents": par, "mask": mask})
        self.task_col[task["id"]] = len(self.cols) - 1

    def predict_task(self, x, tid):
        c = self.cols[self.task_col[tid]]
        return c["net"].head(c["net"].h1(x), [self.cols[q]["net"].h1(x) for q in c["parents"]]) + c["mask"]

    def total_params(self):
        return sum(n_params(c["net"]) for c in self.cols)


# ----------------------------------------------------------------------------------------------------------------
# single-model baselines: fine-tune, replay (reservoir), kNN over the buffer
# ----------------------------------------------------------------------------------------------------------------
class Single:
    def __init__(self, net: nn.Module, nout: int, buf_size: int = 0, class_il: bool = False, seed: int = 0):
        self.net, self.nout, self.buf_size, self.class_il = net, nout, buf_size, class_il
        self.bx, self.by, self.n_seen_ex = [], [], 0
        self.rng = np.random.default_rng([seed, 7])
        self.seen = []
        self.opt = torch.optim.Adam(self.net.parameters(), lr=1e-3)

    def _reservoir(self, x, y):
        for i in range(len(y)):
            self.n_seen_ex += 1
            if len(self.by) < self.buf_size:
                self.bx.append(x[i])
                self.by.append(int(y[i]))
            else:
                j = int(self.rng.integers(0, self.n_seen_ex))
                if j < self.buf_size:
                    self.bx[j], self.by[j] = x[i], int(y[i])

    def learn_task(self, task, epochs, bs=64, seed=0):
        self.seen = sorted(set(self.seen) | set(task["classes"]))
        mask = class_mask(self.nout, self.seen) if self.class_il else torch.zeros(self.nout)
        x, y = task["x"], task["y"]
        gen = torch.Generator().manual_seed(seed * 1000 + task["id"])
        BX = torch.stack(self.bx) if self.by else None
        BY = torch.tensor(self.by) if self.by else None
        self.net.train()
        for _ in range(epochs):
            for b in batches(len(y), bs, gen):
                xb, yb = x[b], y[b]
                if BX is not None:
                    r = torch.randint(0, len(BY), (len(b),), generator=gen)
                    xb, yb = torch.cat([xb, BX[r]]), torch.cat([yb, BY[r]])
                loss = F.cross_entropy(self.net(xb) + mask, yb)
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
        self.net.eval()
        if self.buf_size:
            self._reservoir(x, y)
        self.mask = mask

    def predict(self, x):
        return self.net(x) + self.mask

    @torch.no_grad()
    def knn_predict(self, x, k=5):
        BX = torch.stack(self.bx).flatten(1)
        BY = torch.tensor(self.by)
        d = torch.cdist(x.flatten(1), BX)
        idx = d.topk(min(k, len(BY)), largest=False).indices
        votes = F.one_hot(BY[idx], self.nout).sum(1).float()
        return votes


def cnn_params(c: int, nout: int) -> int:
    return n_params(CNN(c, nout))


def match_width(kind: str, nout: int, P: int, c0: int = 16) -> int:
    """Smallest CNN width whose parameter count reaches P (CIFAR er_large)."""
    c = c0
    while cnn_params(c, nout) < P:
        c += 2
    return c


# ----------------------------------------------------------------------------------------------------------------
# CRG-D: discriminative conformal gates (v1). Region protected by column t's gate:
#   R_old^t = {x : D_t(x) <= tau_t},  D_t = "new vs old" discriminator trained at growth time on task t's data vs a
#   small episodic buffer of old inputs; tau_t = split-conformal (1 - alpha) quantile of D_t on HELD-OUT old buffer
#   points (never used to train D_t). g_t(x) = clip((D_t(x) - tau_t) / w, 0, 1) is exactly 0 on R_old^t.
# ----------------------------------------------------------------------------------------------------------------
class Disc(nn.Module):
    def __init__(self, kind: str, h: int = 64):
        super().__init__()
        if kind == "cifar":
            self.net = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(4), nn.Flatten(),
                                     nn.Linear(8 * 64, h), nn.ReLU(), nn.Linear(h, 1))
        else:
            self.net = nn.Sequential(nn.Flatten(), nn.Linear(784, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, x):
        return self.net(x).squeeze(1)


def effective_alpha(alpha: float, m: int) -> float:
    """Level actually certified by conformal_upper with m held-out scores: when alpha < 1/(m+1) the threshold falls
    back to max(scores) (+eps), which certifies 1/(m+1), not alpha (critique K/A V1)."""
    return max(alpha, 1.0 / (m + 1))


def conformal_upper(scores: torch.Tensor, alpha: float) -> float:
    s = np.sort(scores.numpy())
    m = len(s)
    r = math.ceil((m + 1) * (1 - alpha))
    return float(s[r - 1]) if r <= m else float(s[-1]) + 1e-6   # r > m: alpha below 1/(m+1), use max (+eps)


class CRGD(CRG):
    def __init__(self, *args, buf_per_task: int = 100, disc_h: int = 64, disc_epochs: int = 20,
                 band_logit: float = 2.0, disc_wd: float = 0.0, alpha_sched: str = "const", takeover: bool = False,
                 takeover_eps: float = 0.0, **kw):
        super().__init__(*args, **kw)
        self.disc_wd, self.alpha_sched, self.takeover, self.takeover_eps = disc_wd, alpha_sched, takeover, takeover_eps
        self.buf_y_tr, self.buf_y_cal = [], []
        self.trunk = None
        self.buf_per_task, self.disc_h, self.disc_epochs, self.band_logit = buf_per_task, disc_h, disc_epochs, band_logit
        self.buf_tr, self.buf_cal = [], []   # per task: inputs for discriminator training / for conformal calibration

    def col_gate(self, c, x, weights=None):
        """Isolating gate: exactly 0 on R_old = {D <= tau}. A takeover column additionally opens on the territory
        of its parents, sum_{q in P} W_q(x), where W are the mixture weights of the model as it was at its birth
        (computed in the same single pass), so it is exactly 0 outside (R_old^c U parents' territory)^c."""
        g = torch.ones(len(x)) if c["disc"] is None else torch.clamp((c["disc"](x) - c["tau"]) / self.band_logit,
                                                                        0.0, 1.0)
        if c.get("takeover") and c["disc"] is not None and weights is not None and c.get("terr"):
            terr = sum(weights[q] for q in c["terr"])
            g = torch.maximum(g, torch.clamp(terr, 0.0, 1.0))
        return g

    def gates_all(self, x, upto=None):
        K = len(self.cols) if upto is None else upto
        weights, G = [], []
        for j in range(K):
            g = self.col_gate(self.cols[j], x, weights)
            weights = [w * (1 - g) for w in weights] + [g]
            G.append(g)
        return (torch.stack(G, 1) if G else torch.zeros(len(x), 0)), weights

    def probs(self, x, upto=None, return_info=False):
        K = len(self.cols) if upto is None else upto
        need = set(range(K))
        for j in range(K):
            need |= set(self.cols[j]["parents"])
        need = {j for j in need if self.cols[j]["net"] is not None}
        H1 = self._h1_cache(x, need)
        p = self._base(x)
        zt = None
        weights = []
        for j in range(K):
            c = self.cols[j]
            g = self.col_gate(c, x, weights)
            if c["net"] is None:      # trunk pointer (ITG): a gated route back to the plastic trunk
                if zt is None:
                    zt = self.trunk.predict(x)
                z = zt
            else:
                z = c["net"].head(H1[j], [H1[q] for q in c["parents"]]) + c["mask"]
            p = (1 - g)[:, None] * p + g[:, None] * F.softmax(z, 1)
            weights = [w * (1 - g) for w in weights] + [g]
        if return_info:
            return p, None, (torch.stack(weights, 1) if weights else torch.zeros(len(x), 0))
        return p

    def _base(self, x):
        if self.trunk is None:
            return torch.full((len(x), self.nout), 1.0 / self.nout)
        return F.softmax(self.trunk.predict(x), 1)

    def attach_trunk(self, h: int, seed: int = 0):
        net = CNN(h, self.nout) if self.kind == "cifar" else MLP(784, h, self.nout)
        self.trunk = Single(net, self.nout, buf_size=0, class_il=self.class_il, seed=seed)

    def _train_trunk(self, task, epochs, seed):
        """Plastic shared trunk: trained on the new task + replay of the WHOLE episodic buffer (both halves). It is
        NOT certified: inputs it serves get replay-level retention only; inputs fully claimed by a column (g = 1,
        no later gate open) do not depend on it at all."""
        if self.buf_tr:
            self.trunk.bx = list(torch.cat(self.buf_tr + self.buf_cal))
            self.trunk.by = torch.cat(self.buf_y_tr + self.buf_y_cal).tolist()
        self.trunk.learn_task(task, epochs, seed=seed)

    def _choose_parents(self, x):
        """Parents = columns whose current mixture weight on the new task's inputs is largest (the columns that
        'serve' inputs like these today), i.e. the most relevant existing computation."""
        if not self.cols or self.n_par == 0:
            return []
        with torch.no_grad():
            _, _, W = self.probs(x, return_info=True)
        order = np.argsort(-W.mean(0).numpy())
        return [int(j) for j in order[:self.n_par]]

    def _train_disc(self, x_new, seed, idx=None):
        if getattr(self, "_pre_disc", None) is not None:      # STG: reuse the discriminator trained for the trigger
            d, self._pre_disc = self._pre_disc, None
            return d
        idx = list(range(len(self.buf_tr))) if idx is None else idx
        old_tr = torch.cat([self.buf_tr[i] for i in idx])
        old_cal = torch.cat([self.buf_cal[i] for i in idx])
        d = Disc(self.kind, self.disc_h)
        opt = torch.optim.AdamW(d.parameters(), lr=1e-3, weight_decay=self.disc_wd)
        gen = torch.Generator().manual_seed(seed)
        n = len(x_new)
        for _ in range(self.disc_epochs):
            for b in batches(n, 64, gen):
                r = torch.randint(0, len(old_tr), (len(b),), generator=gen)
                xb = torch.cat([x_new[b], old_tr[r]])
                yb = torch.cat([torch.ones(len(b)), torch.zeros(len(b))])
                loss = F.binary_cross_entropy_with_logits(d(xb), yb)
                opt.zero_grad()
                loss.backward()
                opt.step()
        d.eval()
        for prm in d.parameters():
            prm.requires_grad_(False)
        a_t = self.alpha
        self.n_disc = getattr(self, "n_disc", 0) + 1
        if self.alpha_sched == "summable":   # sum_k alpha_k <= alpha: union bound over all gated growths
            a_t = self.alpha * 6.0 / (math.pi ** 2 * self.n_disc ** 2)
        with torch.no_grad():
            tau = conformal_upper(d(old_cal), a_t)
        self.alpha_eff = getattr(self, "alpha_eff", []) + [effective_alpha(a_t, len(old_cal))]
        return d, tau

    def learn_task(self, task, epochs, lr=1e-3, bs=64, seed=0):
        t0 = time.time()
        self.seen = sorted(set(self.seen) | set(task["classes"]))
        x_fit, y_fit, x_cal, y_cal = task["x_fit"], task["y_fit"], task["x_cal"], task["y_cal"]
        if self.trunk is not None and not getattr(self, "_skip_trunk", False):
            self._train_trunk({**task, "x": x_fit, "y": y_fit}, epochs, seed)
        parents = self._choose_parents(x_fit)
        K0 = len(self.cols)
        disc, tau = (self._train_disc(x_fit, seed * 1000 + task["id"]) if self.buf_tr else (None, None))
        self._cur_disc = (disc, tau)
        net = self._new_net(len(parents))
        mask = class_mask(self.nout, self.seen) if self.class_il else torch.zeros(self.nout)
        col = {"net": net, "parents": parents, "mask": mask, "task": task["id"], "disc": disc, "tau": tau,
               "n_reg": 0, "task_region": None}
        with torch.no_grad():
            g_fit = self.col_gate(col, x_fit, self.gates_all(x_fit)[1])
            p_old_fit = self.probs(x_fit)
            par_h1 = [self.cols[q]["net"].h1(x_fit) for q in parents]
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        gen = torch.Generator().manual_seed(seed * 1000 + task["id"])
        for _ in range(epochs):
            for b in batches(len(y_fit), bs, gen):
                z = net.head(net.h1(x_fit[b]), [h[b] for h in par_h1]) + mask
                g = g_fit[b][:, None]
                p = (1 - g) * p_old_fit[b] + g * F.softmax(z, 1)
                loss = F.nll_loss(torch.log(p + 1e-12), y_fit[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
        net.eval()
        for prm in net.parameters():
            prm.requires_grad_(False)
        acc_old = (accuracy(self.predict, x_cal, y_cal) if (K0 or self.trunk is not None)
                   else 1.0 / len(task["classes"]))
        self.cols.append(col)
        acc_new = accuracy(self.predict, x_cal, y_cal)
        grown = acc_new - acc_old >= self.grow_min_gain
        took_over = False
        if self.takeover and K0:
            # candidate B: a column that takes over EVERYWHERE (gate = 1), trained on new data + replay of the old
            # buffer-train halves; promoted only if it is no worse on HELD-OUT old buffer points and on the new
            # task's calibration split (statistical certificate instead of the exact region invariant).
            colB = self._train_takeover(task, parents, mask, epochs, lr, bs, seed)
            ox, oy = torch.cat(self.buf_cal), torch.cat(self.buf_y_cal)
            accA_old = accuracy(self.predict, ox, oy)
            accA_new = acc_new
            self.cols[-1] = colB
            accB_old = accuracy(self.predict, ox, oy)
            accB_new = accuracy(self.predict, x_cal, y_cal)
            took_over = accB_old >= accA_old - self.takeover_eps and accB_new >= accA_new - self.takeover_eps
            if took_over:
                grown, acc_new = True, accB_new
            else:
                self.cols[-1] = col
            self.events_extra = {"accA_oldbuf": accA_old, "accB_oldbuf": accB_old, "accA_new": accA_new,
                                 "accB_new": accB_new, "terr": colB["terr"],
                                 "terr_acc": {str(k): v for k, v in self._terr_info.items()}}
        if not grown:
            self.cols.pop()
        # episodic buffer: task t's calibration-split inputs + labels (never used to train the column)
        nb = min(self.buf_per_task, len(x_cal))
        self.buf_tr.append(x_cal[:nb // 2].clone())
        self.buf_cal.append(x_cal[nb // 2:nb].clone())
        self.buf_y_tr.append(y_cal[:nb // 2].clone())
        self.buf_y_cal.append(y_cal[nb // 2:nb].clone())
        with torch.no_grad():
            gfrac = float((g_fit >= 1).float().mean())
        ev = {"task": task["id"], "grown": bool(grown), "parents": parents, "acc_old_cal": acc_old,
              "acc_new_cal": acc_new, "frac_fit_gate_open": gfrac, "tau": tau, "took_over": took_over,
              "sec": round(time.time() - t0, 2)}
        if self.takeover and K0:
            ev.update(self.events_extra)
        self.events.append(ev)
        return ev

    def _train_takeover(self, task, parents, mask, epochs, lr, bs, seed):
        """Candidate B = a function-preserving COPY of the dominant parent q* (Net2Net-style birth: identical
        function, identical parents), fine-tuned on the new task + replay of q*'s territory; it may take over q*'s
        territory only under the held-out certificate below."""
        import copy
        qs = parents[0]
        net = copy.deepcopy(self.cols[qs]["net"])
        for prm in net.parameters():
            prm.requires_grad_(True)
        net.train()
        parents = list(self.cols[qs]["parents"])
        x_fit, y_fit = task["x_fit"], task["y_fit"]
        BX, BY = torch.cat(self.buf_tr), torch.cat(self.buf_y_tr)
        with torch.no_grad():   # replay only old points inside the parents' territory (where B may take over)
            _, W = self.gates_all(BX)
            keep = W[qs] > 0
        if keep.sum() == 0:
            keep = torch.ones(len(BY), dtype=torch.bool)
        BX, BY = BX[keep], BY[keep]
        with torch.no_grad():
            ph_new = [self.cols[q]["net"].h1(x_fit) for q in parents]
            ph_old = [self.cols[q]["net"].h1(BX) for q in parents]
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        gen = torch.Generator().manual_seed(seed * 1000 + task["id"] + 777)
        for _ in range(epochs):
            for b in batches(len(y_fit), bs, gen):
                r = torch.randint(0, len(BY), (len(b),), generator=gen)
                xb = torch.cat([x_fit[b], BX[r]])
                yb = torch.cat([y_fit[b], BY[r]])
                hb = [torch.cat([hn[b], ho[r]]) for hn, ho in zip(ph_new, ph_old)]
                loss = F.cross_entropy(net.head(net.h1(xb), hb) + mask, yb)
                opt.zero_grad()
                loss.backward()
                opt.step()
        net.eval()
        for prm in net.parameters():
            prm.requires_grad_(False)
        colB = {"net": net, "parents": parents, "mask": mask, "task": task["id"], "disc": self._cur_disc[0],
                "tau": self._cur_disc[1], "n_reg": 0, "task_region": None, "takeover": True, "terr": []}
        # per-parent certificate on HELD-OUT old buffer points: B may take over parent q's territory only if it is
        # no worse than the current model on the held-out old points that q mainly serves (W_q > 0.5)
        ox, oy = torch.cat(self.buf_cal), torch.cat(self.buf_y_cal)
        with torch.no_grad():
            _, Wc = self.gates_all(ox)
            cur_ok = (self.predict(ox).argmax(1) == oy)
            hB = [self.cols[q]["net"].h1(ox) for q in parents]
            b_ok = ((net.head(net.h1(ox), hB) + mask).argmax(1) == oy)
        acc_terr = {}
        for q in [qs]:
            sel = Wc[q] > 0.5
            n = int(sel.sum())
            if n >= 5:
                acc_terr[q] = (float(cur_ok[sel].float().mean()), float(b_ok[sel].float().mean()), n)
                if acc_terr[q][1] >= acc_terr[q][0] - self.takeover_eps:
                    colB["terr"].append(q)
        self._terr_info = acc_terr
        return colB

    def total_params(self):
        return sum((n_params(c["net"]) if c["net"] is not None else 0) +
                   (n_params(c["disc"]) if c["disc"] is not None else 0) for c in self.cols)

    def state_bytes(self):
        per = int(np.prod(self.buf_tr[0].shape[1:])) + 1 if self.buf_tr else 0   # uint8 pixels + 1 label byte
        return per * sum(len(b) for b in self.buf_tr + self.buf_cal)

    @torch.no_grad()
    def active_params(self, x):
        """Newest-first evaluation: gates are evaluated from the newest column down until one is fully open (g=1);
        columns with nonzero final weight are run in full, their parents' first layers too."""
        if not self.cols:
            return 0.0
        _, _, W = self.probs(x, return_info=True)
        K = len(self.cols)
        gates, _ = self.gates_all(x)
        npar = lambda m: n_params(m) if m is not None else 0
        h1p = [0 if c["net"] is None else (n_params(c["net"].l1) if self.kind != "cifar" else n_params(c["net"].b1))
               for c in self.cols]
        dp = [n_params(c["disc"]) if c["disc"] is not None else 0 for c in self.cols]
        tot = 0.0
        for i in range(len(x)):
            act = set(np.flatnonzero(W[i].numpy() > 0).tolist())
            full = sum(npar(self.cols[j]["net"]) for j in act)
            extra = sum(h1p[q] for q in set(sum((self.cols[j]["parents"] for j in act), [])) - act)
            open_idx = [j for j in range(K) if gates[i, j] >= 1]
            lowest = max(open_idx) if open_idx else 0
            gate_cost = sum(dp[lowest:])
            tot += full + extra + gate_cost
        return tot / len(x)


# ----------------------------------------------------------------------------------------------------------------
# ITG (H-A4): interference-triggered growth. A plastic dense trunk (replay of trunk-served tasks' buffer-train halves)
# is the base p_0 of the CRG-D mixture. At each task a candidate trunk update is measured on the HELD-OUT buffer halves
# of trunk-served old tasks; if the mean held-out accuracy drop exceeds delta, the update is reverted and the task is
# learned by a certified CRG-D column instead (gate exactly 0 on a conformal region of all old inputs).
# ----------------------------------------------------------------------------------------------------------------
class ITG(CRGD):
    def __init__(self, *args, trunk_h: int = 1000, delta: float = 0.02, seed: int = 0, **kw):
        kw.setdefault("grow_min_gain", -1e9)
        super().__init__(*args, **kw)
        self.delta = delta
        self.attach_trunk(trunk_h, seed=seed)
        self.served = {}            # task id -> "trunk" | "col"
        self.task_ids = []          # buffer index -> task id

    def _trunk_heldout_acc(self, idx):
        if not idx:
            return []
        with torch.no_grad():
            return [accuracy(self.predict, self.buf_cal[i], self.buf_y_cal[i]) for i in idx]

    def learn_task(self, task, epochs, lr=1e-3, bs=64, seed=0):
        import copy
        t0 = time.time()
        self.seen = sorted(set(self.seen) | set(task["classes"]))
        nb = min(self.buf_per_task, len(task["x_cal"]))
        x_cal, y_cal = task["x_cal"], task["y_cal"]
        keep = torch.ones(len(task["y"]), dtype=torch.bool)
        keep[nb // 2:nb] = False                    # the 50 held-out buffer points are never trained on
        trunk_task = {**task, "x": task["x"][keep], "y": task["y"][keep]}
        tr_idx = [i for i, tid in enumerate(self.task_ids) if self.served[tid] == "trunk"]
        before = self._trunk_heldout_acc(tr_idx)
        backup = copy.deepcopy(self.trunk)
        self.trunk.bx = list(torch.cat([self.buf_tr[i] for i in tr_idx])) if tr_idx else []
        self.trunk.by = torch.cat([self.buf_y_tr[i] for i in tr_idx]).tolist() if tr_idx else []
        self.trunk.learn_task(trunk_task, epochs, seed=seed)
        after = self._trunk_heldout_acc(tr_idx)
        interference = float(np.mean(np.array(before) - np.array(after))) if tr_idx else 0.0
        ev = {"task": task["id"], "interference": interference, "n_trunk_tasks": len(tr_idx)}
        if interference > self.delta:
            self.trunk = backup                      # revert: the trunk never learns this task
            self._skip_trunk = True
            ev_col = CRGD.learn_task(self, task, epochs, lr=lr, bs=bs, seed=seed)   # certified column
            self._skip_trunk = False
            self.events.pop()
            self.served[task["id"]] = "col"
            ev.update({k: ev_col[k] for k in ("frac_fit_gate_open", "tau", "acc_new_cal")})
        else:
            self.served[task["id"]] = "trunk"
            if self.buf_tr:   # gate back to the trunk on this task's inputs (exactly 0 on the old conformal region)
                disc, tau = self._train_disc(task["x_fit"], seed * 1000 + task["id"])
                self.cols.append({"net": None, "trunk_ptr": True, "parents": [], "mask": torch.zeros(self.nout),
                                  "task": task["id"], "disc": disc, "tau": tau, "n_reg": 0, "task_region": None})
                with torch.no_grad():
                    ev["frac_fit_gate_open"] = float((self.col_gate(self.cols[-1], task["x_fit"]) >= 1).float().mean())
                ev["tau"] = tau
            self.buf_tr.append(x_cal[:nb // 2].clone())
            self.buf_cal.append(x_cal[nb // 2:nb].clone())
            self.buf_y_tr.append(y_cal[:nb // 2].clone())
            self.buf_y_cal.append(y_cal[nb // 2:nb].clone())
        self.task_ids.append(task["id"])
        ev.update({"served": self.served[task["id"]], "grown": self.served[task["id"]] == "col",
                   "parents": [], "acc_old_cal": float("nan"), "acc_new_cal": ev.get("acc_new_cal", float("nan")),
                   "frac_fit_gate_open": ev.get("frac_fit_gate_open", float("nan")), "tau": ev.get("tau"),
                   "sec": round(time.time() - t0, 2)})
        self.events.append(ev)
        return ev



class NCRoute:
    """Critic's simplest-explanation baseline (dni/teams/K/A/nc_route_control.py) inside the Team A harness: one fresh
    MLPColumn per task trained on x_fit; router = nearest (L2, pixel) stored centroid, one mean image per task of its
    100 buffer images (x_cal[:100]). No task id at test."""

    def __init__(self, h=100, nout=10):
        self.h, self.nout, self.cols, self.cents = h, nout, [], []

    def learn_task(self, task, epochs, seed=0):
        torch.manual_seed(seed * 1000 + task["id"])
        net = MLPColumn(784, self.h, self.nout, 0)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        gen = torch.Generator().manual_seed(seed * 1000 + task["id"])
        for _ in range(epochs):
            for b in batches(len(task["y_fit"]), 64, gen):
                loss = F.cross_entropy(net.head(net.h1(task["x_fit"][b]), []), task["y_fit"][b])
                opt.zero_grad()
                loss.backward()
                opt.step()
        net.eval()
        self.cols.append(net)
        self.cents.append(task["x_cal"][:100].flatten(1).mean(0))

    @torch.no_grad()
    def route(self, x):
        return torch.cdist(x.flatten(1), torch.stack(self.cents)).argmin(1)

    @torch.no_grad()
    def predict(self, x):
        r = self.route(x)
        out = torch.zeros(len(x), self.nout)
        for j in r.unique().tolist():
            m = r == j
            out[m] = self.cols[j].head(self.cols[j].h1(x[m]), [])
        return out



class STG(ITG):
    """H-A5: separability-triggered growth. Train the new-vs-old discriminator first; if its certified gate is fully
    open on >= theta of the new task's training inputs, learn the task in a certified column (trunk untouched);
    otherwise update the replay trunk and add a gated trunk pointer."""

    def __init__(self, *args, theta: float = 0.9, pointer_vs: str = "col", **kw):
        super().__init__(*args, **kw)
        self.theta, self.pointer_vs = theta, pointer_vs

    def learn_task(self, task, epochs, lr=1e-3, bs=64, seed=0):
        t0 = time.time()
        self.seen = sorted(set(self.seen) | set(task["classes"]))
        nb = min(self.buf_per_task, len(task["x_cal"]))
        x_cal, y_cal = task["x_cal"], task["y_cal"]
        sep = 0.0
        if self.buf_tr:
            disc, tau = self._train_disc(task["x_fit"], seed * 1000 + task["id"])
            with torch.no_grad():
                sep = float((torch.clamp((disc(task["x_fit"]) - tau) / self.band_logit, 0, 1) >= 1).float().mean())
        ev = {"task": task["id"], "separability": sep, "interference": float("nan"),
              "n_trunk_tasks": sum(v == "trunk" for v in self.served.values())}
        if self.buf_tr and sep >= self.theta:
            self._pre_disc = (disc, tau)
            self._skip_trunk = True
            ev_col = CRGD.learn_task(self, task, epochs, lr=lr, bs=bs, seed=seed)
            self._skip_trunk = False
            self.events.pop()
            self.served[task["id"]] = "col"
            ev.update({k: ev_col[k] for k in ("frac_fit_gate_open", "tau", "acc_new_cal")})
        else:
            keep = torch.ones(len(task["y"]), dtype=torch.bool)
            keep[nb // 2:nb] = False
            tr_idx = [i for i, tid in enumerate(self.task_ids) if self.served[tid] == "trunk"]
            self.trunk.bx = list(torch.cat([self.buf_tr[i] for i in tr_idx])) if tr_idx else []
            self.trunk.by = torch.cat([self.buf_y_tr[i] for i in tr_idx]).tolist() if tr_idx else []
            self.trunk.learn_task({**task, "x": task["x"][keep], "y": task["y"][keep]}, epochs, seed=seed)
            self.served[task["id"]] = "trunk"
            col_idx = [i for i, tid in enumerate(self.task_ids) if self.served[tid] == "col"]
            if col_idx and self.pointer_vs == "col":
                # pointer v2: back to the trunk unless the input lies in a CERTIFIED column region: discriminator new
                # task vs column-served buffers only, conformal on their held-out halves (gate exactly 0 there)
                pd, ptau = self._train_disc(task["x_fit"], seed * 1000 + task["id"] + 555, idx=col_idx)
            elif self.buf_tr and self.pointer_vs == "all":
                pd, ptau = disc, tau
            else:
                pd, ptau = None, None
            if self.buf_tr:
                self.cols.append({"net": None, "trunk_ptr": True, "parents": [], "mask": torch.zeros(self.nout),
                                  "task": task["id"], "disc": pd, "tau": ptau, "n_reg": 0, "task_region": None})
                with torch.no_grad():
                    ev["frac_fit_gate_open"] = float((self.col_gate(self.cols[-1], task["x_fit"]) >= 1).float().mean())
                ev["tau"] = ptau
            self.buf_tr.append(x_cal[:nb // 2].clone())
            self.buf_cal.append(x_cal[nb // 2:nb].clone())
            self.buf_y_tr.append(y_cal[:nb // 2].clone())
            self.buf_y_cal.append(y_cal[nb // 2:nb].clone())
        self.task_ids.append(task["id"])
        ev.update({"served": self.served[task["id"]], "grown": self.served[task["id"]] == "col", "parents": [],
                   "acc_old_cal": float("nan"), "acc_new_cal": ev.get("acc_new_cal", float("nan")),
                   "frac_fit_gate_open": ev.get("frac_fit_gate_open", float("nan")), "tau": ev.get("tau"),
                   "sec": round(time.time() - t0, 2)})
        self.events.append(ev)
        return ev
