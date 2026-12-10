"""Team H shared helpers: thread pinning, data access (validation-split discipline), two-sample witnesses for the
total-variation / Neyman-Pearson quantities of THEOREMS.md H-T1, split-conformal thresholds.

Run everything with `taskset -c 49` and one numerical thread (set here before torch / numpy import)."""
from __future__ import annotations

import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))          # research root
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from dni.lab.data import load  # noqa: E402

_C: dict = {}


def mnist() -> dict:
    if "mnist" not in _C:
        _C["mnist"] = load("mnist")          # train / val only (never allow_test)
    return _C["mnist"]


def cifar() -> dict:
    if "cifar" not in _C:
        _C["cifar"] = load("cifar100")
    return _C["cifar"]


def clip_cifar() -> dict:
    """CLIP ViT-B/32 image features of the CIFAR-100 OFFICIAL TRAIN images (array f_train only; f_test is never
    read), mapped onto the lab's fixed train / val split exactly as dni.lab.data.load builds it."""
    if "clip" not in _C:
        z = np.load(os.path.join(ROOT, "data", "clip_vitb32_cifar100.npz"))
        f = z["f_train"]                                   # (50000, 512), official train order
        import dni.lab.data as D
        a = D._cifar100_arrays()
        y = a["y_train"]
        perm = np.random.default_rng(20261210).permutation(len(y))
        val = np.zeros(len(y), bool)
        for c in range(100):
            idx = perm[y[perm] == c]
            val[idx[-50:]] = True
        d = cifar()
        assert np.array_equal(d["y_train"], y[~val]) and np.array_equal(d["y_val"], y[val])
        _C["clip"] = {"f_train": f[~val].astype(np.float32), "f_val": f[val].astype(np.float32),
                      "y_train": y[~val], "y_val": y[val]}
    return _C["clip"]


# ----------------------------------------------------------------------------------------------------------------
# split conformal and two-sample witnesses

def conformal_tau(cal_scores: np.ndarray, alpha: float) -> tuple:
    """Split-conformal upper threshold on m old calibration scores (Team A's rule). Returns (tau, eps) where eps is
    the level actually certified: E[P_old(s > tau)] <= eps = 1 - r/(m+1), r = min(m, ceil((m+1)(1-alpha)))."""
    s = np.sort(np.asarray(cal_scores, float))
    m = len(s)
    r = math.ceil((m + 1) * (1 - alpha))
    if r > m:
        return float(s[-1]) + 1e-9, 1.0 / (m + 1)
    return float(s[r - 1]), 1.0 - r / (m + 1)


def roc_summary(sp: np.ndarray, sq: np.ndarray, alphas=(0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1),
                delta: float = 0.05) -> dict:
    """Held-out score samples under P (old, label 0) and Q (new, label 1). Returns
    tv_hat = max_t [Q(s>t) - P(s>t)] (a lower bound on TV(P,Q) up to the max-over-t selection), its DKW lower
    confidence bound (simultaneous over t; level 1-delta), the AUC, and the empirical NP power TPR at FPR <= alpha."""
    sp, sq = np.asarray(sp, float), np.asarray(sq, float)
    allv = np.unique(np.concatenate([sp, sq]))
    sps, sqs = np.sort(sp), np.sort(sq)
    fpr = 1 - np.searchsorted(sps, allv, side="right") / len(sp)
    tpr = 1 - np.searchsorted(sqs, allv, side="right") / len(sq)
    gap = tpr - fpr
    tv = float(max(gap.max(), 0.0))
    eps = math.sqrt(math.log(4 / delta) / (2 * len(sp))) + math.sqrt(math.log(4 / delta) / (2 * len(sq)))
    # AUC by ranks
    r = np.argsort(np.argsort(np.concatenate([sp, sq]), kind="stable"), kind="stable") + 1
    auc = float((r[len(sp):].sum() - len(sq) * (len(sq) + 1) / 2) / (len(sp) * len(sq)))
    pw = {}
    for a in alphas:
        ok = fpr <= a
        pw[str(a)] = float(tpr[ok].max()) if ok.any() else 0.0
    return {"tv_hat": tv, "tv_lcb": max(0.0, tv - eps), "dkw_eps": eps, "auc": auc, "np_power": pw,
            "n_p": int(len(sp)), "n_q": int(len(sq))}


class MLP(nn.Module):
    def __init__(self, d, hs=(256, 256)):
        super().__init__()
        layers, p = [], d
        for h in hs:
            layers += [nn.Linear(p, h), nn.ReLU()]
            p = h
        layers.append(nn.Linear(p, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(1)


class SmallCNN(nn.Module):
    """Team A's CIFAR discriminator (alab.Disc 'cifar') when big=False; a wider 2-block CNN when big=True."""
    def __init__(self, big=False, h=64):
        super().__init__()
        if big:
            self.net = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                     nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                     nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(2),
                                     nn.Flatten(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1))
        else:
            self.net = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(4), nn.Flatten(),
                                     nn.Linear(8 * 64, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, x):
        return self.net(x.view(-1, 3, 32, 32)).squeeze(1)


def to_t(x: np.ndarray, scale: float = 255.0) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x, np.float32) / scale)


def train_witness(model: nn.Module, xp: torch.Tensor, xq: torch.Tensor, epochs: int = 4, lr: float = 1e-3,
                  wd: float = 0.0, bs: int = 128, seed: int = 0, balance: bool = True) -> nn.Module:
    """Logistic two-sample classifier: P (old) -> 0, Q (new) -> 1. Class-balanced loss weights."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    X = torch.cat([xp, xq])
    Y = torch.cat([torch.zeros(len(xp)), torch.ones(len(xq))])
    w = torch.where(Y > 0, 0.5 / len(xq), 0.5 / len(xp)) * len(X) if balance else torch.ones(len(X))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    lossf = nn.BCEWithLogitsLoss(reduction="none")
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            loss = (lossf(model(X[b]), Y[b]) * w[b]).mean()
            loss.backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def scores(model: nn.Module, x: torch.Tensor, bs: int = 2048) -> np.ndarray:
    return torch.cat([model(x[i:i + bs]) for i in range(0, len(x), bs)]).numpy()


def logistic_witness(fp: np.ndarray, fq: np.ndarray, C: float = 1.0, seed: int = 0):
    """Linear logistic two-sample witness on fixed features (sklearn, standardised)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    X = np.concatenate([fp, fq])
    y = np.r_[np.zeros(len(fp)), np.ones(len(fq))]
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced", random_state=seed).fit(sc.transform(X), y)
    return lambda f: clf.decision_function(sc.transform(f))
