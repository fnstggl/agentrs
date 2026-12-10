"""Shared DISCOVERY-mode task streams (train / validation data only; never the official test sets).

Using these standard streams keeps different teams' results comparable. A team may build other streams, but it must
also report on the standard one that matches its question.

  split_cifar100(seed, n_tasks=20)            class-incremental: task k = 100/n_tasks classes in a seeded order
  mnist_shift(seed, n_tasks, kind, per_task)  domain-incremental: each task a pixel permutation ("perm"), a rotation
                                              ("rot") or a mix; optional recurrence of earlier transforms
Each task is a dict(x_train uint8, y_train int64, x_val uint8, y_val int64, classes, transform, id).
Images: CIFAR (n, 3072) CHW uint8; MNIST (n, 784) uint8. Labels are global (class-incremental: one head over all
classes; the learner is never told the task at test time unless a run is explicitly labelled task-incremental).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .data import load

_CACHE: dict = {}


def _data(name: str) -> dict:
    if name not in _CACHE:
        _CACHE[name] = load(name)
    return _CACHE[name]


def split_cifar100(seed: int = 0, n_tasks: int = 20, train_per_class: Optional[int] = None) -> list:
    d = _data("cifar100")
    order = np.random.default_rng([seed, 13]).permutation(100)
    k = 100 // n_tasks
    tasks = []
    for t in range(n_tasks):
        cls = order[t * k:(t + 1) * k]
        mtr = np.isin(d["y_train"], cls)
        mva = np.isin(d["y_val"], cls)
        xtr, ytr = d["x_train"][mtr], d["y_train"][mtr]
        if train_per_class:
            keep = np.concatenate([np.flatnonzero(ytr == c)[:train_per_class] for c in cls])
            xtr, ytr = xtr[keep], ytr[keep]
        p = np.random.default_rng([seed, 17, t]).permutation(len(ytr))
        tasks.append({"id": t, "classes": cls.tolist(), "transform": None, "x_train": xtr[p], "y_train": ytr[p],
                      "x_val": d["x_val"][mva], "y_val": d["y_val"][mva]})
    return tasks


def _rotate(x: np.ndarray, deg: float) -> np.ndarray:
    """Nearest-neighbour rotation of 28x28 uint8 images about the centre (pure numpy, deterministic).

    KNOWN ARTIFACT (Team H, 2026-12-10, LOG 8ddf0cd0eb70): nearest-neighbour resampling leaves an angle-specific pixel
    fingerprint, so tasks only 5 degrees apart are separable from ONE image (TV >= 0.95 vs 0.41 with anti-aliased
    rotation). Results on rot_mode="nearest" streams overstate how separable rotation regimes are. Use
    rot_mode="smooth" for any claim about overlapping / compatible regimes."""
    n = len(x)
    img = x.reshape(n, 28, 28)
    th = np.deg2rad(deg)
    c, s = np.cos(th), np.sin(th)
    yy, xx = np.mgrid[0:28, 0:28].astype(float) - 13.5
    sx = c * xx + s * yy + 13.5
    sy = -s * xx + c * yy + 13.5
    xi, yi = np.rint(sx).astype(int), np.rint(sy).astype(int)
    ok = (xi >= 0) & (xi < 28) & (yi >= 0) & (yi < 28)
    out = np.zeros_like(img)
    out[:, ok] = img[:, yi[ok], xi[ok]]
    return out.reshape(n, 784)


def _rotate_smooth(x: np.ndarray, deg: float, bs: int = 4000) -> np.ndarray:
    """Anti-aliased rotation (4x bilinear upsample, bilinear rotate, 4x4 average-pool back to 28x28), uint8 output
    (Team H's control, dni/teams/H/rot_smooth.py). Deterministic on CPU with one thread."""
    import math
    import torch
    import torch.nn.functional as F
    th = math.radians(deg)
    c, s = math.cos(th), math.sin(th)
    A = torch.tensor([[c, -s, 0.0], [s, c, 0.0]]).unsqueeze(0)
    out = []
    for i in range(0, len(x), bs):
        t = torch.as_tensor(x[i:i + bs].reshape(-1, 1, 28, 28).astype(np.float32) / 255)
        t = F.interpolate(t, scale_factor=4, mode="bilinear", align_corners=False)
        g = F.affine_grid(A.expand(len(t), 2, 3), t.shape, align_corners=False)
        t = F.grid_sample(t, g, mode="bilinear", padding_mode="zeros", align_corners=False)
        out.append(np.clip(np.rint(F.avg_pool2d(t, 4).reshape(len(t), -1).numpy() * 255), 0, 255).astype(np.uint8))
    return np.concatenate(out) if out else np.zeros((0, 784), np.uint8)


def mnist_shift(seed: int = 0, n_tasks: int = 100, kind: str = "mix", per_task: int = 1000, val_per_task: int = 200,
                recur_prob: float = 0.0, recur_after: int = 50, rot_mode: str = "nearest") -> list:
    """Task t applies transform tau_t to a fresh sample of MNIST train (val: of MNIST validation). With recur_prob > 0
    a task after `recur_after` re-uses an earlier transform with that probability (recurrence / savings)."""
    d = _data("mnist")
    rng = np.random.default_rng([seed, 29])
    transforms: list = []
    tasks = []
    for t in range(n_tasks):
        if recur_prob and t >= recur_after and rng.random() < recur_prob:
            tr = transforms[int(rng.integers(0, len(transforms)))]
        else:
            k = kind if kind != "mix" else ("perm" if rng.random() < 0.5 else "rot")
            tr = ("perm", rng.permutation(784)) if k == "perm" else ("rot", float(rng.uniform(0, 360)))
            transforms.append(tr)
        itr = rng.choice(len(d["y_train"]), per_task, replace=False)
        iva = rng.choice(len(d["y_val"]), val_per_task, replace=False)

        rot = _rotate if rot_mode == "nearest" else _rotate_smooth

        def apply(x, tr=tr, rot=rot):
            return x[:, tr[1]] if tr[0] == "perm" else rot(x, tr[1])
        tasks.append({"id": t, "classes": list(range(10)), "transform": (tr[0], None if tr[0] == "perm" else tr[1]),
                      "transform_id": next(i for i, u in enumerate(transforms) if u is tr),
                      "x_train": apply(d["x_train"][itr]), "y_train": d["y_train"][itr],
                      "x_val": apply(d["x_val"][iva]), "y_val": d["y_val"][iva]})
    return tasks
