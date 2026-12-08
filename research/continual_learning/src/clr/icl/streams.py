"""ICL-specific stream generators (supplement clr.streams; deterministic in their seed, ground truth in meta).

* `clr_tasks`        raw (X_t, Y_t) task sequence for continual linear regression with KNOWN intrinsic rank r*:
                     inputs of task t lie in a random `task_rank`-dim subspace of a fixed r*-dim subspace U* of R^n,
                     targets y = x W* (+ noise). Optional geometric spectrum inside U* (condition number `cond`),
                     optional `late_novelty` (the span available to task t grows linearly with t so new directions
                     keep arriving until the last task: a long-horizon plasticity probe).
* `cmf_tasks`        Y_t = columns in a random s_t-dim subspace of a fixed r*-dim U* (+ noise) for CMF.
* `lowrank_stream`   `clr_tasks` wrapped as a clr Stream (train/test drawn from the same task subspace).
* `facts_stream`     clr.streams.random_facts re-export (capacity probe) — imported, not duplicated.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..core import Stream, Task


def _orth(r: np.random.Generator, n: int, k: int) -> np.ndarray:
    return np.linalg.qr(r.standard_normal((n, k)))[0][:, :k]


def clr_tasks(n_tasks: int = 1000, n: int = 64, k: int = 1, intrinsic_rank: int = 32, task_rank: int = 2,
              m: int = 4, noise_y: float = 0.0, noise_x: float = 0.0, cond: float = 1.0,
              late_novelty: bool = False, seed: int = 0, n_test: int = 0) -> dict:
    """Returns dict(X=[...], Y=[...], Xte, Yte, Wstar, Ustar, meta). Per-task X_t has rank min(m, task_rank) < n."""
    r = np.random.default_rng(seed)
    Ustar = _orth(r, n, intrinsic_rank)
    spec = np.geomspace(1.0, 1.0 / cond, intrinsic_rank) if cond > 1 else np.ones(intrinsic_rank)
    Wstar = r.standard_normal((n, k)) / np.sqrt(n)
    Xs, Ys, Xte, Yte, avail = [], [], [], [], []
    for t in range(n_tasks):
        if late_novelty:
            ra = int(np.clip(np.ceil(intrinsic_rank * (t + 1) / n_tasks), task_rank, intrinsic_rank))
        else:
            ra = intrinsic_rank
        G = _orth(r, ra, min(task_rank, ra))                       # task subspace inside the first ra dims of U*
        B = Ustar[:, :ra] @ (spec[:ra, None] * G)                  # n x task_rank (scaled)

        def draw(mm):
            x = r.standard_normal((mm, G.shape[1])) @ B.T
            y = x @ Wstar + noise_y * r.standard_normal((mm, k))
            if noise_x:
                x = x + noise_x * r.standard_normal(x.shape)
            return x, y
        x, y = draw(m)
        Xs.append(x); Ys.append(y)
        if n_test:
            xt, yt = draw(n_test)
            Xte.append(xt); Yte.append(yt)
        avail.append(ra)
    return {"X": Xs, "Y": Ys, "Xte": Xte, "Yte": Yte, "Wstar": Wstar, "Ustar": Ustar,
            "meta": {"n_tasks": n_tasks, "n": n, "k": k, "intrinsic_rank": intrinsic_rank, "task_rank": task_rank,
                     "m": m, "noise_y": noise_y, "noise_x": noise_x, "cond": cond, "late_novelty": late_novelty,
                     "seed": seed, "available_rank": avail}}


def cmf_tasks(n_tasks: int = 1000, n: int = 128, intrinsic_rank: int = 16, task_rank: tuple = (1, 3), cols: int = 5,
              noise: float = 0.0, seed: int = 0) -> dict:
    r = np.random.default_rng(seed)
    Ustar = _orth(r, n, intrinsic_rank)
    Ys = []
    for t in range(n_tasks):
        s = int(r.integers(task_rank[0], task_rank[1] + 1))
        B = Ustar @ _orth(r, intrinsic_rank, s)
        Y = B @ r.standard_normal((s, cols))
        if noise:
            Y = Y + noise * r.standard_normal(Y.shape)
        Ys.append(Y)
    return {"Y": Ys, "Ustar": Ustar, "meta": {"n_tasks": n_tasks, "n": n, "intrinsic_rank": intrinsic_rank,
                                              "task_rank": list(task_rank), "cols": cols, "noise": noise,
                                              "seed": seed}}


def lowrank_stream(n_tasks: int = 200, n: int = 64, k: int = 2, intrinsic_rank: int = 16, task_rank: int = 2,
                   n_train: int = 16, n_test: int = 64, noise_y: float = 0.0, noise_x: float = 0.0,
                   late_novelty: bool = False, cond: float = 1.0, seed: int = 0) -> Stream:
    d = clr_tasks(n_tasks, n, k, intrinsic_rank, task_rank, n_train, noise_y, noise_x, cond, late_novelty, seed,
                  n_test=n_test)
    tasks = [Task(t, "regression", d["X"][t], d["Y"][t], d["Xte"][t], d["Yte"][t],
                  meta={"available_rank": d["meta"]["available_rank"][t]}) for t in range(n_tasks)]
    return Stream(f"ICL-lowrank[T={n_tasks},n={n},r*={intrinsic_rank},tr={task_rank},ny={noise_y},nx={noise_x},"
                  f"late={int(late_novelty)}]", tasks, n, k, "regression",
                  meta={**d["meta"], "stage": "icl-1"})
