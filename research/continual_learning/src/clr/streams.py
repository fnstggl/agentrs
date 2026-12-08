"""Benchmark ladder, stages 1-4 (stages 5-6 causal worlds live in clr/worlds.py).

Each generator is deterministic in its seed and records ground truth in Task.meta / Stream.meta (for evaluators and
analysis only; learners never see meta). All streams support task recurrence; held-out tasks are flagged in
meta["heldout"] and are never trained when the stream is used with `split_heldout`.
"""
from __future__ import annotations

import dataclasses
from typing import Optional

import numpy as np

from .core import Stream, Task


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


# ---------------------------------------------------------------------------------------------------------------------
# Stage 1a: independent random facts (pure memorisation; capacity-limited by construction)
# ---------------------------------------------------------------------------------------------------------------------
def random_facts(n_tasks: int = 100, facts_per_task: int = 10, in_dim: int = 64, out_dim: int = 1,
                 seed: int = 0) -> Stream:
    """Task t holds `facts_per_task` random key->value pairs. Test set == training set (a fact is retained or not).
    Joint capacity of a linear readout over d generic features is d facts (theory/ T-capacity)."""
    r = _rng(seed)
    tasks = []
    for t in range(n_tasks):
        x = r.standard_normal((facts_per_task, in_dim))
        y = r.standard_normal((facts_per_task, out_dim))
        tasks.append(Task(t, "regression", x, y, x.copy(), y.copy(), meta={"facts": facts_per_task}))
    return Stream(f"S1a-facts[T={n_tasks},m={facts_per_task},d={in_dim}]", tasks, in_dim, out_dim, "regression",
                  meta={"stage": "1a", "seed": seed, "total_facts": n_tasks * facts_per_task})


# ---------------------------------------------------------------------------------------------------------------------
# Stage 1b: one global linear map, tasks = different input subspaces (fully compatible)
# ---------------------------------------------------------------------------------------------------------------------
def linear_subspaces(n_tasks: int = 100, in_dim: int = 64, out_dim: int = 4, sub_dim: int = 4, n_train: int = 64,
                     n_test: int = 128, noise: float = 0.05, seed: int = 0) -> Stream:
    r = _rng(seed)
    Wstar = r.standard_normal((in_dim, out_dim)) / np.sqrt(in_dim)
    tasks = []
    for t in range(n_tasks):
        U = np.linalg.qr(r.standard_normal((in_dim, sub_dim)))[0]
        def draw(n):
            x = r.standard_normal((n, sub_dim)) @ U.T * np.sqrt(in_dim / sub_dim)
            return x, x @ Wstar + noise * r.standard_normal((n, out_dim))
        xtr, ytr = draw(n_train)
        xte, yte = draw(n_test)
        tasks.append(Task(t, "regression", xtr, ytr, xte, yte, meta={"subspace": t}))
    return Stream(f"S1b-linsub[T={n_tasks},d={in_dim},k={sub_dim}]", tasks, in_dim, out_dim, "regression",
                  meta={"stage": "1b", "seed": seed, "noise": noise})


# ---------------------------------------------------------------------------------------------------------------------
# Stage 2: compatible and incompatible regression tasks with recurring mechanisms
# ---------------------------------------------------------------------------------------------------------------------
def mechanism_regression(n_tasks: int = 100, in_dim: int = 16, out_dim: int = 2, n_mech: int = 5,
                         context: str = "onehot", n_train: int = 64, n_test: int = 128, noise: float = 0.05,
                         seed: int = 0) -> Stream:
    """Each task uses one of `n_mech` linear mechanisms W_k (tasks recur). Inputs share one distribution, so two tasks
    with different mechanisms are incompatible unless the context identifies the mechanism.
    context: "onehot" (mechanism one-hot appended to x), "code" (random 8-d code of the mechanism), "none"
    (contradictory stream: the joint optimum is a compromise; reported separately, never as forgetting)."""
    r = _rng(seed)
    Ws = [r.standard_normal((in_dim, out_dim)) / np.sqrt(in_dim) for _ in range(n_mech)]
    codes = r.standard_normal((n_mech, 8))
    ctx_dim = {"onehot": n_mech, "code": 8, "none": 0}[context]
    seq = r.integers(0, n_mech, n_tasks)
    tasks = []
    for t in range(n_tasks):
        k = int(seq[t])
        def draw(n):
            x = r.standard_normal((n, in_dim))
            y = x @ Ws[k] + noise * r.standard_normal((n, out_dim))
            if context == "onehot":
                c = np.zeros((n, n_mech)); c[:, k] = 1.0
                x = np.concatenate([x, c], 1)
            elif context == "code":
                x = np.concatenate([x, np.repeat(codes[k][None], n, 0)], 1)
            return x, y
        xtr, ytr = draw(n_train)
        xte, yte = draw(n_test)
        tasks.append(Task(t, "regression", xtr, ytr, xte, yte, meta={"mechanism": k}))
    return Stream(f"S2-mech[T={n_tasks},K={n_mech},ctx={context}]", tasks, in_dim + ctx_dim, out_dim, "regression",
                  meta={"stage": "2", "seed": seed, "sequence": seq.tolist(), "context": context})


# ---------------------------------------------------------------------------------------------------------------------
# Stage 3: nonlinear compositional functions with shared mechanisms; unseen combinations held out
# ---------------------------------------------------------------------------------------------------------------------
class _RandomMLP:
    def __init__(self, r: np.random.Generator, in_dim: int, hidden: int, out_dim: int):
        self.W1 = r.standard_normal((in_dim, hidden)) * (1.5 / np.sqrt(in_dim))
        self.b1 = r.standard_normal(hidden) * 0.5
        self.W2 = r.standard_normal((hidden, out_dim)) / np.sqrt(hidden)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.tanh(x @ self.W1 + self.b1) @ self.W2


def compositional_nonlinear(n_tasks: int = 100, in_dim: int = 8, out_dim: int = 2, n_mech: int = 8,
                            k_active: int = 2, n_train: int = 64, n_test: int = 128, noise: float = 0.02,
                            n_heldout: int = 20, descriptor: bool = True, seed: int = 0) -> Stream:
    """y = sum_m c_t[m] g_m(x) + noise, g_m fixed random tanh MLPs ("mechanisms"), c_t sparse (k_active non-zeros
    with random signs/magnitudes). With descriptor=True the learner sees [x, c_t] (the objective is specified, as for
    a goal-conditioned agent): the joint target f(x, c) = c^T G(x) is stationary, so a perfect cumulative learner
    can solve unseen combinations zero-shot. `n_heldout` extra tasks (meta heldout=True) use combinations never used
    in training tasks and are appended at the end."""
    r = _rng(seed)
    mechs = [_RandomMLP(r, in_dim, 32, out_dim) for _ in range(n_mech)]
    import itertools
    combos = list(itertools.combinations(range(n_mech), k_active))
    r.shuffle(combos)
    held = combos[:max(1, min(n_heldout, len(combos) // 4))]
    train_combos = combos[len(held):]
    tasks = []

    def make(t: int, combo, heldout: bool) -> Task:
        c = np.zeros(n_mech)
        c[list(combo)] = r.choice([-1.0, 1.0], len(combo)) * r.uniform(0.5, 1.5, len(combo))
        def draw(n):
            x = r.standard_normal((n, in_dim))
            y = sum(c[m] * mechs[m](x) for m in combo) + noise * r.standard_normal((n, out_dim))
            xin = np.concatenate([x, np.repeat(c[None], n, 0)], 1) if descriptor else x
            return xin, y
        xtr, ytr = draw(n_train)
        xte, yte = draw(n_test)
        return Task(t, "regression", xtr, ytr, xte, yte,
                    meta={"combo": list(map(int, combo)), "coef": c.tolist(), "heldout": heldout})

    for t in range(n_tasks):
        tasks.append(make(t, train_combos[r.integers(len(train_combos))], False))
    for j, combo in enumerate(held[:n_heldout]):
        tasks.append(make(n_tasks + j, combo, True))
    return Stream(f"S3-comp[T={n_tasks},M={n_mech},k={k_active},desc={int(descriptor)}]", tasks,
                  in_dim + (n_mech if descriptor else 0), out_dim, "regression",
                  meta={"stage": "3", "seed": seed, "n_train_tasks": n_tasks, "n_heldout": len(held[:n_heldout])})


# ---------------------------------------------------------------------------------------------------------------------
# Classification streams (accuracy -> percentage points for the acceptance criteria)
# ---------------------------------------------------------------------------------------------------------------------
def gaussian_class_incremental(n_tasks: int = 50, classes_per_task: int = 2, in_dim: int = 32,
                               clusters_per_class: int = 3, n_train: int = 60, n_test: int = 100,
                               spread: float = 0.6, seed: int = 0) -> Stream:
    """Class-incremental: task t introduces `classes_per_task` new classes (each a mixture of Gaussian clusters, so
    classes are not linearly separable in general). Test set of task t holds only its own classes, but predictions are
    over ALL classes (single head, no task id): this is the hard, task-agnostic setting."""
    r = _rng(seed)
    n_classes = n_tasks * classes_per_task
    centers = r.standard_normal((n_classes, clusters_per_class, in_dim))
    tasks = []
    for t in range(n_tasks):
        cls = list(range(t * classes_per_task, (t + 1) * classes_per_task))
        def draw(n):
            y = r.choice(cls, n)
            k = r.integers(0, clusters_per_class, n)
            x = centers[y, k] + spread * r.standard_normal((n, in_dim))
            return x, y
        xtr, ytr = draw(n_train)
        xte, yte = draw(n_test)
        tasks.append(Task(t, "classification", xtr, ytr, xte, yte, n_classes=n_classes, meta={"classes": cls}))
    return Stream(f"CI-gauss[T={n_tasks},c={classes_per_task},d={in_dim}]", tasks, in_dim, n_classes,
                  "classification", meta={"stage": "1-4 cls", "seed": seed})


def digits_permuted(n_tasks: int = 20, seed: int = 0, test_frac: float = 0.3) -> Stream:
    """Domain-incremental permuted sklearn-digits (real 8x8 images, offline). Same 10 classes in every task."""
    from sklearn.datasets import load_digits
    X, y = load_digits(return_X_y=True)
    X = X / 16.0
    r = _rng(seed)
    order = r.permutation(len(X))
    n_te = int(len(X) * test_frac)
    te, tr = order[:n_te], order[n_te:]
    tasks = []
    for t in range(n_tasks):
        p = np.arange(64) if t == 0 else r.permutation(64)
        tasks.append(Task(t, "classification", X[tr][:, p], y[tr], X[te][:, p], y[te], n_classes=10,
                          meta={"perm": p.tolist()}))
    return Stream(f"DI-digits-perm[T={n_tasks}]", tasks, 64, 10, "classification", meta={"seed": seed})


def digits_split(seed: int = 0, test_frac: float = 0.3) -> Stream:
    """Class-incremental split digits: 5 tasks of 2 classes, single head over 10 classes."""
    from sklearn.datasets import load_digits
    X, y = load_digits(return_X_y=True)
    X = X / 16.0
    r = _rng(seed)
    tasks = []
    for t in range(5):
        idx = np.where((y == 2 * t) | (y == 2 * t + 1))[0]
        idx = r.permutation(idx)
        n_te = int(len(idx) * test_frac)
        tasks.append(Task(t, "classification", X[idx[n_te:]], y[idx[n_te:]], X[idx[:n_te]], y[idx[:n_te]],
                          n_classes=10, meta={"classes": [2 * t, 2 * t + 1]}))
    return Stream("CI-digits-split", tasks, 64, 10, "classification", meta={"seed": seed})


# ---------------------------------------------------------------------------------------------------------------------
# Stage 4: remove task boundaries (blurry, drifting task-free stream)
# ---------------------------------------------------------------------------------------------------------------------
def blur(stream: Stream, frac: float = 0.2, seed: int = 0) -> Stream:
    """Move `frac` of each task's training samples into the previous and next tasks (half each), so the stream drifts
    without sharp boundaries. Use with core.TASK_FREE so the learner gets neither ids nor end_task calls."""
    r = _rng(seed)
    T = len(stream.tasks)
    xs = [list(t.x_train) for t in stream.tasks]
    ys = [list(t.y_train) for t in stream.tasks]
    for t, task in enumerate(stream.tasks):
        n = len(task.x_train)
        k = int(n * frac / 2)
        idx = r.permutation(n)
        if t > 0:
            for i in idx[:k]:
                xs[t - 1].append(task.x_train[i]); ys[t - 1].append(task.y_train[i])
        if t < T - 1:
            for i in idx[k:2 * k]:
                xs[t + 1].append(task.x_train[i]); ys[t + 1].append(task.y_train[i])
    tasks = []
    for t, task in enumerate(stream.tasks):
        tasks.append(dataclasses.replace(task, x_train=np.array(xs[t]), y_train=np.array(ys[t])))
    return Stream(stream.name + f"+blur{frac}", tasks, stream.in_dim, stream.out_dim, stream.kind,
                  meta={**stream.meta, "blur": frac})


def split_heldout(stream: Stream) -> tuple[Stream, list[Task]]:
    """Separate held-out tasks (meta heldout=True): they are evaluated, never trained."""
    train = [t for t in stream.tasks if not t.meta.get("heldout")]
    held = [t for t in stream.tasks if t.meta.get("heldout")]
    return Stream(stream.name, train, stream.in_dim, stream.out_dim, stream.kind, stream.meta), held
