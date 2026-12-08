"""Core contracts of the CLR research package: tasks, streams, learners, settings and the evaluation loop.

Everything a learning rule needs to plug in is the `Learner` protocol. Everything a benchmark needs to provide is a
`Stream` of `Task`s. The `run_stream` loop records the full performance matrix R[t, i] (performance on task i after
training through task t, for every task, seen and unseen) plus per-task learning curves, and never shows a learner
information its `Setting` forbids (task identity, boundaries).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import time
from typing import Any, Callable, Iterator, Optional, Protocol, Sequence

import numpy as np

Array = np.ndarray


# ---------------------------------------------------------------------------------------------------------------------
# Tasks and streams
# ---------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class Task:
    """One task: a training set, a held-out test set and a scoring rule (higher is better).

    `kind` is "regression" (score = 1 - MSE / Var(y_test), i.e. R^2 clipped below at `score_floor`) or
    "classification" (Y holds int labels; score = accuracy). `meta` carries generator ground truth (mechanism ids,
    seeds) that only evaluators and analyses may read — never a learner.
    """

    task_id: int
    kind: str
    x_train: Array
    y_train: Array
    x_test: Array
    y_test: Array
    n_classes: int = 0
    meta: dict = dataclasses.field(default_factory=dict)
    score_floor: float = -1.0

    def score(self, pred: Array) -> float:
        return score(self.kind, pred, self.y_test, self.score_floor)

    def train_batches(self, batch_size: int, rng: np.random.Generator, epochs: int = 1) -> Iterator[tuple[Array, Array]]:
        n = len(self.x_train)
        for _ in range(epochs):
            order = rng.permutation(n)
            for s in range(0, n, batch_size):
                idx = order[s:s + batch_size]
                yield self.x_train[idx], self.y_train[idx]


def score(kind: str, pred: Array, y: Array, floor: float = -1.0) -> float:
    if kind == "classification":
        lab = pred if pred.ndim == 1 else pred.argmax(axis=1)
        return float((lab == y).mean())
    y2 = y.reshape(len(y), -1)
    p2 = pred.reshape(len(pred), -1)
    var = float(((y2 - y2.mean(axis=0)) ** 2).mean())
    mse = float(((p2 - y2) ** 2).mean())
    return max(floor, 1.0 - mse / max(var, 1e-12))


@dataclasses.dataclass
class Stream:
    """A sequence of tasks plus the facts needed to build learners (input/output sizes) and provenance."""

    name: str
    tasks: list[Task]
    in_dim: int
    out_dim: int
    kind: str
    meta: dict = dataclasses.field(default_factory=dict)

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(self.name.encode())
        for t in self.tasks:
            for a in (t.x_train, t.y_train, t.x_test, t.y_test):
                h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()[:16]


# ---------------------------------------------------------------------------------------------------------------------
# Settings: what the learner is allowed to know
# ---------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class Setting:
    """Information available to the learner.

    task_id_train: learner receives the task id with training batches.
    task_id_test:  learner receives the task id at prediction time (ORACLE ROUTING — never report as end-to-end).
    boundaries:    learner is told when a task ends (end_task called); False = task-free stream.
    """

    task_id_train: bool = False
    task_id_test: bool = False
    boundaries: bool = True

    @property
    def label(self) -> str:
        if self.task_id_test:
            return "oracle-task-id"
        if self.boundaries:
            return "task-agnostic-test/boundaries-known"
        return "task-free"


TASK_FREE = Setting(False, False, False)
BOUNDARIES = Setting(False, False, True)
ORACLE = Setting(True, True, True)


# ---------------------------------------------------------------------------------------------------------------------
# Learner protocol
# ---------------------------------------------------------------------------------------------------------------------
class Learner(Protocol):
    name: str

    def observe(self, x: Array, y: Array, task_id: Optional[int] = None) -> None:
        """One training step on a batch (online: the learner may keep what it is allowed to keep)."""

    def end_task(self, task_id: Optional[int] = None) -> None:
        """Called at a task boundary only when the setting has boundaries."""

    def predict(self, x: Array, task_id: Optional[int] = None) -> Array:
        """Regression: (n, out_dim). Classification: (n, n_classes) scores or (n,) labels."""

    def state_dict(self) -> dict:
        """Everything that persists across a process restart (numpy arrays / python scalars / small configs)."""

    def load_state_dict(self, sd: dict) -> None:
        ...

    def resources(self) -> dict:
        """n_params_total, n_params_active (per prediction), persistent_bytes (incl. any stored data),
        stored_samples, train_flops (estimate, cumulative), notes."""


class BaseLearner:
    """Convenience base: no-op boundaries, resource accounting helpers."""

    name = "base"

    def __init__(self) -> None:
        self.train_flops = 0.0
        self.n_observed = 0

    def end_task(self, task_id: Optional[int] = None) -> None:
        return None

    def resources(self) -> dict:
        return {"n_params_total": 0, "n_params_active": 0, "persistent_bytes": 0, "stored_samples": 0,
                "train_flops": self.train_flops}


def nbytes_of(obj: Any) -> int:
    """Bytes of all numpy arrays / torch tensors reachable in a (nested) state dict."""
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    try:
        import torch
        if isinstance(obj, torch.Tensor):
            return int(obj.numel() * obj.element_size())
    except Exception:  # pragma: no cover
        pass
    if isinstance(obj, dict):
        return sum(nbytes_of(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(nbytes_of(v) for v in obj)
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# Evaluation loop
# ---------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class RunConfig:
    batch_size: int = 32
    epochs: int = 1
    eval_every: int = 1           # evaluate the full matrix after every `eval_every` tasks (and always after the last)
    curve_points: int = 8         # points on each task's within-task learning curve (plasticity / adaptation speed)
    seed: int = 0
    eval_unseen: bool = True      # also score tasks not yet trained (forward transfer / zero-shot)
    max_eval: int = 0             # cap test samples per task at eval time (0 = all)


@dataclasses.dataclass
class RunResult:
    learner: str
    stream: str
    setting: str
    R: Array                      # (T_eval, T) performance matrix; row k = after task eval_rows[k]
    eval_rows: list[int]
    curves: list[list[float]]     # per task: score on that task at curve_points within its training
    resources: list[dict]         # after each evaluated row
    wall_s: float
    meta: dict

    def to_json(self) -> dict:
        d = dataclasses.asdict(self)
        d["R"] = self.R.tolist()
        return d


def _predict_scores(learner: Learner, task: Task, setting: Setting, max_eval: int) -> float:
    x = task.x_test if not max_eval else task.x_test[:max_eval]
    tid = task.task_id if setting.task_id_test else None
    pred = learner.predict(x, task_id=tid)
    if max_eval:
        sub = dataclasses.replace(task, x_test=x, y_test=task.y_test[:max_eval])
        return sub.score(pred)
    return task.score(pred)


def run_stream(learner: Learner, stream: Stream, setting: Setting, cfg: RunConfig,
               on_row: Optional[Callable[[int, Array], None]] = None) -> RunResult:
    rng = np.random.default_rng(cfg.seed)
    T = len(stream.tasks)
    rows: list[Array] = []
    eval_rows: list[int] = []
    curves: list[list[float]] = []
    res: list[dict] = []
    t0 = time.time()
    for t, task in enumerate(stream.tasks):
        tid_train = task.task_id if setting.task_id_train else None
        batches = list(task.train_batches(cfg.batch_size, rng, cfg.epochs))
        marks = set(np.unique(np.linspace(0, len(batches), cfg.curve_points + 1).astype(int)[1:] - 1).tolist())
        curve = [_predict_scores(learner, task, setting, cfg.max_eval)]
        for b, (xb, yb) in enumerate(batches):
            learner.observe(xb, yb, task_id=tid_train)
            if b in marks:
                curve.append(_predict_scores(learner, task, setting, cfg.max_eval))
        curves.append(curve)
        if setting.boundaries:
            learner.end_task(tid_train)
        if (t + 1) % cfg.eval_every == 0 or t == T - 1:
            row = np.full(T, np.nan)
            for i, ti in enumerate(stream.tasks):
                if i > t and not cfg.eval_unseen:
                    continue
                row[i] = _predict_scores(learner, ti, setting, cfg.max_eval)
            rows.append(row)
            eval_rows.append(t)
            res.append(learner.resources())
            if on_row is not None:
                on_row(t, row)
    return RunResult(learner=getattr(learner, "name", type(learner).__name__), stream=stream.name,
                     setting=setting.label, R=np.vstack(rows), eval_rows=eval_rows, curves=curves, resources=res,
                     wall_s=time.time() - t0, meta={"cfg": dataclasses.asdict(cfg), "stream_fp": stream.fingerprint()})


def save_result(result: RunResult, path: str) -> None:
    with open(path, "w") as f:
        json.dump(result.to_json(), f)
