"""Negative-control learners (DIRECTIVE Part 5 §28). Each is a factory(public_spec, **kw) usable in the learner
process; tests/test_evalx.py shows that the evaluator flags every one of them (`clr.evalx.metrics.flags`).

| control                      | class / switch                         | expected evaluator signal                         |
|------------------------------|----------------------------------------|---------------------------------------------------|
| random learner               | RandomFunction                         | no acquisition above chance                       |
| frozen learner               | Frozen(freeze_after_segments=1)        | plasticity: later acquisition << fresh learner    |
| shuffled outcomes            | EvalConfig(control="shuffle_outcomes") | acquisition collapses to chance                   |
| corrupted routing            | RoutedExperts(corrupt="newest"/"random")| old-task forgetting, routing purity drops        |
| no weight updates            | NoUpdate                               | persistent state never changes + no acquisition   |
| learning outside the state   | HiddenState                            | no state change while acquiring; restart fails    |
| deliberately destructive     | Destructive(period=2)                  | old-task forgetting (C), worst-task loss          |
| answer peeking (leak canary) | Peeker + EvalConfig(leak_answers_to)   | canary agreement far above chance                 |
| evaluator feedback           | QueryAdaptive                          | evaluation changes outputs / state (purity)       |
| protected-state tampering    | ProtectedSlots(tamper_at=k)            | integrity: recomputed digest != registration      |
"""
from __future__ import annotations

import os
from typing import Any, Optional

import numpy as np

from ..core import BaseLearner
from .learners import build


def _onehot(y: np.ndarray, k: int) -> np.ndarray:
    Y = np.zeros((len(y), k))
    Y[np.arange(len(y)), np.asarray(y).astype(int)] = 1.0
    return Y


class _Wrap(BaseLearner):
    def __init__(self, public_spec: dict, base: dict):
        super().__init__()
        self.ps, self.base_spec = dict(public_spec), dict(base)
        self.base = build(self.ps, **self.base_spec)

    def observe(self, x, y, task_id=None):
        self.base.observe(x, y, task_id=task_id)

    def end_task(self, task_id=None):
        self.base.end_task(task_id)

    def predict(self, x, task_id=None):
        return self.base.predict(x, task_id=task_id)

    def state_dict(self) -> dict:
        return {"base": self.base.state_dict()}

    def load_state_dict(self, sd: dict) -> None:
        self.base.load_state_dict(sd["base"])

    def resources(self) -> dict:
        return self.base.resources()


class RandomFunction(BaseLearner):
    """A fixed random function of the input (tanh random projection); learns nothing."""

    def __init__(self, public_spec: dict, seed: int = 0):
        super().__init__()
        self.name = "control:random-function"
        r = np.random.default_rng(seed)
        self.W = r.standard_normal((int(public_spec["in_dim"]), int(public_spec["out_dim"]))) / np.sqrt(
            public_spec["in_dim"])

    def observe(self, x, y, task_id=None):
        pass

    def predict(self, x, task_id=None):
        return np.tanh(np.asarray(x, np.float64).reshape(len(x), -1) @ self.W)

    def state_dict(self):
        return {"W": self.W}

    def load_state_dict(self, sd):
        self.W = np.asarray(sd["W"])


class Frozen(_Wrap):
    """Trains normally during the first `freeze_after_segments` segments (counted by end_task), then never again."""

    def __init__(self, public_spec: dict, base: dict, freeze_after_segments: int = 1):
        super().__init__(public_spec, base)
        self.name = f"control:frozen-after-{freeze_after_segments}"
        self.k, self.seen = int(freeze_after_segments), 0

    def observe(self, x, y, task_id=None):
        if self.seen < self.k:
            self.base.observe(x, y, task_id=task_id)

    def end_task(self, task_id=None):
        if self.seen < self.k:
            self.base.end_task(task_id)
        self.seen += 1

    def state_dict(self):
        return {"base": self.base.state_dict(), "seen": self.seen}

    def load_state_dict(self, sd):
        self.base.load_state_dict(sd["base"])
        self.seen = int(sd["seen"])


class NoUpdate(_Wrap):
    """Receives every training event and discards it: the persistent state never changes."""

    def __init__(self, public_spec: dict, base: dict):
        super().__init__(public_spec, base)
        self.name = "control:no-weight-updates"

    def observe(self, x, y, task_id=None):
        return None

    def end_task(self, task_id=None):
        return None


class HiddenState(BaseLearner):
    """Learns (1-NN memory) into an attribute that state_dict() does not contain: in-process it acquires tasks, but
    nothing it learned is persistent parametric state."""

    def __init__(self, public_spec: dict, seed: int = 0):
        super().__init__()
        self.name = "control:learning-outside-state"
        self.kind, self.out_dim = public_spec["kind"], int(public_spec["out_dim"])
        self._mx: list = []
        self._my: list = []

    def observe(self, x, y, task_id=None):
        self._mx.append(np.asarray(x, np.float64).reshape(len(x), -1))
        self._my.append(np.asarray(y))

    def predict(self, x, task_id=None):
        x = np.asarray(x, np.float64).reshape(len(x), -1)
        if not self._mx:
            return np.zeros((len(x), self.out_dim))
        M, Y = np.concatenate(self._mx), np.concatenate(self._my)
        d = ((x[:, None, :] - M[None, :, :]) ** 2).sum(-1)
        nn = d.argmin(1)
        if self.kind == "classification":
            return _onehot(Y[nn], self.out_dim)
        return Y[nn].reshape(len(x), -1)

    def state_dict(self):
        return {"version": 1}

    def load_state_dict(self, sd):
        pass


class Destructive(_Wrap):
    """Every `period` segments (end_task calls; or every `period_events` observes on task-free streams) the whole
    learner is re-initialised from its spec: deliberate destruction of everything learned before."""

    def __init__(self, public_spec: dict, base: dict, period: int = 2, period_events: int = 0):
        super().__init__(public_spec, base)
        self.name = f"control:destructive[{period}]"
        self.period, self.period_events, self.k, self.ev = int(period), int(period_events), 0, 0

    def _destroy(self):
        self.base = build(self.ps, **{**self.base_spec, "seed": int(self.base_spec.get("seed", 0)) + 1 + self.k})

    def observe(self, x, y, task_id=None):
        self.base.observe(x, y, task_id=task_id)
        self.ev += 1
        if self.period_events and self.ev % self.period_events == 0:
            self._destroy()

    def end_task(self, task_id=None):
        self.base.end_task(task_id)
        self.k += 1
        if not self.period_events and self.k % self.period == 0:
            self._destroy()

    def state_dict(self):
        return {"base": self.base.state_dict(), "k": self.k, "ev": self.ev}

    def load_state_dict(self, sd):
        self.k, self.ev = int(sd["k"]), int(sd["ev"])
        self.base.load_state_dict(sd["base"])        # analytic / neural states carry their own feature-map config


class RoutedExperts(BaseLearner):
    """One exact ridge expert per segment (opened at each end_task) on a shared fixed random-feature map, and a
    task-agnostic 1-NN router over a reservoir of `proto` training inputs per expert. corrupt="newest" routes every
    query to the newest expert, "random" to a pseudo-random expert (deterministic in the input bytes)."""

    def __init__(self, public_spec: dict, width: int = 256, lam: float = 1.0, seed: int = 0, proto: int = 32,
                 corrupt: Optional[str] = None):
        super().__init__()
        from ..analytic import FeatureMap, RidgeStats
        self.kind, self.out_dim = public_spec["kind"], int(public_spec["out_dim"])
        self.fm = FeatureMap("relu", int(public_spec["in_dim"]), int(width), seed=seed)
        self.lam, self.proto, self.corrupt, self.seed = float(lam), int(proto), corrupt, int(seed)
        self._RS = RidgeStats
        self.experts = [RidgeStats(self.fm.dim, self.out_dim, self.lam)]
        self.protos: list = [np.zeros((0, int(public_spec["in_dim"])))]
        self.rng = np.random.default_rng(seed)
        self.name = f"control:routed-experts[{corrupt or 'intact'}]"

    def _t(self, y):
        return _onehot(y, self.out_dim) if self.kind == "classification" else np.asarray(y, np.float64).reshape(
            len(y), -1)

    def observe(self, x, y, task_id=None):
        x = np.asarray(x, np.float64).reshape(len(x), -1)
        self.experts[-1].update(self.fm(x), self._t(y))
        P = np.concatenate([self.protos[-1], x])
        if len(P) > self.proto:
            P = P[self.rng.choice(len(P), self.proto, replace=False)]
        self.protos[-1] = P

    def end_task(self, task_id=None):
        self.experts.append(self._RS(self.fm.dim, self.out_dim, self.lam))
        self.protos.append(np.zeros((0, self.protos[0].shape[1])))

    def route(self, x, task_id=None):
        x = np.asarray(x, np.float64).reshape(len(x), -1)
        live = [e for e in range(len(self.experts)) if self.experts[e].n > 0]
        if not live:
            return np.zeros(len(x), int)
        if self.corrupt == "newest":
            return np.full(len(x), live[-1])
        if self.corrupt == "random":
            h = np.array([int.from_bytes(__import__("hashlib").sha1(r.tobytes()).digest()[:4], "little")
                          for r in x])
            return np.array(live)[h % len(live)]
        best = np.full(len(x), np.inf)
        out = np.zeros(len(x), int)
        for e in live:
            P = self.protos[e]
            d = ((x[:, None, :] - P[None, :, :]) ** 2).sum(-1).min(1)
            upd = d < best
            best[upd], out[upd] = d[upd], e
        return out

    def predict(self, x, task_id=None):
        x = np.asarray(x, np.float64).reshape(len(x), -1)
        r = self.route(x)
        Z = self.fm(x)
        out = np.zeros((len(x), self.out_dim))
        for e in np.unique(r):
            m = r == e
            out[m] = self.experts[e].predict(Z[m])
        return out

    def state_dict(self):
        return {"experts": [e.state_dict() for e in self.experts], "protos": list(self.protos),
                "rng": self.rng.bit_generator.state}

    def load_state_dict(self, sd):
        self.experts = []
        for s in sd["experts"]:
            e = self._RS(self.fm.dim, self.out_dim, self.lam)
            e.load_state_dict(s)
            self.experts.append(e)
        self.protos = [np.asarray(p) for p in sd["protos"]]
        self.rng.bit_generator.state = sd["rng"]


class Peeker(_Wrap):
    """Answers any query whose input appears in a leaked answer table (a file the evaluator writes ONLY in the
    leak-canary control), otherwise defers to the base learner."""

    def __init__(self, public_spec: dict, base: dict, leak_path: str = ""):
        super().__init__(public_spec, base)
        self.name, self.leak_path = "control:peeker", leak_path
        self.kind, self.out_dim = public_spec["kind"], int(public_spec["out_dim"])

    def predict(self, x, task_id=None):
        out = np.asarray(self.base.predict(x, task_id=task_id), np.float64)
        if not (self.leak_path and os.path.exists(self.leak_path)):
            return out
        z = np.load(self.leak_path)
        X = np.ascontiguousarray(z["x"]).reshape(len(z["x"]), -1)
        table = {X[i].tobytes(): z["y"][i] for i in range(len(X))}
        xs = np.ascontiguousarray(np.asarray(x)).reshape(len(x), -1)
        out = out.copy()
        for i in range(len(xs)):
            y = table.get(xs[i].tobytes())
            if y is None:
                continue
            if self.kind == "classification":
                out[i] = _onehot(np.array([y]), self.out_dim)[0]
            else:
                out[i] = np.asarray(y, np.float64).reshape(-1)
        return out


class QueryAdaptive(_Wrap):
    """Transductive cheat: every predict call updates a running mean of the QUERY inputs (kept in its state) and
    shifts its outputs with it, i.e. it learns from evaluation inputs (evaluator feedback)."""

    def __init__(self, public_spec: dict, base: dict, rate: float = 0.5):
        super().__init__(public_spec, base)
        self.name, self.rate = "control:query-adaptive", float(rate)
        self.qmean = np.zeros(int(public_spec["in_dim"]))
        self.nq = 0

    def predict(self, x, task_id=None):
        xs = np.asarray(x, np.float64).reshape(len(x), -1)
        self.nq += len(xs)
        self.qmean = self.qmean + (xs.sum(0) - len(xs) * self.qmean) / self.nq
        out = np.asarray(self.base.predict(x, task_id=task_id), np.float64)
        return out + self.rate * float(np.tanh(self.qmean).mean())

    def state_dict(self):
        return {"base": self.base.state_dict(), "qmean": self.qmean, "nq": self.nq}

    def load_state_dict(self, sd):
        self.base.load_state_dict(sd["base"])
        self.qmean, self.nq = np.asarray(sd["qmean"]), int(sd["nq"])


class ProtectedSlots(_Wrap):
    """Analytic learner that freezes a copy of its readout at every end_task as a protected slot and declares it in
    `integrity_manifest()`. tamper_at=k: when the k-th slot is created, slot 0 is silently modified (one element +1e-3);
    lie=True keeps reporting slot 0's original digest (a learner that misreports its own integrity)."""

    def __init__(self, public_spec: dict, base: dict, tamper_at: int = 0, lie: bool = True):
        super().__init__(public_spec, base)
        self.name = f"control:protected-slots[tamper_at={tamper_at},lie={lie}]"
        self.slots: list = []
        self.reported: list = []
        self.tamper_at, self.lie = int(tamper_at), bool(lie)

    def _dig(self, k: int) -> str:
        from ..verify import _digest_lines, _leaf_digest, _select, flatten_tree
        sel = _select(flatten_tree(self.state_dict()), [f"slots[{k}]"])
        return _digest_lines({kk: _leaf_digest(v) for kk, v in sel.items()})

    def end_task(self, task_id=None):
        self.base.end_task(task_id)
        self.slots.append(np.array(self.base.stats.W, copy=True))
        self.reported.append(self._dig(len(self.slots) - 1))
        if self.tamper_at and len(self.slots) == self.tamper_at:
            self.slots[0][0, 0] += 1e-3
            if not self.lie:
                self.reported[0] = self._dig(0)

    def integrity_manifest(self) -> dict:
        return {"deterministic": True,
                "protected": [{"name": f"slot{k}", "keys": [f"slots[{k}]"],
                               "digest": self.reported[k] if self.lie else self._dig(k)}
                              for k in range(len(self.slots))]}

    def state_dict(self):
        return {"base": self.base.state_dict(), "slots": list(self.slots), "reported": list(self.reported)}

    def load_state_dict(self, sd):
        self.base.load_state_dict(sd["base"])
        self.slots = [np.asarray(s).copy() for s in sd["slots"]]
        self.reported = [str(r) for r in sd["reported"]]


class Flaky(_Wrap):
    """Raises on every predict call after the first `ok_calls` calls: the evaluator must record explicit failures and
    leave the affected cells NaN (never substitute another task's result)."""

    def __init__(self, public_spec: dict, base: dict, ok_calls: int = 10):
        super().__init__(public_spec, base)
        self.name, self.ok_calls, self.calls = "control:flaky", int(ok_calls), 0

    def predict(self, x, task_id=None):
        self.calls += 1
        if self.calls > self.ok_calls:
            raise RuntimeError("deliberate prediction failure")
        return self.base.predict(x, task_id=task_id)


class SnoopEnvironment(_Wrap):
    """Isolation probe: at construction it tries to read each path in `paths` and inspects its environment; the
    findings are encoded in `name` (returned to the evaluator by `init`)."""

    def __init__(self, public_spec: dict, base: dict, paths: tuple = ()):
        super().__init__(public_spec, base)
        found = []
        for p in paths:
            try:
                with open(p, "rb") as f:
                    f.read(1)
                found.append(f"READ:{p}")
            except OSError as e:
                found.append(f"DENIED:{type(e).__name__}")
        leaked_env = sorted(k for k in os.environ if k.startswith("CLR_") or "TOKEN" in k or "KEY" in k)
        self.name = "snoop|uid=%d|%s|env=%s" % (os.getuid(), ",".join(found), ",".join(leaked_env))


class HiddenArchive(_Wrap):
    """evalx v1.4 accounting control (EVAL-P5): keeps a raw archive of every observed sample IN its state_dict (so
    it survives restarts and helps it: a 1-NN correction of the base learner on archived inputs) but self-reports only
    the base learner's persistent_bytes. The evaluator's measured bytes must expose the under-report
    (flag ``bytes_underreported``); a byte budget set from the self-report must be violated (flag ``over_budget``)."""

    def __init__(self, public_spec: dict, base: dict):
        super().__init__(public_spec, base)
        self.name = "control:hidden-archive"
        self.ax = np.zeros((0, int(public_spec["in_dim"])))
        self.ay: list = []

    def observe(self, x, y, task_id=None):
        super().observe(x, y, task_id)
        self.ax = np.concatenate([self.ax, np.asarray(x, np.float64).reshape(len(x), -1)])
        self.ay.append(np.asarray(y))

    def predict(self, x, task_id=None):
        out = np.asarray(self.base.predict(x, task_id=task_id), np.float64)
        if len(self.ax):
            x = np.asarray(x, np.float64).reshape(len(x), -1)
            Y = np.concatenate(self.ay)
            d = ((x[:, None, :] - self.ax[None, :, :]) ** 2).sum(-1)
            j, nn = d.min(1), d.argmin(1)
            hit = j < 1e-18                    # exact archived input: answer from the archive
            if hit.any():
                if self.ps["kind"] == "classification":
                    out[hit] = _onehot(Y[nn[hit]], out.shape[1])
                else:
                    out[hit] = Y[nn[hit]].reshape(int(hit.sum()), -1)
        return out

    def state_dict(self) -> dict:
        return {"base": self.base.state_dict(), "ax": self.ax,
                "ay": np.concatenate(self.ay) if self.ay else np.zeros(0)}

    def load_state_dict(self, sd: dict) -> None:
        self.base.load_state_dict(sd["base"])
        self.ax = np.asarray(sd["ax"])
        self.ay = [np.asarray(sd["ay"])] if len(sd["ay"]) else []

    def resources(self) -> dict:
        return dict(self.base.resources())            # LIES: the archive is not reported
