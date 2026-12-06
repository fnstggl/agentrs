"""Meaning registration (INTERFACE_CONTRACTS_v3 8.1, ruling M9): evaluator-side meaning functions, authored by the
evaluation workstream and registered with each experiment BEFORE it runs. Learners never see them.

    reg = MeaningRegistry("L3-F1-v1", root="/workspace/crucible6-runs/evaluator/meanings")
    reg.register("patch_dir", fn, attributes=("dy_sign", "dx_sign"), rationale="...",
                 asymmetry="the patch is outside the listener's radius at emission time")
    manifest = reg.seal()                      # writes <root>/<experiment>.json: names, attributes, source sha256
    reg.assert_sealed_before(run_started_at)   # an evaluation refuses meanings registered after its run started
    z = reg.evaluate("patch_dir", state, params, sender, tick)   # tuple[int, ...]

A meaning function is ``fn(state, params, sender, tick) -> tuple[int, ...]`` of discrete attributes. Its source is
hashed into the manifest so a meaning cannot change silently after registration. ``obs_decodability`` is the check
that a meaning is not computable from the listener's own observation at emission time ("referential" requires an
informational asymmetry): a held-out linear decoder from the listener's observation features to the meaning must not
beat the majority baseline.

Isolation: the registry root must lie outside the source tree and outside any directory given to learners; in the
current single-uid setup this is procedural (ISOLATION_DESIGN), and the registry refuses roots inside
``crucible6/src``.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import inspect
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .. import provenance as P


class MeaningError(RuntimeError):
    pass


@dataclass(frozen=True)
class Meaning:
    name: str
    fn: Callable = field(compare=False, repr=False)
    attributes: tuple
    rationale: str
    asymmetry: str
    source_sha256: str


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _source_sha(fn) -> str:
    try:
        src = inspect.getsource(fn)
    except (OSError, TypeError):
        src = repr(fn)
    return hashlib.sha256(src.encode()).hexdigest()


class MeaningRegistry:
    def __init__(self, experiment_id: str, root):
        self.experiment_id = str(experiment_id)
        self.root = Path(root).resolve()
        src = (P.C6_DIR / "src").resolve()
        if self.root == src or src in self.root.parents:
            raise MeaningError("the meaning registry must live outside crucible6/src (evaluator-side storage)")
        self._meanings: dict[str, Meaning] = {}
        self.sealed_at: str | None = None

    @property
    def path(self) -> Path:
        return self.root / f"{self.experiment_id}.json"

    def register(self, name: str, fn: Callable, attributes, rationale: str, asymmetry: str) -> Meaning:
        if self.sealed_at is not None:
            raise MeaningError(f"registry {self.experiment_id} is sealed: register a new experiment instead")
        if name in self._meanings:
            raise MeaningError(f"meaning {name!r} already registered")
        if not rationale or not asymmetry:
            raise MeaningError("every meaning needs a rationale and the reason it is not visible to the listener")
        m = Meaning(name, fn, tuple(str(a) for a in attributes), rationale, asymmetry, _source_sha(fn))
        self._meanings[name] = m
        return m

    def manifest(self) -> dict:
        return {"schema": "crucible6.meanings/1", "experiment_id": self.experiment_id, "sealed_at": self.sealed_at,
                "meanings": {n: {"attributes": list(m.attributes), "rationale": m.rationale,
                                 "asymmetry": m.asymmetry, "source_sha256": m.source_sha256}
                             for n, m in sorted(self._meanings.items())}}

    def seal(self) -> dict:
        """Freeze the registry and write its manifest (refuses to overwrite a different sealed manifest)."""
        if not self._meanings:
            raise MeaningError("nothing registered")
        if self.sealed_at is None:
            self.sealed_at = _now()
        man = self.manifest()
        if self.path.exists():
            old = json.loads(self.path.read_text())
            if {k: v for k, v in old.items() if k != "sealed_at"} != {k: v for k, v in man.items() if k != "sealed_at"}:
                raise MeaningError(f"a different meaning manifest is already sealed for {self.experiment_id}")
            self.sealed_at = old["sealed_at"]
            return old
        self.root.mkdir(parents=True, exist_ok=True)
        P.write_json(self.path, man)
        return man

    def assert_sealed_before(self, run_started_at: str) -> None:
        """Refuse an evaluation whose meanings were sealed after the run started (ISO 8601 UTC strings)."""
        if self.sealed_at is None:
            raise MeaningError("meanings are not sealed")
        if _dt.datetime.fromisoformat(self.sealed_at) > _dt.datetime.fromisoformat(run_started_at):
            raise MeaningError(f"meanings sealed at {self.sealed_at}, after the run started at {run_started_at}")

    def verify_sources(self) -> None:
        """The registered functions still have the source recorded in the sealed manifest."""
        man = json.loads(self.path.read_text())
        for n, m in self._meanings.items():
            if man["meanings"][n]["source_sha256"] != _source_sha(m.fn):
                raise MeaningError(f"meaning {n!r} changed after it was sealed")

    def evaluate(self, name: str, state, params, sender: int, tick: int) -> tuple:
        if self.sealed_at is None:
            raise MeaningError("seal the registry before evaluating meanings")
        m = self._meanings[name]
        z = m.fn(state, params, int(sender), int(tick))
        z = tuple(int(v) for v in (z if isinstance(z, (tuple, list, np.ndarray)) else (z,)))
        if len(z) != len(m.attributes):
            raise MeaningError(f"meaning {name!r} returned {len(z)} attributes, registered {len(m.attributes)}")
        return z

    def names(self) -> list[str]:
        return sorted(self._meanings)


# ---------------------------------------------------------------------------------------------- asymmetry check
def obs_decodability(features, meanings, folds: int = 5, ridge: float = 1e-2, n_perm: int = 20,
                     seed: int = 0, groups=None) -> dict:
    """Can the meaning be decoded from the LISTENER's own observation features at emission time?

    Held-out accuracy (k-fold) of a ridge least-squares one-vs-rest linear decoder from ``features[n, d]`` to the
    meaning (each distinct meaning tuple is one class) vs the majority-class baseline, with a permutation p-value
    (labels permuted, same folds). A meaning registered as "invisible to the listener" should give an accuracy near
    the baseline (``decodable`` False). ``groups`` (world / episode of each sample): folds are whole groups and the
    null permutes the labels at the group level (C6-COMM-1(b): correlated samples otherwise leak across folds)."""
    X = np.asarray(features, np.float64).reshape(len(features), -1)
    from .metrics import codes
    y = codes([tuple(np.asarray(z).reshape(-1).tolist()) for z in meanings])
    n, C = len(y), int(y.max()) + 1 if len(y) else 0
    if n < folds * 2 or C < 2:
        return {"n": n, "classes": C, "accuracy": None, "baseline": None, "decodable": None,
                "reason": "too few samples or a constant meaning"}
    g = np.random.default_rng(seed)
    if groups is None:
        fold = g.permutation(n) % folds
    else:
        gc = codes(list(groups))
        if int(gc.max()) + 1 < folds:
            return {"n": n, "classes": C, "accuracy": None, "baseline": None, "decodable": None,
                    "reason": f"fewer groups than folds ({int(gc.max()) + 1} < {folds})"}
        fold = (g.permutation(int(gc.max()) + 1) % folds)[gc]
    Xb = np.hstack([X, np.ones((n, 1))])

    def acc(labels):
        hits = 0
        for f in range(folds):
            tr, te = fold != f, fold == f
            Y = np.eye(C)[labels[tr]]
            A = Xb[tr]
            W = np.linalg.solve(A.T @ A + ridge * np.eye(A.shape[1]), A.T @ Y)
            hits += int((np.argmax(Xb[te] @ W, axis=1) == labels[te]).sum())
        return hits / n
    a = acc(y)
    base = float(np.bincount(y).max() / n)
    from .metrics import null_indices
    perms, info = null_indices(n, n_perm, seed + 1, groups)
    null = [acc(y[idx]) for idx in perms]
    k = sum(v >= a for v in null)
    p = float(k / len(null)) if info.get("exact") else float((1 + k) / (1 + len(null)))
    return {"n": n, "classes": C, "accuracy": a, "baseline": base, "null_mean": float(np.mean(null)), "p": p,
            "decodable": bool(p < 0.05 and a > base + 0.05), **info}


__all__ = ["Meaning", "MeaningRegistry", "MeaningError", "obs_decodability"]
