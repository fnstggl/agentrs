"""Evidence for mechanism revision: observations recorded with the prediction made BEFORE their feedback arrived.

An ``Obs`` is one case: input features ``x`` (numeric and categorical, read through a ``Schema``), the time ``t``,
the feedback source ``source`` (``"audit"`` for an active probe: a reliable channel), the observed label ``y`` and
the active mechanism's prediction ``pred`` = P(y = 1 | x, t) sealed before ``y`` was seen. ``status`` is
``confirmed`` when the label agrees with the predicted mode, ``contested`` when it disagrees.

``EvidenceLog`` is append-only (no method rewrites a stored observation). Every observation gets a fixed fold bit
(a hash of its index, not of ``t`` parity) so that hypothesis proposers can be restricted to fold 0 and the
posterior can score a proposal on the held-out fold 1 (see ``posterior``).
"""
from __future__ import annotations

import dataclasses
from typing import Any, Iterable, Iterator, Mapping, Sequence

AUDIT = "audit"  # the source id of active probes (a reliable channel)
CONFIRMED, CONTESTED = "confirmed", "contested"


@dataclasses.dataclass(frozen=True)
class Schema:
    """Feature layout of the cases: numeric features (with a range), categorical features (with their values) and
    the list of feedback sources. Mechanisms and proposers only read features named here."""
    numeric: Mapping[str, tuple[float, float]]
    categorical: Mapping[str, tuple[str, ...]]
    sources: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {"numeric": {k: list(v) for k, v in self.numeric.items()},
                "categorical": {k: list(v) for k, v in self.categorical.items()}, "sources": list(self.sources)}


def fold_of(i: int) -> int:
    """Deterministic pseudo-random fold bit of observation index ``i`` (Knuth multiplicative hash)."""
    return ((i * 2654435761) >> 11) & 1


@dataclasses.dataclass(frozen=True)
class Obs:
    i: int  # index in the log (unique)
    t: int
    x: Mapping[str, Any]  # carries "_id" = i so that mechanisms can memoise per observation
    y: int
    source: str
    pred: float  # P(y=1) of the active mechanism, sealed before y was observed
    kind: str = "stream"  # "stream" | "probe" | "init"
    fold: int = 0

    @property
    def status(self) -> str:
        return CONTESTED if (self.pred >= 0.5) != (self.y == 1) else CONFIRMED

    @property
    def surprise(self) -> float:
        """-log P(y) under the sealed prediction (clipped)."""
        import math
        p = self.pred if self.y == 1 else 1.0 - self.pred
        return -math.log(max(1e-6, p))


class EvidenceLog:
    """Append-only, time-ordered log of observations."""

    def __init__(self) -> None:
        self._obs: list[Obs] = []

    def add(self, t: int, x: Mapping[str, Any], y: int, source: str, pred: float, kind: str = "stream") -> Obs:
        if self._obs and t < self._obs[-1].t:
            raise ValueError("observations must arrive in time order")
        i = len(self._obs)
        xx = dict(x)
        xx["_id"] = i
        o = Obs(i=i, t=int(t), x=xx, y=int(y), source=str(source), pred=float(pred), kind=kind, fold=fold_of(i))
        self._obs.append(o)
        return o

    def __len__(self) -> int:
        return len(self._obs)

    def __iter__(self) -> Iterator[Obs]:
        return iter(self._obs)

    def __getitem__(self, i: int) -> Obs:
        return self._obs[i]

    def window(self, t_lo: int = 0, t_hi: int | None = None, *, fold: int | None = None,
               kinds: Sequence[str] | None = None) -> list[Obs]:
        """Observations with t_lo <= t < t_hi (and the given fold / kinds), in time order."""
        out = []
        for o in self._obs:
            if o.t < t_lo or (t_hi is not None and o.t >= t_hi):
                continue
            if fold is not None and o.fold != fold:
                continue
            if kinds is not None and o.kind not in kinds:
                continue
            out.append(o)
        return out

    def contested(self, t_lo: int = 0, t_hi: int | None = None, fold: int | None = None) -> list[Obs]:
        return [o for o in self.window(t_lo, t_hi, fold=fold) if o.status == CONTESTED]

    def summary(self, t_lo: int = 0) -> dict[str, Any]:
        w = self.window(t_lo)
        c = sum(1 for o in w if o.status == CONTESTED)
        return {"n": len(w), "contested": c, "probes": sum(1 for o in w if o.kind == "probe")}


def rows(obs: Iterable[Obs]) -> list[tuple[Mapping[str, Any], int]]:
    return [(o.x, o.y) for o in obs]
