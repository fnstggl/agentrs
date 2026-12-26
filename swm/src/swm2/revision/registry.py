"""Registry of immutable mechanism versions.

A ``MechanismVersion`` is frozen: an id, a SNAPSHOT of the mechanism at commit time (the registry hands out fresh
copies, so nothing outside can mutate a stored version), its parent version, the kind of revision that created it
(``initial`` / ``exception`` / ``replace`` / ``regime`` / ``latent``), a regime id, the creation time and the cause
the engine attributed. Versions are never deleted.

What is in force when is an append-only activation timeline of records (t_from, version id, reason). A regime change
at t0 appends (t0, new); a recurring regime appends (t2, old) -- REACTIVATION of an archived version, no new version;
a rollback appends a record that re-activates an earlier version. ``version_at(t)`` answers with the latest record
whose t_from <= t (later records win ties), so retention queries about old regimes are answered by the version that
was valid then.
"""
from __future__ import annotations

import copy
import dataclasses
from types import MappingProxyType
from typing import Any, Mapping

from .hypotheses import Mechanism


@dataclasses.dataclass(frozen=True, eq=False)
class MechanismVersion:
    vid: str
    snapshot: Mechanism
    parent: str | None
    kind: str
    regime: str
    created_t: int
    cause: str
    provenance: Mapping[str, Any]

    def mechanism(self) -> Mechanism:
        """A fresh working copy (the stored snapshot is never handed out)."""
        return copy.deepcopy(self.snapshot)

    def describe(self) -> dict[str, Any]:
        return {"vid": self.vid, "mechanism": self.snapshot.describe(), "parent": self.parent, "kind": self.kind,
                "regime": self.regime, "created_t": self.created_t, "cause": self.cause,
                "provenance": dict(self.provenance)}


class Registry:
    def __init__(self) -> None:
        self._versions: dict[str, MechanismVersion] = {}
        self._timeline: list[tuple[int, int, str, str]] = []  # (t_from, seq, vid, reason)
        self._events: list[dict[str, Any]] = []
        self._n_regimes = 0

    # ------------------------------------------------------------------------------------------ writes
    def add(self, mech: Mechanism, *, parent: str | None, kind: str, t: int, cause: str, regime: str | None = None,
            activate_from: int | None = None, provenance: Mapping[str, Any] | None = None) -> str:
        if regime is None:
            if parent is None or kind == "regime":
                self._n_regimes += 1
                regime = f"R{self._n_regimes}"
            else:
                regime = self._versions[parent].regime
        vid = f"v{len(self._versions)}"
        snap = copy.deepcopy(mech)
        self._versions[vid] = MechanismVersion(vid, snap, parent, kind, regime, int(t), cause,
                                               MappingProxyType(dict(provenance or {})))
        self._events.append({"t": int(t), "op": "add", "vid": vid, "parent": parent, "kind": kind, "cause": cause})
        if activate_from is not None:
            self.activate(vid, activate_from, reason=f"{kind} ({cause})", t_now=t)
        return vid

    def activate(self, vid: str, t_from: int, reason: str = "", t_now: int | None = None) -> None:
        if vid not in self._versions:
            raise KeyError(vid)
        self._timeline.append((int(t_from), len(self._timeline), vid, reason))
        self._events.append({"t": int(t_now if t_now is not None else t_from), "op": "activate", "vid": vid,
                             "t_from": int(t_from), "reason": reason})

    def reactivate(self, vid: str, t_from: int, t_now: int, reason: str = "recurring regime") -> None:
        """Bring an archived version back into force from t_from (no new version is created)."""
        self.activate(vid, t_from, reason=f"reactivate: {reason}", t_now=t_now)

    def rollback(self, to_vid: str, t_now: int, reason: str = "rollback") -> None:
        self.activate(to_vid, t_now, reason=f"rollback: {reason}", t_now=t_now)

    # ------------------------------------------------------------------------------------------ reads
    def get(self, vid: str) -> MechanismVersion:
        return self._versions[vid]

    def versions(self) -> list[MechanismVersion]:
        return list(self._versions.values())

    def version_at(self, t: int) -> MechanismVersion | None:
        best = None
        for rec in self._timeline:
            if rec[0] <= t and (best is None or (rec[0], rec[1]) > (best[0], best[1])):
                best = rec
        return self._versions[best[2]] if best else None

    def active(self) -> MechanismVersion | None:
        """The version in force now: the latest-appended record among those with the largest t_from."""
        if not self._timeline:
            return None
        rec = max(self._timeline, key=lambda r: (r[0], r[1]))
        return self._versions[rec[2]]

    def archived(self) -> list[MechanismVersion]:
        a = self.active()
        return [v for v in self._versions.values() if a is None or v.vid != a.vid]

    def validity(self, vid: str, t_end: int) -> list[tuple[int, int]]:
        """Intervals [from, to) during which ``vid`` was in force according to the timeline (as of now)."""
        recs = sorted({(r[0], r[1]): r for r in self._timeline}.values(), key=lambda r: (r[0], r[1]))
        # collapse equal t_from (the later record wins)
        by_t: dict[int, str] = {}
        for r in recs:
            by_t[r[0]] = r[2]
        ts = sorted(by_t)
        out = []
        for k, t0 in enumerate(ts):
            t1 = ts[k + 1] if k + 1 < len(ts) else t_end
            if by_t[t0] == vid and t1 > t0:
                if out and out[-1][1] == t0:
                    out[-1] = (out[-1][0], t1)
                else:
                    out.append((t0, t1))
        return out

    def lineage(self, vid: str) -> list[str]:
        out = [vid]
        while self._versions[out[-1]].parent is not None:
            out.append(self._versions[out[-1]].parent)  # type: ignore[arg-type]
        return out

    def events(self) -> list[dict[str, Any]]:
        return [dict(e) for e in self._events]

    def as_dict(self, t_end: int) -> dict[str, Any]:
        return {"versions": [v.describe() for v in self._versions.values()],
                "timeline": [{"t_from": r[0], "vid": r[2], "reason": r[3]} for r in self._timeline],
                "validity": {v: self.validity(v, t_end) for v in self._versions}}
