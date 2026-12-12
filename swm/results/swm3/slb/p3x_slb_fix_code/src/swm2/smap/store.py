"""Persistent store of the structural map: ``<dir>/map.json`` (atomic replace), ``<dir>/changes.jsonl`` (every
contradiction / schema-change event, append-only), ``<dir>/versions.jsonl`` (one line per save),
``<dir>/journal/<episode>.json`` (the raw steps of every merged episode, in the format of a system's
``episodes/*.json``: what ``swm2.smap.check`` re-derives the map from when no independent episodes directory exists).

``replay`` folds an episode's raw steps into a map through an adapter; it is the single code path used online (the
task-local overlay), at task end (merge into the persistent map) and offline (``swm2.smap.build``). A map remembers
the episodes it has absorbed, so merging the same episode twice is a no-op.
"""
from __future__ import annotations

import contextlib
import json
import os
import urllib.parse
from pathlib import Path
from typing import Any, Iterable

from .adapters import AutoAdapter
from .model import Learner, Session, SMap

try:  # inter-process lock (POSIX); without it the store still works, single-writer
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

Step = tuple[str, dict, bool, str]


def replay(smap: SMap, episode: str, steps: Iterable[Step], adapter: Any = None, *, start: int = 0,
           session: Session | None = None, log: list[dict[str, Any]] | None = None) -> Session:
    """``log``: receives one report per step ({ref, op, ok, tkey?, rekeyed?}; the builder's own operation id)."""
    adapter = adapter or AutoAdapter()
    learner = Learner(smap)
    s = session or Session(episode=episode)
    for i, (action, args, ok, obs) in enumerate(steps, start):
        rep = learner.observe(adapter.parse(action, args, ok, obs), f"{episode}:{i}", s)
        if log is not None:
            for old, new in (rep.get("rekeyed") or {}).items():
                for x in log:
                    if x.get("op") == old:
                        x["op"] = new
            log.append({"ref": f"{episode}:{i}", **rep, "step": (action, args, ok, obs)})
    return s


def journal_name(episode: str) -> str:
    return urllib.parse.quote(str(episode), safe="")[:180] + ".json"


def _atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


class SMapStore:
    def __init__(self, root: str | Path) -> None:
        self.dir = Path(root)

    @property
    def path(self) -> Path:
        return self.dir / "map.json"

    def exists(self) -> bool:
        return self.path.exists()

    def load(self) -> SMap:
        return SMap.from_json(self.path.read_text()) if self.path.exists() else SMap()

    def save(self, smap: SMap, *, note: str = "", logged_changes: int = 0) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        smap.d["version"] = int(smap.d.get("version", 0)) + 1
        _atomic(self.path, smap.to_json())
        with open(self.dir / "changes.jsonl", "a", encoding="utf-8") as f:
            for ch in smap["changes"][logged_changes:]:
                f.write(json.dumps(ch, sort_keys=True, default=str) + "\n")
        with open(self.dir / "versions.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"version": smap.d["version"], "note": note, "counts": smap.counts()},
                               sort_keys=True) + "\n")

    @contextlib.contextmanager
    def locked(self) -> Any:
        """Exclusive inter-process lock on the store (``<dir>/.lock``, ``fcntl.flock``)."""
        self.dir.mkdir(parents=True, exist_ok=True)
        with open(self.dir / ".lock", "a+", encoding="utf-8") as f:
            if fcntl is not None:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                if fcntl is not None:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)

    def merge_episode(self, episode: str, steps: list[Step], adapter: Any = None) -> dict[str, Any]:
        """Task end: fold this episode's steps into the persistent map. Optimistic: replay on the map as loaded,
        then -- under the store lock -- re-read; if another process saved meanwhile, replay again on ITS map
        (re-read, merge, write), so no merge is lost; atomic write. -> {merged, version, counts}"""
        smap = self.load()
        if episode in smap["episodes"]:
            return {"merged": False, "version": smap.d["version"], "reason": "episode already in the map"}
        v0, eps0, n0 = smap.d["version"], list(smap["episodes"]), len(smap["changes"])
        replay(smap, episode, steps, adapter)
        with self.locked():
            cur = self.load()
            if cur.d["version"] != v0 or cur["episodes"] != eps0:  # someone else merged in between
                if episode in cur["episodes"]:
                    return {"merged": False, "version": cur.d["version"], "reason": "episode already in the map"}
                smap, n0 = cur, len(cur["changes"])
                replay(smap, episode, steps, adapter)
            smap["episodes"].append(episode)
            jd = self.dir / "journal"  # the recorded steps this map content is derived from
            jd.mkdir(exist_ok=True)
            _atomic(jd / journal_name(episode), json.dumps({"episode": episode, "transitions": [
                {"action": a, "args": g, "ok": bool(o), "observation": str(b)} for a, g, o, b in steps]}))
            self.save(smap, note=f"merge {episode}", logged_changes=n0)
        return {"merged": True, "version": smap.d["version"], "steps": len(steps),
                "changes": len(smap["changes"]) - n0}


def load_map(path: str | Path) -> SMap:
    """A map from a store directory or a ``map.json`` file; raises ValueError if it is not a structural map."""
    p = Path(path)
    p = p / "map.json" if p.is_dir() else p
    if not p.exists():
        raise ValueError(f"no structural map at {p}")
    try:
        return SMap.from_json(p.read_text())
    except (json.JSONDecodeError, KeyError, AttributeError, TypeError) as e:
        raise ValueError(f"{p} is not a structural map: {e}") from e


__all__ = ["SMapStore", "replay", "load_map", "journal_name"]
