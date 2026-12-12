"""Persistent store of the structural map: ``<dir>/map.json`` (atomic replace), ``<dir>/changes.jsonl`` (every
contradiction / schema-change event, append-only), ``<dir>/versions.jsonl`` (one line per save).

``replay`` folds an episode's raw steps into a map through an adapter; it is the single code path used online (the
task-local overlay), at task end (merge into the persistent map) and offline (``swm2.smap.build``). A map remembers
the episodes it has absorbed, so merging the same episode twice is a no-op.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable

from .adapters import AutoAdapter
from .model import Learner, Session, SMap

Step = tuple[str, dict, bool, str]


def replay(smap: SMap, episode: str, steps: Iterable[Step], adapter: Any = None, *, start: int = 0,
           session: Session | None = None) -> Session:
    adapter = adapter or AutoAdapter()
    learner = Learner(smap)
    s = session or Session(episode=episode)
    for i, (action, args, ok, obs) in enumerate(steps, start):
        learner.observe(adapter.parse(action, args, ok, obs), f"{episode}:{i}", s)
    return s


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

    def merge_episode(self, episode: str, steps: list[Step], adapter: Any = None) -> dict[str, Any]:
        """Task end: re-read the persistent map (another task may have saved meanwhile), fold this episode's steps
        in, save atomically. -> {merged, version, counts}"""
        smap = self.load()
        if episode in smap["episodes"]:
            return {"merged": False, "version": smap.d["version"], "reason": "episode already in the map"}
        n0 = len(smap["changes"])
        replay(smap, episode, steps, adapter)
        smap["episodes"].append(episode)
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
    except (json.JSONDecodeError, KeyError, AttributeError) as e:
        raise ValueError(f"{p} is not a structural map: {e}") from e


__all__ = ["SMapStore", "replay", "load_map"]
