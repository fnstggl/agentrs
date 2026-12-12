"""``python -m swm2.smap.build <system_root> [--out DIR] [--env NAME]``: (re)build the structural map offline from
saved episode traces (``<system_root>/episodes/*.json``, field ``transitions[]`` with action, args, ok, observation).
Default output: ``<system_root>/smap``. The output map is rebuilt from scratch (deterministic for a given set of
traces): scouting passes gather the routing knowledge (documented route templates, hosts, returned id values,
id positions) of ALL traces and are repeated until that knowledge is stable; the final pass replays the traces with
it, so no route template depends on the order in which the evidence arrived -- this is also how a map built by an
older version migrates. ``assemble`` / ``sequential`` are the two deterministic builders the checker re-derives a
store with (offline build / online merges in episode order)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .adapters import AutoAdapter
from .model import SMap
from .store import SMapStore, replay

MAX_PASSES = 6
Episodes = list[tuple[str, list[tuple[str, dict, bool, str]]]]


def episode_steps(path: Path) -> tuple[str, list[tuple[str, dict, bool, str]]]:
    d = json.loads(path.read_text())
    steps = [(str(t.get("action", "")), dict(t.get("args") or {}), bool(t.get("ok")), str(t.get("observation", "")))
             for t in d.get("transitions") or []]
    return str(d.get("episode") or path.stem), steps


def _fresh(legacy: bool) -> SMap:
    return SMap.legacy_map() if legacy else SMap()


def _carry(routing: dict[str, Any]) -> dict[str, Any]:
    """Routing knowledge for the next pass: everything learned, without the per-map bookkeeping of open routes."""
    r = json.loads(json.dumps(routing))
    if "v" in r:
        r.update(prov={}, want={}, epoch=0, migrated=0)
    return r


def routing_signature(routing: dict[str, Any]) -> str:
    """What the routing knows (not how often it was told)."""
    r = routing
    return json.dumps({"docs": {s: sorted(t) for s, t in (r.get("docs") or {}).items()}, "hosts": r.get("hosts"),
                       "slots": {s: {k: (sorted(sorted(x.items()) for x in v.values()) if isinstance(v, dict) else 1)
                                     for k, v in d.items()} for s, d in (r.get("slots") or {}).items()},
                       "seen": sorted(r.get("seen") or {}), "var": r.get("var") or {},
                       "roots": {s: sorted(t) for s, t in (r.get("roots") or {}).items()}}, sort_keys=True)


def assemble(eps: Episodes, env: str = "env", legacy: bool = False, log: list[dict[str, Any]] | None = None) -> SMap:
    """The offline builder: scout the routing knowledge to a fixpoint, then replay. ``legacy``: builder 1 (one
    scouting pass, format-based routes), only for re-deriving a store written before audit round 2."""
    adapter = AutoAdapter(app=env)
    scout = _fresh(legacy)
    for ep, steps in eps:
        replay(scout, ep, steps, adapter)
    routing = scout.routing
    smap, out = scout, []
    for _ in range(1 if legacy else MAX_PASSES):
        # replay with everything the previous pass knew; the result is final when the pass itself learned nothing
        # new about routes (every step was then resolved with the complete knowledge)
        smap, out = _fresh(legacy), []
        smap.d["routing"] = _carry(routing)
        for ep, steps in eps:
            replay(smap, ep, steps, adapter, log=out)
            smap["episodes"].append(ep)
        if legacy or routing_signature(smap.routing) == routing_signature(routing):
            break
        routing = smap.routing
    if log is not None:
        log.extend(out)
    return smap


def sequential(eps: Episodes, env: str = "env", legacy: bool = False, log: list[dict[str, Any]] | None = None) -> SMap:
    """The online builder: what ``SMapStore.merge_episode`` produces for these episodes merged in this order."""
    adapter = AutoAdapter(app=env)
    smap = _fresh(legacy)
    for ep, steps in eps:
        replay(smap, ep, steps, adapter, log=log)
        smap["episodes"].append(ep)
    return smap


def build(system_root: str | Path, out: str | Path | None = None, env: str = "env") -> dict[str, Any]:
    root = Path(system_root)
    files = sorted((root / "episodes").glob("*.json"))
    if not files:
        raise FileNotFoundError(f"no episode traces under {root / 'episodes'}")
    store = SMapStore(out or root / "smap")
    for name in ("map.json", "changes.jsonl", "versions.jsonl"):
        (store.dir / name).unlink(missing_ok=True)
    eps = [episode_steps(f) for f in files]
    smap = assemble(eps, env)
    store.save(smap, note=f"offline build from {len(files)} episodes")
    return {"out": str(store.dir), "episodes": len(files), "transitions": sum(len(s) for _, s in eps),
            "counts": smap.counts(), "builder": smap.d.get("builder", 1)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m swm2.smap.build", description=__doc__)
    ap.add_argument("system_root")
    ap.add_argument("--out", default=None)
    ap.add_argument("--env", default="env")
    a = ap.parse_args(argv)
    try:
        rep = build(a.system_root, a.out, a.env)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(rep, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
