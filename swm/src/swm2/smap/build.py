"""``python -m swm2.smap.build <system_root> [--out DIR] [--env NAME]``: (re)build the structural map offline from
saved episode traces (``<system_root>/episodes/*.json``, field ``transitions[]`` with action, args, ok, observation).
Default output: ``<system_root>/smap``. The output map is rebuilt from scratch (deterministic for a given set of
traces), in two passes: the first gathers the routing knowledge (documented route templates, hosts, id formats) of
all traces, the second replays them with it -- this is also how a map built by an older version migrates."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .adapters import AutoAdapter
from .model import SMap
from .store import SMapStore, replay


def episode_steps(path: Path) -> tuple[str, list[tuple[str, dict, bool, str]]]:
    d = json.loads(path.read_text())
    steps = [(str(t.get("action", "")), dict(t.get("args") or {}), bool(t.get("ok")), str(t.get("observation", "")))
             for t in d.get("transitions") or []]
    return str(d.get("episode") or path.stem), steps


def build(system_root: str | Path, out: str | Path | None = None, env: str = "env") -> dict[str, Any]:
    root = Path(system_root)
    files = sorted((root / "episodes").glob("*.json"))
    if not files:
        raise FileNotFoundError(f"no episode traces under {root / 'episodes'}")
    store = SMapStore(out or root / "smap")
    for name in ("map.json", "changes.jsonl", "versions.jsonl"):
        (store.dir / name).unlink(missing_ok=True)
    adapter, n = AutoAdapter(app=env), 0
    eps = [episode_steps(f) for f in files]
    # pass 1: routing knowledge only (documented templates, hosts, id formats, id positions) over ALL traces, so
    # route templates do not depend on the order in which the evidence arrived (older templates migrate here)
    scout = SMap()
    for ep, steps in eps:
        replay(scout, ep, steps, adapter)
    smap = SMap()
    smap.d["routing"] = json.loads(json.dumps(scout.routing))
    for ep, steps in eps:
        replay(smap, ep, steps, adapter)
        smap["episodes"].append(ep)
        n += len(steps)
    store.save(smap, note=f"offline build from {len(files)} episodes")
    return {"out": str(store.dir), "episodes": len(files), "transitions": n, "counts": smap.counts()}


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
