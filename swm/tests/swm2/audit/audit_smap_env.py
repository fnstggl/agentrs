"""Auditor's own tiny environment for the structural-map audit (independent of tests/swm2/smap/smap_toys.py).

``Bunker`` -- a screen environment. Tools: ``look()``, ``press(<key>=<control>, door_id?)`` where <key> is
``control`` by default (``target`` to exercise the adapter's alias).

Topology (differs from the authors' toys):

    lobby --hall_a--> hall_a --gallery--> gallery --lobby--> lobby          (a cycle)
      |                  \\--open_door(door_id)--> door --unlock--> vault --lobby--> lobby
      \\--hall_b--> hall_b --archive--> archive                             (a dead end: no controls at all)

* branch: lobby has two exits;
* observable flag: a door shows ``power`` (on / off); ``unlock`` fails with "door has no power" only when off;
* version change: with ``version=2`` the door's control ``unlock`` is renamed ``release`` (``unlock`` is no longer
  advertised and pressing it fails);
* the vault advertises a ``ledger`` control that the training traces never press (unseen goal).

Door ids come from the seed. Nothing here is handed to the map: it sees calls and observation strings only.

CLI (used for the real process-restart test):
    python audit_smap_env.py train <store_dir>          build + persist the map from the training traces
    python audit_smap_env.py plan  <store_dir> <seed>   fresh process: load, answer queries, navigate a new seed
"""
from __future__ import annotations

import json
import random
import sys
from typing import Any

APP = "bunker"


class Bunker:
    def __init__(self, seed: int = 0, *, version: int = 1, key: str = "control") -> None:
        rng = random.Random(7000 + seed)
        ids = rng.sample(range(100, 999), 4)
        powers = ["on", "off", "on", "off"]
        rng.shuffle(powers)
        self.doors = {f"d_{i}": {"door_id": f"d_{i}", "power": p, "weight": rng.choice([40, 75])}
                      for i, p in zip(ids, powers)}
        self.version, self.key = version, key
        self.screen: tuple[str, str | None] = ("lobby", None)
        self.calls = 0
        self.ledger_read = False

    def tool_schemas(self) -> list[dict[str, Any]]:
        def sch(name: str, props: dict[str, str]) -> dict[str, Any]:
            return {"type": "function", "function": {"name": name, "description": name, "parameters": {
                "type": "object", "properties": {k: {"type": v} for k, v in props.items()}}}}
        return [sch("look", {}), sch("press", {self.key: "string", "door_id": "string"})]

    def door(self, power: str, nth: int = 0) -> str:
        return [d["door_id"] for d in self.doors.values() if d["power"] == power][nth]

    def _controls(self) -> list[dict[str, Any]]:
        kind, _ = self.screen
        go = lambda *xs: [{"id": x, "kind": "press", "label": f"Go to {x}"} for x in xs]  # noqa: E731
        if kind == "lobby":
            return go("hall_a", "hall_b")
        if kind == "hall_a":
            return [{"id": "open_door", "kind": "press", "label": "Open a door", "params": ["door_id"]}] + go("gallery")
        if kind == "gallery":
            return go("lobby")
        if kind == "hall_b":
            return go("archive")
        if kind == "archive":
            return []
        if kind == "door":
            name = "unlock" if self.version == 1 else "release"
            return [{"id": name, "kind": "press", "label": "Unlock this door"}] + go("hall_a")
        if kind == "vault":
            return [{"id": "ledger", "kind": "press", "label": "Read the ledger"}] + go("lobby")
        return go("lobby")

    def view(self, error: str = "") -> str:
        kind, rid = self.screen
        d: dict[str, Any] = {"title": kind.replace("_", " ").title(), "fields": {}, "controls": self._controls()}
        if kind == "hall_a":
            d["fields"] = {"doors": len(self.doors)}
            d["rows"] = [{"door_id": x["door_id"], "power": x["power"]} for x in self.doors.values()]
        elif kind == "door":
            d["title"] = f"Door {rid}"
            d["fields"] = dict(self.doors[rid])
        elif kind == "vault":
            d["fields"] = {"sealed": False}
        elif kind == "ledger":
            d["fields"] = {"entries": 3}
        if error:
            d["error"] = error
        return json.dumps(d)

    def execute(self, name: str, args: dict[str, Any]) -> tuple[bool, str]:
        self.calls += 1
        if name == "look":
            return True, self.view()
        if name != "press":
            return False, self.view(f"unknown tool {name}")
        ctl = args.get(self.key)
        avail = {c["id"] for c in self._controls()}
        kind, rid = self.screen
        if ctl not in avail:
            return False, self.view(f"no control '{ctl}' on this screen")
        if ctl in ("hall_a", "hall_b", "gallery", "lobby", "archive"):
            self.screen = (ctl, None)
        elif ctl == "open_door":
            if args.get("door_id") not in self.doors:
                return False, self.view("door_id is required")
            self.screen = ("door", args["door_id"])
        elif ctl in ("unlock", "release"):
            if self.doors[rid]["power"] != "on":
                return False, self.view("door has no power")
            self.screen = ("vault", None)
        elif ctl == "ledger":
            self.screen = ("ledger", None)
            self.ledger_read = True
        return True, self.view()


def P(ctl: str, key: str = "control", **kw: Any) -> tuple[str, dict[str, Any]]:
    return "press", {key: ctl, **kw}


def run_script(env: Any, script: list[tuple[str, dict[str, Any]]]) -> list[tuple[str, dict, bool, str]]:
    out = []
    for action, args in script:
        ok, obs = env.execute(action, args)
        out.append((action, dict(args), ok, obs))
    return out


def training(seed: int = 0, key: str = "control") -> list[tuple[str, list]]:
    """Three earlier episodes on one seed. None goes lobby -> ... -> vault -> ledger; ``ledger`` is never pressed."""
    p = lambda c, **kw: P(c, key, **kw)  # noqa: E731
    e1 = Bunker(seed, key=key)                                   # the dead-end branch
    ep1 = run_script(e1, [("look", {}), p("hall_b"), p("archive")])
    e2 = Bunker(seed, key=key)                                   # the cycle, then two doors
    on0, on1, off0, off1 = e2.door("on"), e2.door("on", 1), e2.door("off"), e2.door("off", 1)
    ep2 = run_script(e2, [("look", {}), p("hall_a"), p("gallery"), p("lobby"), p("hall_a"),
                          p("open_door", door_id=on0), p("unlock"), p("lobby"), p("hall_a"),
                          p("open_door", door_id=off0), p("unlock"), p("hall_a")])
    e3 = Bunker(seed, key=key)
    ep3 = run_script(e3, [("look", {}), p("hall_a"), p("open_door", door_id=off1), p("unlock"), p("hall_a"),
                          p("open_door", door_id=on1), p("unlock"), p("lobby"), p("hall_a"),
                          p("open_door", door_id=on0), p("unlock")])
    return [("b1", ep1), ("b2", ep2), ("b3", ep3)]


def main(argv: list[str]) -> int:
    from swm2.smap import AutoAdapter, MapQuery, SMapStore
    from swm2.smap.agent import navigate
    cmd, store_dir = argv[0], argv[1]
    store = SMapStore(store_dir)
    ad = AutoAdapter(app=APP)
    if cmd == "train":
        for ep, steps in training(0):
            store.merge_episode(ep, steps, ad)
        print(json.dumps({"pid": __import__("os").getpid(), "version": store.load().d["version"]}))
        return 0
    if cmd == "plan":
        seed = int(argv[2])
        m = store.load()
        q = MapQuery(m, ad)
        env = Bunker(seed)
        loc = q.where_am_i("look", {}, *env.execute("look", {}))
        vault = next((r for r in m["resources"] if r.startswith(f"{APP}/vault")), None)
        route = q.how_to_reach(vault or "vault", at=loc.get("resource"))
        env2 = Bunker(seed)
        rows = next((e for e in m["entities"] if e.endswith("#rows")), "")
        nav = navigate(env2, vault or "vault", lambda e: e.screen[0] == "vault", smap=m, budget=8, adapter=ad,
                       pick={rows: lambda r: r.get("power") == "on"})
        print(json.dumps({"pid": __import__("os").getpid(), "episodes": m["episodes"], "loc": loc, "route": route,
                          "nav": nav, "calls": env2.calls}, default=str))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
