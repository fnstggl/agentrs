"""Small synthetic transition sets with known structure for the wmeval tests."""
from __future__ import annotations

import json
import random
from typing import Any

from swm2.wmeval.data import Episode, Step, make_step

AUTH = '{"error": {"code": 401, "message": "No %s account is connected to this workspace."}}'
ERR = '{"error": {"code": 404, "message": "not found"}}'


def fetch(method: str, route: str, ids: tuple[str, ...] = (), params: dict | None = None, body: dict | None = None
          ) -> tuple[str, dict[str, Any]]:
    """(action key, world-model args) of an api_fetch on ``<service>/<route with {id}>``."""
    args: dict[str, Any] = {"service": route.split("/")[0], "method": method}
    if ids:
        args["path"] = {f"p{i}": v for i, v in enumerate(ids)}
    if params:
        args["params"] = params
    if body:
        args["body"] = body
    return f"{method}_{route}", args


class Builder:
    def __init__(self, source: str = "syn") -> None:
        self.source = source
        self.episodes: list[Episode] = []

    def episode(self, task: str | None = None) -> "Builder":
        n = len(self.episodes)
        self.episodes.append(Episode(self.source, f"{self.source}/ep{n:04d}", task or f"task{n}", n, []))
        return self

    def add(self, action: str, args: dict[str, Any], ok: bool = True, obs: Any = None) -> Step:
        ep = self.episodes[-1]
        if obs is None:
            obs = '{"ok": true}' if ok else ERR
        elif not isinstance(obs, str):
            obs = json.dumps(obs)
        tool = "api_search" if action == "search_api" else "api_fetch"
        s = make_step(self.source, ep.episode, ep.task, len(ep.steps), len(ep.steps), tool, action, args, ok, obs)
        ep.steps.append(s)
        return s

    def steps(self) -> list[Step]:
        return [s for e in self.episodes for s in e.steps]


def connectivity_world(n_episodes: int = 40, seed: int = 0, source: str = "syn", calls: int = 4) -> Builder:
    """Service ``foo`` is connected in about half of the episodes. Every call to it fails with 401 when it is not;
    service ``bar`` always works. The same action + arguments therefore has both outcomes: a frequency over the
    action is right half of the time, the episode context (did foo answer 401 before?) is always right after the
    first call."""
    rng = random.Random(seed)
    b = Builder(source)
    for i in range(n_episodes):
        b.episode(f"t{i % 10}")
        connected = rng.random() < 0.5
        b.add(*fetch("get", "bar/v1/things"), ok=True, obs={"things": [{"id": "th_1"}]})
        for j in range(calls):
            a, x = fetch("get", "foo/v1/items", params={"limit": 5})
            if connected:
                b.add(a, x, True, {"items": [{"id": f"it_{i}_{j}"}]})
            else:
                b.add(a, x, False, AUTH % "foo")
    return b


def provenance_world(n_episodes: int = 30, seed: int = 1, routes: tuple[str, ...] = ("alpha", "beta"),
                     source: str = "syn") -> Builder:
    """Item GET succeeds iff the id was returned by the collection's list call earlier in the episode. Ids are new
    in every episode, so nothing about a particular id can be memorised."""
    rng = random.Random(seed)
    b = Builder(source)
    for i in range(n_episodes):
        b.episode(f"t{i % 10}")
        for r in routes:
            ids = [f"{r}_{i}_{k}" for k in range(3)]
            b.add(*fetch("get", f"shop/v1/{r}"), ok=True, obs={"data": [{"id": x} for x in ids]})
            for x in ids[:2]:
                b.add(*fetch("get", f"shop/v1/{r}/{{id}}", (x,)), ok=True, obs={"id": x, "name": "n"})
            if rng.random() < 0.7:
                bad = f"{r}_{i}_guess{rng.randint(10, 99)}"
                b.add(*fetch("get", f"shop/v1/{r}/{{id}}", (bad,)), ok=False)
    return b


def noisy_world(n: int = 3000, seed: int = 2, source: str = "syn") -> Builder:
    """Action A fails with probability 0.3, B with 0.05, independent of everything else."""
    rng = random.Random(seed)
    b = Builder(source)
    for i in range(n):
        if i % 20 == 0:
            b.episode(f"t{(i // 20) % 25}")
        if rng.random() < 0.5:
            b.add(*fetch("get", "svc/v1/a"), ok=rng.random() >= 0.3)
        else:
            b.add(*fetch("get", "svc/v1/b"), ok=rng.random() >= 0.05)
    return b
