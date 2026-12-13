"""A deterministic route-following policy (no LLM): the map's planner drives the environment.

Used by the navigation benchmark and as the reference for how a route becomes concrete calls: every operation node
stores how it was issued (``call``: tool + URL / control template), every route step says where each parameter
comes from, and the policy binds them from what it has seen in this episode (``Session``) or from the task's
``given`` values. After every action the map is updated online, and the next step is planned again from the new
state, so an unexpected observation simply changes the next plan. With no usable route the ``fallback`` policy
(the map-less explorer) picks the action, under the same budget.
"""
from __future__ import annotations

import json
from typing import Any, Callable

from .adapters import AutoAdapter
from .model import Learner, Session, SMap
from .query import MapQuery

Action = tuple[str, dict[str, Any]]


def issue(o: dict[str, Any], values: dict[str, Any]) -> Action | None:
    """Concrete tool call of an operation node with bound parameter values ({flattened param: value})."""
    call = o.get("call") or {}
    if not call:
        return None
    if "url" in call:
        try:
            url = call["url"].format(**{k[5:]: v for k, v in values.items() if k.startswith("path.")})
        except (KeyError, IndexError):
            return None
        args: dict[str, Any] = {"method": call["method"], "url": url}
        for part, name in (("query", "params"), ("body", "body")):
            d = {k[len(part) + 1:]: v for k, v in values.items() if k.startswith(part + ".")}
            if d:
                args[name] = json.dumps(d)
        return call["tool"], args
    strip = {(k[4:] if k.startswith("arg.") else k): v for k, v in values.items()}
    return call["tool"], {**call.get("args", {}), **strip}


class RoutePolicy:
    def __init__(self, smap: SMap, *, adapter: Any = None, given: dict[str, Any] | None = None,
                 pick: dict[str, Callable[[dict[str, Any]], bool]] | None = None, online: bool = True,
                 episode: str = "nav") -> None:
        self.m = smap
        self.adapter = adapter or AutoAdapter()
        self.given = dict(given or {})
        self.pick = dict(pick or {})
        self.online = online
        self.session = Session(episode=episode)
        self.shadow = SMap()  # values seen this episode are tracked even when the map itself is frozen
        self.failed: set[str] = set()
        self.bad_records: set[tuple[str, str]] = set()   # records a later step failed on
        self.last_bound: tuple[str, str] | None = None
        self.log: list[dict[str, Any]] = []

    def bind(self, step: dict[str, Any], later: list[dict[str, Any]] | None = None) -> dict[str, Any] | None:
        """Concrete values for a step's parameters. A record is chosen so that the learned flag conditions of this
        and the ``later`` steps of the route hold for it (``unlock`` works only when power=on -> open a door whose
        row shows power=on), and a record that already failed is not taken again while another one qualifies."""
        o = self.m["operations"][step["op"]]
        conds = [c for st in [step] + list(later or []) for c in [st.get("cond")] if c]

        def fits(rec: dict[str, Any]) -> bool:
            return all(c["flag"] not in rec or str(rec[c["flag"]]) in c["ok"] for c in conds)
        q = MapQuery(self.m, self.adapter)
        out: dict[str, Any] = {}
        for k in step["params"]:
            short = k.rsplit(".", 1)[-1]
            src = q.param_source(o, k)
            if short in self.given:
                out[k] = self.given[short]
                continue
            fact = src.get("fact")
            if fact:
                ent, _, field = fact[5:].rpartition(".")
                ok_ents = {ent} | {r["src"] for r in self.m["relations"].values()
                                   if r["dst"] == ent and r["basis"].get("same_id")}
                want = self.pick.get(ent) or self.pick.get(ent.split(":")[-1])
                cands = [((e2, rid), rec) for (e2, rid), rec in self.session.records.items()
                         if e2 in ok_ents and (want is None or want(rec))]
                cands.sort(key=lambda c: (not fits(c[1]), c[0] in self.bad_records))  # stable: listed order kept
                if not cands:
                    return None
                (e2, rid), rec = cands[0]
                out[k] = rec.get(field, rid) if e2 == ent else rid
                self.last_bound = (e2, rid)
                continue
            vals = o["params"].get(k, {}).get("values", {})
            if vals:
                out[k] = max(sorted(vals), key=lambda v: vals[v])
                continue
            return None
        return out

    def next_action(self, goal: str) -> tuple[Action | None, dict[str, Any]]:
        q = MapQuery(self.m, self.adapter)
        st = self.session.state
        at = st if st in self.m["resources"] and self.m["resources"][st]["kind"] == "screen" else None
        route = q.how_to_reach(goal, have=self.session.have(), at=at, flags=self.session.flags, banned=self.failed)
        for r in [route] + list(route.get("alternatives", [])):
            if r.get("status") in ("known", "unverified") and r.get("steps"):
                step = r["steps"][0]
                vals = self.bind(step, r["steps"][1:])
                act = issue(self.m["operations"][step["op"]], vals) if vals is not None else None
                if act is not None:
                    return act, {"route": [s["op"] for s in r["steps"]], "step": step}
        return None, {"route": None, "status": route.get("status"), "reason": route.get("reason")}

    def observe(self, action: str, args: dict[str, Any], ok: bool, obs: str, plan: dict[str, Any]) -> None:
        ev = self.adapter.parse(action, args, ok, obs)
        tgt = self.m if self.online else self.shadow
        flags = dict(self.session.flags)
        rep = Learner(tgt).observe(ev, f"{self.session.episode}:{len(self.log)}", self.session)
        if not ev.ok and plan.get("step"):
            t = self.m["transitions"].get(plan["step"]["edge"])
            sp = self.m.split_of(t) if t else None
            if sp and sp[0] in flags and sp[1].get(str(flags[sp[0]]), "ok") != "ok":
                # a failure the map explains by the state it was tried in: the edge is fine, the record was not
                if self.last_bound:
                    self.bad_records.add(self.last_bound)
            else:
                self.failed.add(plan["step"]["edge"])
        self.log.append({"action": action, "args": args, "ok": ev.ok, "planned": bool(plan.get("step")),
                         "op": ev.op, "tkey": rep.get("tkey")})


def navigate(env: Any, goal: str, done: Callable[[Any], bool], *, smap: SMap | None, budget: int = 12,
             given: dict[str, Any] | None = None, pick: dict[str, Any] | None = None, adapter: Any = None,
             fallback: Callable[[Any, list[dict[str, Any]]], Action | None] | None = None,
             online: bool = True) -> dict[str, Any]:
    """Run one navigation task. ``smap=None``: the fallback policy alone (the no-map condition)."""
    pol = RoutePolicy(smap if smap is not None else SMap(), adapter=adapter, given=given, pick=pick, online=online)
    hist: list[dict[str, Any]] = []
    steps = invalid = planned = 0
    while steps < budget and not done(env):
        act, plan = pol.next_action(goal) if smap is not None else (None, {})
        if act is None:
            plan = {}
            act = fallback(env, hist) if fallback else None
            if act is None:
                break
        ok, obs = env.execute(*act)
        steps += 1
        pol.observe(act[0], act[1], ok, obs, plan)
        ok2 = pol.log[-1]["ok"]
        invalid += 0 if ok2 else 1
        planned += 1 if plan.get("step") else 0
        hist.append({"action": act[0], "args": act[1], "ok": ok2, "obs": obs})
    return {"success": bool(done(env)), "steps": steps, "invalid": invalid, "planned_steps": planned}


__all__ = ["RoutePolicy", "navigate", "issue"]
