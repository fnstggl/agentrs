"""``SMapPlugin``: the structural map at run time (``swm2.runtime.loop`` plugin protocol).

* online construction -- ``after_action`` folds EVERY observed transition into a task-local overlay (a working copy
  of the persistent map) before the executor's next turn; ``on_task_end`` merges the task's steps into the
  persistent store (``<system root>/smap``; re-read, replayed, atomic write). ``online=False`` freezes the overlay
  during the task (ablation: learning happens only at the merge);
* ``brief(task)`` -- bounded text listing only the operations relevant to the task instruction;
* one executor tool ``map(query, args)`` over ``MapQuery`` (where_am_i, how_to_reach, which_operation,
  what_happens, replan, describe), compact output;
* a state-conditioned hint appended to the tool result after an action -- only for a known failure with an observed
  fix, a known state-dependent exception, or the next step of the route the executor asked for; bounded
  (``hint_tokens``), silent otherwise;
* utilization log -- every suggested item (channel, position, tokens, the operation suggested) and whether the
  executor's following action(s) used it, appended to ``<system root>/smap_utilization.jsonl``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from swm2.runtime.loop import BasePlugin, ToolResult, ToolSpec

from .adapters import AutoAdapter
from .model import Learner, Session, SMap, canon_event, confidence
from .query import QUERY_KINDS, MapQuery, toks
from .store import SMapStore

TOOL_DESCRIPTION = (
    "Query the learned map of this environment (built only from what was observed). query: "
    "'how_to_reach' {target: resource | entity | 'have:<entity>.<field>' | operation} -> ordered operations with "
    "where each parameter comes from; 'which_operation' {intent, entity?, verb?}; 'what_happens' {op, args?} -> "
    "observed outcomes, side effects, failure modes and fixes; 'where_am_i' {}; 'replan' {goal?} after an "
    "unexpected result; 'describe' {name} -> resource / entity schema. Answers say 'unknown' or 'unverified' when "
    "the map has no evidence.")


def approx_tokens(text: str) -> int:
    return max(1, len(text) // 4) if text else 0


def compact(res: Any, limit: int) -> str:
    """JSON for the executor, shortened structurally before it is cut."""
    res = json.loads(json.dumps(res, default=str))

    def dump() -> str:
        return json.dumps(res, separators=(",", ":"), default=str)
    for path in (("alternatives",), ("candidates",), ("transitions",)):
        while len(dump()) > limit and isinstance(res, dict) and len(res.get(path[0]) or []) > 1:
            res[path[0]].pop()
    if len(dump()) > limit and isinstance(res, dict):
        for st in (res.get("steps") or []) + [s for a in res.get("alternatives") or [] for s in a.get("steps", [])]:
            st.pop("edge", None)
            st.pop("needs", None)
    for key in ("needs_from", "at", "known_failure", "evidence"):
        if len(dump()) > limit and isinstance(res, dict):
            for st in (res.get("steps") or []) + [s for a in res.get("alternatives") or [] for s in a.get("steps", [])]:
                st.pop(key, None)
    s = dump()
    return s if len(s) <= limit else s[:limit - 14] + "...[truncated]"


def brief_lines(smap: SMap, instruction: str, budget_tokens: int, adapter: Any = None) -> list[tuple[str, str]]:
    """[(operation id, line)] relevant to the instruction, best first, within the budget. Executed operations only."""
    q = set(toks(instruction))
    mq = MapQuery(smap, adapter)
    scored = []
    for op, o in smap["operations"].items():
        if o["ev"]["n_for"] == 0:
            continue
        name = set(toks(op + " " + o["label"]))
        ent = set(toks((smap["resources"].get(o["resource"]) or {}).get("entity") or ""))
        s = 2.0 * len(q & name) + 1.0 * len(q & set(toks(o["purpose"]))) + 1.0 * len(q & ent)
        if s > 0:
            scored.append((round(s * (0.5 + confidence(o)), 3), op))
    scored.sort(key=lambda x: (-x[0], x[1]))
    out, used = [], 0
    for _, op in scored:
        o = smap["operations"][op]
        ev = o["ev"]
        parts = [f"- {op}  ok {ev['n_for']}/{ev['n_for'] + ev['n_against']}"]
        ps = []
        for k in sorted(o["params"]):
            b = mq.param_source(o, k)
            ps.append(k + (f"<-{b['fact'][5:]}" if b.get("fact") else ""))
        if ps:
            parts.append("params: " + ", ".join(ps[:8]))
        av = mq.availability(op)
        if av:
            parts.append(av[0][:110])
        fails = sorted(o["failures"].items(), key=lambda kv: -kv[1]["n"])[:1]
        if fails and fails[0][1]["fixes"]:
            fix = max(fails[0][1]["fixes"], key=fails[0][1]["fixes"].get)
            parts.append(f"fails \"{fails[0][0][:60]}\" -> {fix[:60]}")
        line = "; ".join(parts)
        if used + approx_tokens(line) + 1 > budget_tokens:
            break
        used += approx_tokens(line) + 1
        out.append((op, line))
    return out


BRIEF_HEAD = "[environment map: operations observed in earlier tasks; ask the tool map(query, args) for routes]"


class SMapPlugin(BasePlugin):
    name = "smap"

    def __init__(self, store: SMapStore | str | Path, *, adapter: Any = None, learn: bool = True, serve: bool = True,
                 online: bool = True, brief_tokens: int = 300, hint_tokens: int = 60, tool_chars: int = 1800,
                 util_log: str | Path | None = None, episode: str | None = None, min_hint_p: float = 0.6,
                 trace: dict[str, Any] | None = None) -> None:
        self.store = store if isinstance(store, SMapStore) else SMapStore(store)
        self.adapter = adapter or AutoAdapter()
        self.learn, self.serve, self.online = learn, serve, online
        self.brief_tokens, self.hint_tokens, self.tool_chars = int(brief_tokens), int(hint_tokens), int(tool_chars)
        self.util_log = Path(util_log) if util_log else None
        self.episode = episode
        self.min_hint_p = min_hint_p
        self.trace = trace if trace is not None else {}
        self.view, self.shadow = SMap(), SMap()
        self.ops: list[str] = []
        self.outcomes: list[tuple[bool, str, bool]] = []   # per executed step: (ok, event kind, skip), as self.ops
        self.session = Session()
        self.steps: list[tuple[str, dict, bool, str]] = []
        self.items: list[dict[str, Any]] = []
        self.route: dict[str, Any] | None = None
        self._open_hints: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ utilization bookkeeping
    def _item(self, channel: str, position: int, kind: str, op: str | None, text: str, *, turn: int = -1,
              step: int = -1, **extra: Any) -> dict[str, Any]:
        it = {"episode": self.episode, "channel": channel, "position": position, "kind": kind, "op": op,
              "text": text[:240], "tokens": approx_tokens(text), "turn": turn, "after_step": step,
              "followed": None, "followed_at_step": None, **extra}
        self.items.append(it)
        return it

    # ------------------------------------------------------------------ runtime hooks
    def brief(self, task: Any) -> str:
        self.episode = self.episode or str(getattr(task, "id", "task"))
        base = self.store.load()
        self.view = base.copy()
        self.session = Session(episode=self.episode)
        self.steps, self.items, self.route, self._open_hints, self.ops, self.shadow = [], [], None, [], [], SMap()
        self.outcomes = []
        self.trace.update(map_version=base.d["version"], counts_at_start=base.counts(), online=self.online,
                          learn=self.learn, serve=self.serve)
        if not self.serve:
            return ""
        lines = brief_lines(self.view, str(getattr(task, "instruction", ""))[:2000], self.brief_tokens
                            - approx_tokens(BRIEF_HEAD) - 1, self.adapter)
        if not lines:
            self.trace["brief_tokens"] = 0
            return ""
        for i, (op, line) in enumerate(lines):
            self._item("brief", i, "operation", op, line)
        text = BRIEF_HEAD + "\n" + "\n".join(l for _, l in lines)
        self.trace["brief_tokens"] = approx_tokens(text)
        return text

    def tools(self, task: Any) -> list[ToolSpec]:
        if not self.serve:
            return []
        return [ToolSpec(name="map", description=TOOL_DESCRIPTION, plugin=self.name, handler=self._tool,
                         parameters={"type": "object", "properties": {
                             "query": {"type": "string", "enum": list(QUERY_KINDS)},
                             "args": {"type": "object"}}, "required": ["query"]})]

    def query(self, kind: str, args: dict[str, Any] | None = None, last: Any = None) -> dict[str, Any]:
        """The six queries against the current overlay, in the state of this task."""
        a = dict(args or {})
        q = MapQuery(self.view, self.adapter)
        st = self.session.state
        at = st if st in self.view["resources"] and self.view["resources"][st]["kind"] == "screen" else None
        have = sorted(self.session.have() | set(a.get("have") or []))
        obs = (a.get("action") or (last.action if last else ""), a.get("args") if a.get("action") else
               (last.args if last else {}), bool(a.get("ok", last.ok if last else True)),
               a.get("observation") or (last.observation if last else ""))
        if kind == "where_am_i":
            if not obs[0]:
                return {"recognized": False, "state": None, "reason": "no action taken yet in this task"}
            return q.where_am_i(*obs, session=self.session)
        flags = {**self.session.flags, **{f"svc:{k}": v for k, v in self.session.svc.items()}}
        if kind == "how_to_reach":
            res = q.how_to_reach(str(a.get("target") or a.get("goal") or ""), have=have, at=at, flags=flags)
            if res.get("steps"):
                self.route = res
            return res
        if kind == "which_operation":
            return q.which_operation(str(a.get("intent", "")), entity=str(a.get("entity", "")),
                                     verb=str(a.get("verb", "")), k=int(a.get("k", 4)))
        if kind == "what_happens":
            op = str(a.get("op") or a.get("operation") or "")
            if op not in self.view["operations"] and a.get("action"):
                op = q.parse(a["action"], a.get("args") or {}, True, "", self.session).op
            if op not in self.view["operations"] and f"{op}@{st}" in self.view["operations"]:
                op = f"{op}@{st}"
            return q.what_happens(op, a.get("args") if not a.get("action") else None)
        if kind == "replan":
            goal = str(a.get("goal") or a.get("target") or (self.route or {}).get("goal") or "")
            if not goal:
                return {"status": "unknown", "reason": "no goal given and no earlier how_to_reach in this task"}
            if not obs[0]:
                return {"route": q.how_to_reach(goal, have=have, at=at, flags=flags)}
            res = q.replan(goal, *obs, have=have, session=self.session)
            if res["route"].get("steps"):
                self.route = res["route"]
            return res
        if kind == "describe":
            return q.describe(str(a.get("name") or a.get("resource") or a.get("entity") or ""))
        return {"status": "error", "reason": f"unknown query {kind!r}; one of {', '.join(QUERY_KINDS)}"}

    def _tool(self, ctx: Any, args: dict[str, Any]) -> ToolResult:
        kind = str(args.get("query", ""))
        a = args.get("args") if isinstance(args.get("args"), dict) else {}
        last = ctx.transitions[-1] if ctx.transitions else None
        res = self.query(kind, a, last)
        text = compact(res, self.tool_chars)
        step = len(ctx.transitions) - 1
        route = res.get("route", res) if isinstance(res, dict) else {}
        ops = [s["op"] for s in route.get("steps") or []] or [c["op"] for c in res.get("candidates") or []] \
            or ([res["op"]] if res.get("op") else [])
        for i, op in enumerate(ops):
            self._item("tool", i, kind, op, text if i == 0 else op, turn=ctx.turn, step=step,
                       status=route.get("status") or res.get("status"))
        if not ops:
            self._item("tool", 0, kind, None, text, turn=ctx.turn, step=step, status=res.get("status"))
        self.trace.setdefault("queries", []).append({"turn": ctx.turn, "after_step": step, "query": kind, "args": a,
                                                     "chars": len(text), "status": res.get("status")})
        return ToolResult(True, text)

    def after_action(self, ctx: Any, tr: Any) -> str | None:
        ev = canon_event(self.view if self.online else self.shadow,
                         self.adapter.parse(tr.action, tr.args, tr.ok, tr.observation), self.session)
        if ev.located:
            ev.op = f"{ev.op}@{self.session.state or ev.app + '/@start'}"
        for it in self._open_hints:  # did this action do what the last hint suggested?
            it["followed"] = bool(ev.op == it["op"] and (not it.get("add") or all(k in ev.params for k in it["add"])))
            it["followed_at_step"] = tr.step if it["followed"] else None
            it["next_op"] = ev.op
        self._open_hints = []
        self.steps.append((tr.action, dict(tr.args), bool(tr.ok), str(tr.observation)))
        # online: fold the transition into the overlay now; frozen: only track what was seen (a scratch map)
        rep = Learner(self.view if self.online else self.shadow).observe(ev, f"{self.episode}:{tr.step}", self.session)
        ren = rep.get("rekeyed") or {}
        if ren:  # provisional operations were merged into their template: earlier ids now mean the template
            self.ops = [ren.get(o, o) for o in self.ops]
            for it in self.items:
                it["op"] = ren.get(it["op"], it["op"])
        self.ops.append(rep.get("op", ev.op))  # the map's own id of the executed step (routes.operation_key)
        self.outcomes.append((bool(ev.ok), str(ev.kind), bool(ev.skip)))
        if not self.serve or ev.skip or ev.kind == "doc":
            return None
        hint = self._hint(ev)
        if hint is None:
            return None
        text, kind, op, extra = hint
        text = text[:self.hint_tokens * 4]
        self._open_hints.append(self._item("hint", 0, kind, op, text, turn=ctx.turn, step=tr.step, **extra))
        return text

    def operation_key(self, action: str, args: dict[str, Any] | None) -> str:
        """The id the CURRENT overlay gives a raw step (``swm2.smap.routes.operation_key`` with the overlay's
        routing knowledge): what a controller must compare ``smap:`` items against."""
        from .routes import operation_key  # noqa: PLC0415
        return operation_key(action, args, (self.view if self.online else self.shadow).routing,
                             self.session.known)

    def _hint(self, ev: Any) -> tuple[str, str, str, dict[str, Any]] | None:
        m = self.view
        o = m["operations"].get(ev.op)
        if o is None:
            return None
        if not ev.ok:
            f = o["failures"].get(ev.error)
            if f and f["fixes"]:
                fix, n = sorted(f["fixes"].items(), key=lambda kv: (-kv[1], kv[0]))[0]
                add = [x.strip() for x in fix.split(";")[0][4:].split(",")] if fix.startswith("add ") else []
                op2 = fix[9:].split(",")[0].strip() if fix.startswith("first do ") else ev.op
                return (f"map: known failure of {ev.op} (seen {f['n']}x). Fix observed {n}x: {fix}.", "fix", op2,
                        {"add": add})
            for _, t in m.transitions_of(ev.op):
                sp = m.split_of(t)
                if sp:
                    okv = sorted(v for v, c in sp[1].items() if c == "ok")
                    return (f"map: {ev.op} depends on {sp[0]}: works when {sp[0]} in {okv}, fails otherwise "
                            f"({t['ev']['n_for'] + t['ev']['n_against']} observations).", "exception", ev.op, {})
        if self.route and self.route.get("steps"):
            ops = [s["op"] for s in self.route["steps"]]
            if ev.ok and ev.op in ops and ops.index(ev.op) + 1 < len(ops):
                nxt = self.route["steps"][ops.index(ev.op) + 1]
                if nxt["verified"] and nxt["p"] >= self.min_hint_p:
                    ps = "; ".join(f"{k}: {v}" for k, v in list(nxt["params"].items())[:3])
                    return (f"map: next on your route to {self.route['goal']}: {nxt['op']} ({nxt['evidence']})"
                            + (f"; {ps}" if ps else ""), "next_step", nxt["op"], {})
            if not ev.ok and ev.op in ops:
                q = MapQuery(m, self.adapter)
                alt = q.how_to_reach(self.route["goal"], have=sorted(self.session.have()),
                                     banned=[s["edge"] for s in self.route["steps"] if s["op"] == ev.op])
                if alt.get("status") == "known" and alt["steps"] and alt["confidence"] >= self.min_hint_p:
                    self.route = alt
                    return (f"map: {ev.op} failed; a known alternative to {alt['goal']}: "
                            + " then ".join(s["op"] for s in alt["steps"][:3]), "alternative", alt["steps"][0]["op"], {})
        return None

    def on_task_end(self, ctx: Any, episode: Any) -> None:
        ops_in_order = self.ops
        # what the task-start briefing's route record needs (swm2.smap.briefing): the map's ids of the steps
        self.step_summary = [{"op": o, "ok": k[0], "kind": k[1], "skip": k[2]} for o, k in zip(self.ops, self.outcomes)]
        for it in self.items:
            if it["channel"] == "hint":
                it["followed"] = bool(it["followed"])
                continue
            later = [i for i, op in enumerate(ops_in_order) if op == it["op"] and i > it["after_step"]]
            it["followed"] = bool(later)
            it["followed_at_step"] = later[0] if later else None
        merged = self.store.merge_episode(self.episode, self.steps, self.adapter) if self.learn else {"merged": False}
        self.trace.update(merge=merged, steps=len(self.steps), suggestions=len(self.items),
                          followed=sum(1 for it in self.items if it["followed"]),
                          hints=sum(1 for it in self.items if it["channel"] == "hint"))
        if self.util_log is not None and self.items:
            self.util_log.parent.mkdir(parents=True, exist_ok=True)
            with open(self.util_log, "a", encoding="utf-8") as f:
                for it in self.items:
                    f.write(json.dumps(it, sort_keys=True, default=str) + "\n")


def smap_plugin_for(root: str | Path, *, learn: bool, serve: bool, online: bool = True, brief_tokens: int = 300,
                    hint_tokens: int = 60, env_name: str = "env", episode: str | None = None,
                    trace: dict[str, Any] | None = None, adapter: Any = None) -> SMapPlugin:
    """The plugin ``SWMv2`` adds with ``SWMConfig.smap_learn`` / ``smap_plugin``: store under ``<root>/smap``,
    utilization log ``<root>/smap_utilization.jsonl``."""
    root = Path(root)
    return SMapPlugin(SMapStore(root / "smap"), adapter=adapter or AutoAdapter(app=env_name), learn=learn, serve=serve,
                      online=online, brief_tokens=brief_tokens, hint_tokens=hint_tokens, episode=episode, trace=trace,
                      util_log=root / "smap_utilization.jsonl")


__all__ = ["SMapPlugin", "smap_plugin_for", "brief_lines", "compact", "TOOL_DESCRIPTION"]
