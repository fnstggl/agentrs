"""Task-start map briefing (``SWMConfig.smap_brief``): the ONE way the structural map speaks to the executor.

A few lines in the system prompt at turn 0 with the route for THIS kind of request -- which operations, in what
order, which answer feeds which argument (the map's value-flow edges), and argument pitfalls with their observed
fix. Nothing is said later in the task (no hints, no tool); mid-task items hurt (results/swm3/audit3/FINDINGS.md).

Everything is deterministic (no LLM) and derived from two stores:

* the structural map (``<root>/smap``): operation nodes, how each was issued (``call``), parameter sources
  (``params[*].sources`` / ``flows``: operation -> entity field -> parameter), failure modes with fixes, confidence;
* the ROUTE RECORD (``<root>/smap_brief/record.json``, this module): one compact line per GRADED learning episode --
  content words of the request, the operations that succeeded (map ids, first-use order), the scalar score, the
  number of discovery actions (documentation reads) and failed calls, and whether a briefing was served. Only
  agent-visible material plus the scalar score; a frozen run (``learn=False``) writes nothing.

The gate (``decide``; every decision is returned with its reason and written to ``trace["smap"]["briefing"]``).
A briefing is served only when ALL hold; the first rule that fails names the reason:

1. ``no_record`` / ``no_similar_success`` -- at least ``MIN_SUPPORT`` (2) earlier episodes whose request is like
   this one scored 100. "Like": at least half of the content words in common (Jaccard >= ``MATCH_SIM``; quoted
   spans, numbers and id-like tokens are not content words). With ``scope="kind+service"`` (NOT the default) a
   request with no like success may still get the operations of the SERVICES IT NAMES that >= ``CORE_SHARE`` of
   the full-score requests using that service needed -- a short directory instead of an ordered route, marked
   ``scope: service`` in the trace, with its own utility record. The default scope "kind" never does this. Two, because one success can be luck
   and it is the bar the rest of the system uses for "seen again" (``rulecheck.MIN_SUPPORT``,
   ``record.L2_MIN_INSTANCES``). Similarity to SUCCESSFUL episodes of this kind is what keeps other task kinds out:
   no operation enters the briefing because its name resembles a word of the request.
2. ``no_common_route`` -- the route is the operations that at least ``CORE_SHARE`` (60%, and >= 2) of those
   episodes used; an operation one episode happened to use is not part of the kind's route.
3. ``route_broken`` -- every operation of the route is still in the map with an argument pattern that works: not
   regressed, confidence >= ``MIN_OP_P`` (0.6, the map plugin's own floor for suggesting a step). A stale route is
   worse than none.
4. ``utility_off`` -- the utility record has not switched this route off (below).
5. ``nothing_to_navigate`` -- when every operation of the route is a tool listed in the prompt and the environment
   lists at most ``SMALL_ENV_TOOLS`` tools, the order of calls is not what the agent lacks (the prompt already
   shows every operation with its schema): the chain is NOT served. Only a known failure with a fix observed
   >= ``FIX_MIN`` times on a route operation is passed on (``pitfalls_only``); without one, nothing.
6. ``over_budget`` -- the text fits ``budget`` tokens (default 250) after structural shortening (pitfalls beyond the
   first, then argument details that are not value-flow edges); a route is never cut in the middle.
7. ``holdout`` -- in LEARNING runs every ``HOLDOUT_EVERY``-th eligible request of a route is deliberately not
   served: the control group of the utility record. Never in a frozen run.

The utility record. For a route (the hash of its operation chain) the record compares the requests that were served
it with like requests that were not (the holdouts made since serving began when there are >= 2 of them, else every
unserved like request). After ``TRIAL_N`` (3) served requests the route keeps being served only if it HELPS: the
mean score is higher by more than ``SCORE_EPS``, or the score is not lower by more than ``SCORE_EPS`` and the mean
wasted effort (discovery actions + failed calls) is lower by at least ``EFFORT_GAIN`` (half an action per request).
Otherwise it is switched off (sticky; recorded with the numbers) until the route itself changes. Three served
requests is the smallest sample in which a single unlucky episode cannot decide alone when scores are 0 / 1.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Iterable

from swm2.runtime.loop import BasePlugin

from .model import SMap
from .query import MapQuery, toks
from .store import SMapStore

FORMAT = "swm3.smap.brief/1"
MIN_SUPPORT = 2
MATCH_SIM = 0.5
CORE_SHARE = 0.6
MIN_OP_P = 0.6
SMALL_ENV_TOOLS = 30
FIX_MIN = 2
TRIAL_N = 3
HOLDOUT_EVERY = 5
SCORE_EPS = 0.05
EFFORT_GAIN = 0.5
MAX_SIG = 48
MAX_EPISODES = 2000
MAX_STEPS = 8          # a longer common chain is not "a few lines": not served (over_budget)
HEAD = ("[map route] Earlier requests like this one were completed ({n}x, full score) with these calls, in this "
        "order. They and their argument names are known to work here: there is no need to look them up again. "
        "\"<- step N\" = take the value from that step's answer. Follow the request itself where it differs.")
HEAD_SERVICES = ("[map] Calls of {s} that most earlier full-score requests using it needed ({n} requests). They and "
                 "their argument names are known to work here: there is no need to look them up again. \"<- step N\" = "
                 "the value comes from that call's answer. Use only what this request needs.")
HEAD_PITFALLS = "[map] Known failure(s) of calls that requests like this one use, with the fix that worked:"
_STAMP = re.compile(r"^\s*Current timestamp:\s*\d+\s*", re.I)
_QUOTED = re.compile(r"(?<![A-Za-z0-9])'[^'\n]{1,80}'(?![A-Za-z0-9])|\"[^\"\n]{1,80}\"")


def approx_tokens(text: str) -> int:
    return max(1, len(text) // 4) if text else 0


def signature(instruction: str) -> list[str]:
    """Content words of a request: lower-cased word stems without stop words, numbers, id-like tokens (anything
    holding a digit) and quoted spans (a quoted span is a value of this request) -- what two requests of one kind
    share, not the record they are about."""
    out: list[str] = []
    text = _QUOTED.sub(" ", _STAMP.sub("", str(instruction or "")))
    for t in toks(text):
        if len(t) >= 3 and not re.search(r"\d", t) and t not in out:
            out.append(t)
    return sorted(out)[:MAX_SIG]


def chain_key(ops: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(ops).encode()).hexdigest()[:12]


# ====================================================================================================== the record
def new_record() -> dict[str, Any]:
    return {"format": FORMAT, "seq": 0, "episodes": {}, "routes": {}}


class RouteRecord:
    """``<root>/smap_brief/record.json`` (atomic replace). Episodes are keyed by their evidence id, so a task
    re-run after a kill replaces its line instead of adding one."""

    def __init__(self, root: str | Path) -> None:
        self.dir = Path(root) / "smap_brief"
        self.path = self.dir / "record.json"
        self.d = new_record()
        if self.path.exists():
            d = json.loads(self.path.read_text())
            if d.get("format") == FORMAT:
                self.d = d

    def save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(self.d, sort_keys=True, separators=(",", ":")))
        os.replace(tmp, self.path)

    def episodes(self) -> list[dict[str, Any]]:
        return sorted(self.d["episodes"].values(), key=lambda e: e["n"])

    def add(self, episode: str, *, instruction: str, steps: list[dict[str, Any]], score: float, success: bool,
            decision: dict[str, Any] | None) -> dict[str, Any]:
        """One graded learning episode. ``steps``: [{"op", "ok", "kind", "skip"}] in order (the map's ids)."""
        old = self.d["episodes"].get(episode)
        if old is None:
            self.d["seq"] = int(self.d["seq"]) + 1
        ops: list[str] = []
        for s in steps:
            if s.get("ok") and not s.get("skip") and s.get("kind") != "doc" and s["op"] not in ops:
                ops.append(s["op"])
        dec = decision or {}
        e = {"id": episode, "n": old["n"] if old else int(self.d["seq"]), "sig": signature(instruction), "ops": ops[:40],
             "ok": bool(success), "score": round(float(score), 4),
             "disc": sum(1 for s in steps if s.get("kind") == "doc"),
             "fails": sum(1 for s in steps if not s.get("ok") and not s.get("skip") and s.get("kind") != "doc"),
             "actions": len(steps), "apps": services_of(ops), "route": dec.get("route"),
             "served": bool(dec.get("served")), "services": list(dec.get("services") or []),
             "mode": dec.get("mode") or ""}
        self.d["episodes"][episode] = e
        if len(self.d["episodes"]) > MAX_EPISODES:
            oldest = min(self.d["episodes"].values(), key=lambda x: x["n"])
            del self.d["episodes"][oldest["id"]]
        return e


# ====================================================================================================== matching
def similarity(a: Iterable[str], b: Iterable[str]) -> float:
    """Jaccard of two signatures: the share of content words two requests have in common."""
    a, b = set(a), set(b)
    return round(len(a & b) / len(a | b), 4) if a and b else 0.0


def services_of(ops: Iterable[str]) -> list[str]:
    """Services of URL-level operations (``<method>_<service>/<route>``); plain tools name none."""
    out = set()
    for o in ops:
        m = re.match(r"^(get|post|put|patch|delete|head|options)_([^/]+)/", str(o))
        if m:
            out.add(m.group(2))
    return sorted(out)


def like_episodes(eps: list[dict[str, Any]], sig: list[str]) -> list[dict[str, Any]]:
    """Recorded requests of the kind at hand: at least half of the content words in common."""
    return [e for e in eps if similarity(sig, e["sig"]) >= MATCH_SIM]


def service_route(eps: list[dict[str, Any]], named: set[str], ren: dict[str, str], min_support: int
                  ) -> tuple[list[str], list[dict[str, Any]], list[str]]:
    """Scope "kind+service": for each service the request NAMES, the operations of that service that >= CORE_SHARE
    of the full-score requests which used the service needed. -> (operations, those requests, services covered)."""
    ops: list[str] = []
    used: dict[str, dict[str, Any]] = {}
    covered = []
    for svc in sorted(named):
        succ = [e for e in eps if e["ok"] and svc in (e.get("apps") or [])]
        if len(succ) < max(1, min_support):
            continue
        core = [o for o in _core(succ, ren) if services_of([o]) == [svc]]
        if core:
            covered.append(svc)
            ops += [o for o in core if o not in ops]
            used.update({e["id"]: e for e in succ})
    return ops, sorted(used.values(), key=lambda e: e["n"]), covered


def _renames(smap: SMap) -> dict[str, str]:
    """Operation ids that were merged into a route template after an episode was recorded -> their id now."""
    ren = {x["from"]: x["to"] for x in smap.d.get("rekeyed") or []}

    def final(o: str) -> str:
        for _ in range(8):
            if o not in ren:
                break
            o = ren[o]
        return o
    return {k: final(k) for k in ren}


def _core(succ: list[dict[str, Any]], ren: dict[str, str]) -> list[str]:
    """Operations that >= CORE_SHARE (and >= MIN_SUPPORT) of the like successes used, in their mean order of first
    use."""
    need = max(MIN_SUPPORT, math.ceil(CORE_SHARE * len(succ) - 1e-9))
    pos: dict[str, list[float]] = {}
    for e in succ:
        ops = list(dict.fromkeys(ren.get(o, o) for o in e["ops"]))
        for i, o in enumerate(ops):
            pos.setdefault(o, []).append(i / max(1, len(ops) - 1) if len(ops) > 1 else 0.0)
    keep = {o: sum(p) / len(p) for o, p in pos.items() if len(p) >= need}
    return sorted(keep, key=lambda o: (round(keep[o], 4), o))


def _flow_order(ops: list[str], smap: SMap) -> list[str]:
    """Stable re-order so that an operation observed to FEED another one's parameter comes first."""
    out = list(ops)
    for _ in range(len(out)):
        moved = False
        for i, o in enumerate(out):
            prods = {p for prm in (smap["operations"][o].get("params") or {}).values()
                     for fl in (prm.get("flows") or {}).values() for p in fl}
            late = [j for j in range(i + 1, len(out)) if out[j] in prods and o not in {
                p for prm in (smap["operations"][out[j]].get("params") or {}).values()
                for fl in (prm.get("flows") or {}).values() for p in fl}]
            if late:
                out.insert(i, out.pop(late[0]))
                moved = True
                break
        if not moved:
            break
    return out


# ====================================================================================================== utility
def _mean(xs: list[float]) -> float:
    return round(sum(xs) / len(xs), 4) if xs else 0.0


def utility(route: str, like: list[dict[str, Any]]) -> dict[str, Any]:
    """Served vs not-served outcomes of a route among the requests like the one at hand (see module docstring)."""
    served = [e for e in like if e.get("served") and e.get("route") == route]
    unserved = [e for e in like if not e.get("served")]
    first = min((e["n"] for e in served), default=None)
    controls = [e for e in unserved if first is not None and e["n"] > first]
    base = controls if len(controls) >= MIN_SUPPORT else unserved
    eff = lambda e: e["disc"] + e["fails"]  # noqa: E731
    u = {"n_served": len(served), "n_unserved": len(base), "control": "holdouts" if base is controls else "all unserved",
         "score_served": _mean([e["score"] for e in served]), "score_unserved": _mean([e["score"] for e in base]),
         "effort_served": _mean([float(eff(e)) for e in served]), "effort_unserved": _mean([float(eff(e)) for e in base])}
    if len(served) < TRIAL_N or len(base) < MIN_SUPPORT:
        u.update(verdict="on trial", helps=None)
        return u
    better = u["score_served"] > u["score_unserved"] + SCORE_EPS
    same = u["score_served"] >= u["score_unserved"] - SCORE_EPS
    cheaper = u["effort_served"] <= u["effort_unserved"] - EFFORT_GAIN
    u["helps"] = bool(better or (same and cheaper))
    u["verdict"] = ("higher score" if better else "same score, less wasted effort" if u["helps"] else
                    "lower score" if not same else "same score, no less wasted effort")
    return u


# ====================================================================================================== rendering
def _op_name(op: str, o: dict[str, Any]) -> str:
    call = o.get("call") or {}
    if call.get("url"):
        return f"{call.get('method', 'GET')} {call['url']}"
    if o.get("located") and call.get("tool"):
        return f"{call['tool']}({', '.join(f'{k}={v}' for k, v in (call.get('args') or {}).items())})"
    return str(call.get("tool") or op)


def _short(k: str) -> str:
    part, _, name = k.rpartition(".")
    if part == "path":
        return "{" + name + "}"
    return name if part in ("arg", "body", "query", "") else k


def _pitfall(o: dict[str, Any]) -> str | None:
    best = None
    for err, f in sorted((o.get("failures") or {}).items()):
        if f.get("class") == "avail" or not f.get("fixes"):
            continue
        fix, n = sorted(f["fixes"].items(), key=lambda kv: (-kv[1], kv[0]))[0]
        if n >= FIX_MIN and fix != "retry unchanged" and (best is None or n > best[0]):
            best = (n, err, fix)
    if best is None:
        return None
    fix = re.sub(r"\b(arg|body|query)\.", "", best[2])
    return f"fails with \"{best[1][:70]}\" -> fix that worked {best[0]}x: {fix[:70]}"


def route_steps(ops: list[str], smap: SMap, adapter: Any = None) -> list[dict[str, Any]]:
    """The route as data: per operation its call, where each argument comes from, its pitfall."""
    mq = MapQuery(smap, adapter)
    idx = {o: i + 1 for i, o in enumerate(ops)}
    out = []
    for op in ops:
        o = smap["operations"][op]
        n_ok = max(1, o["ev"]["n_for"])
        flows, plain = [], []
        for k in sorted(o.get("params") or {}):
            p = o["params"][k]
            if k.startswith("?.") or p.get("n_ok", 0) * 2 < n_ok:   # an argument of fewer than half the successes
                continue
            src = mq.param_source(o, k)
            y = src["fact"][5:] if src.get("fact") else ""
            prods = sorted(((n, q) for q, n in ((p.get("flows") or {}).get(y) or {}).items()
                            if q in idx and idx[q] < idx[op]), key=lambda x: (-x[0], idx[x[1]]))
            if prods:
                flows.append({"arg": _short(k), "step": idx[prods[0][1]], "field": y.rsplit(".", 1)[-1], "n": prods[0][0]})
            elif src["how"].startswith(("constant ", "one of ")):
                plain.append(f"{_short(k)}: {src['how'][:50]}")
            else:
                plain.append(_short(k))
        out.append({"op": op, "call": _op_name(op, o), "flows": flows, "args": plain, "pitfall": _pitfall(o),
                    "evidence": f"ok {o['ev']['n_for']}/{o['ev']['n_for'] + o['ev']['n_against']}"})
    return out


def render(steps: list[dict[str, Any]], n_support: int, *, level: int = 0, head: str | None = None) -> str:
    """level 0: everything; 1: only the first pitfall; 2: also no plain argument names (value-flow edges stay)."""
    lines = [head or HEAD.format(n=n_support)]
    shown_pit = 0
    for i, s in enumerate(steps, 1):
        parts = [f"{i}. {s['call']}"]
        args = [f"{f['arg']} <- step {f['step']} {f['field']}" for f in s["flows"]] + (s["args"] if level < 2 else [])
        if args:
            parts.append("args: " + ", ".join(args[:8]))
        if s["pitfall"] and (level == 0 or shown_pit == 0):
            parts.append(s["pitfall"])
            shown_pit += 1
        lines.append("; ".join(parts))
    return "\n".join(lines)


def render_pitfalls(steps: list[dict[str, Any]]) -> str:
    lines = [f"- {s['call']}: {s['pitfall']}" for s in steps if s["pitfall"]]
    return "\n".join([HEAD_PITFALLS] + lines) if lines else ""


def op_broken(smap: SMap, op: str) -> str:
    """Why an operation may not be part of a served route ('' = it may). Judged on its argument patterns that
    WORK: a failure of another pattern (a missing argument, with its fix) is a pitfall to pass on, not a broken
    operation."""
    o = smap["operations"].get(op)
    if o is None:
        return "not in the map"
    trs = [t for _, t in smap.transitions_of(op) if t["ev"]["n_for"] > 0]
    if not trs:
        return "never executed"
    live = [t for t in trs if not t["regressed"]]
    if not live:
        return "regressed"
    p = max(smap.conf(t) for t in live)
    return f"confidence {p} < {MIN_OP_P}" if p < MIN_OP_P else ""


# ====================================================================================================== the gate
def decide(smap: SMap, record: dict[str, Any], instruction: str, *, env_tools: Iterable[str] = (),
           budget: int = 250, learn: bool = False, min_support: int = MIN_SUPPORT, adapter: Any = None,
           scope: str = "kind") -> dict[str, Any]:
    """-> {"served", "why", "tokens", "text", "mode", "route", "ops", "support", "like", "utility", ...}. Pure
    function of (map, record, request text, listed tools, budget, learn)."""
    out: dict[str, Any] = {"served": False, "why": "", "tokens": 0, "text": "", "mode": "", "route": None,
                           "budget": int(budget)}
    eps = sorted((record.get("episodes") or {}).values(), key=lambda e: e["n"])
    if not eps:
        return {**out, "why": "no_record: no graded episode recorded yet"}
    sig = signature(instruction)
    like = like_episodes(eps, sig)
    succ = [e for e in like if e["ok"]]
    ren = _renames(smap)
    out.update(like=len(like), support=len(succ), scope="kind")
    services: list[str] = []
    if len(succ) < max(1, int(min_support)) and scope == "kind+service":
        named = set(MapQuery(smap, adapter).services_named(instruction))
        ops, succ_s, services = service_route(eps, named, ren, int(min_support))
        if ops:   # the request names services whose common operations are known: a directory, not an ordered route
            succ = succ_s
            like = [e for e in eps if set(e.get("apps") or []) & set(services)]
            out.update(like=len(like), support=len(succ), scope="service", services=services)
    if len(succ) < max(1, int(min_support)):
        return {**out, "why": f"no_similar_success: {len(succ)} like request(s) with a full score, {min_support} needed"}
    ops = _core(succ, ren) if not services else ops
    if not ops:
        return {**out, "why": "no_common_route: the like successes share no operation"}
    for op in ops:
        bad = op_broken(smap, op)
        if bad:
            return {**out, "ops": ops, "why": f"route_broken: {op} {bad}"}
    ops = _flow_order(ops, smap)
    route = chain_key(ops)
    out.update(route=route, ops=ops)
    off = (record.get("routes") or {}).get(route) or {}
    u = utility(route, like)
    out["utility"] = u
    if off.get("status") == "off" or u.get("helps") is False:
        return {**out, "why": f"utility_off: {off.get('why') or u['verdict']} (served {u['score_served']} / "
                              f"{u['effort_served']} wasted actions over {u['n_served']}, not served "
                              f"{u['score_unserved']} / {u['effort_unserved']} over {u['n_unserved']})"}
    steps = route_steps(ops, smap, adapter)
    listed = set(env_tools)
    unlisted = [op for op in ops if (smap["operations"][op].get("call") or {}).get("url")
                or smap["operations"][op].get("located") or op not in listed]
    out["unlisted_ops"] = len(unlisted)
    if not unlisted and len(listed) <= SMALL_ENV_TOOLS:
        text = render_pitfalls(steps)
        if not text or approx_tokens(text) > budget:
            return {**out, "why": f"nothing_to_navigate: all {len(ops)} route operations are among the "
                                  f"{len(listed)} tools listed in the prompt and none has a known failure with a fix"
                                  + ("" if not text else " that fits the budget")}
        mode = "pitfalls"
    else:
        if len(ops) > MAX_STEPS:
            return {**out, "why": f"over_budget: the common route has {len(ops)} operations (> {MAX_STEPS})"}
        head = HEAD_SERVICES.format(n=len(succ), s=", ".join(services)) if services else None
        text = next((t for t in (render(steps, len(succ), level=lv, head=head) for lv in (0, 1, 2))
                     if approx_tokens(t) <= budget), "")
        if not text:
            return {**out, "why": f"over_budget: {approx_tokens(render(steps, len(succ), level=2))} tokens at the "
                                  f"shortest form, budget {budget}"}
        mode = "route"
    out["mode"] = mode
    if learn:
        k = sum(1 for e in eps if e.get("route") == route)
        if k % HOLDOUT_EVERY == HOLDOUT_EVERY - 1:
            return {**out, "why": f"holdout: eligible request {k + 1} of this route is a control for the utility "
                                  "record"}
    return {**out, "served": True, "text": text, "tokens": approx_tokens(text),
            "why": (f"route of {len(ops)} operation(s) from {len(succ)} like success(es); {len(unlisted)} not listed "
                    "in the prompt" if mode == "route" else
                    "pitfalls_only: small fully-listed environment, known failure with an observed fix")}


def settle(record: dict[str, Any], smap: SMap | None = None) -> list[dict[str, Any]]:
    """After an episode was added: switch off every route whose utility record now says it does not help (sticky).
    -> the routes switched off by this call."""
    eps = sorted(record["episodes"].values(), key=lambda e: e["n"])
    changed = []
    for route in sorted({e["route"] for e in eps if e.get("served") and e.get("route")}):
        if (record["routes"].get(route) or {}).get("status") == "off":
            continue
        # like requests of a route: those like its served ones (the neighbourhood the briefing was matched in)
        served = [e for e in eps if e.get("served") and e.get("route") == route]
        svcs = {x for s in served for x in (s.get("services") or [])}
        like = [e for e in eps if (set(e.get("apps") or []) & svcs if svcs else
                                   any(similarity(e["sig"], s["sig"]) >= MATCH_SIM for s in served))]
        u = utility(route, like)
        if u.get("helps") is False:
            record["routes"][route] = {"status": "off", "why": u["verdict"], "utility": u, "at": eps[-1]["id"]}
            changed.append({"route": route, **record["routes"][route]})
    return changed


# ====================================================================================================== the plugin
class MapBriefPlugin(BasePlugin):
    """Puts the route briefing into the executor's system prompt (turn 0) when the gate passes. No tool, no later
    note. The decision (served or not, why, tokens, route, utility numbers) is written to ``trace``."""

    name = "smap_brief"

    def __init__(self, root: str | Path, *, budget: int = 250, min_support: int = MIN_SUPPORT,
                 env_tools: Iterable[str] = (), learn: bool = False, trace: dict[str, Any] | None = None,
                 adapter: Any = None, scope: str = "kind") -> None:
        self.root, self.budget, self.min_support = Path(root), int(budget), int(min_support)
        self.scope = str(scope)
        self.env_tools, self.learn, self.adapter = list(env_tools), bool(learn), adapter
        self.trace = trace if trace is not None else {}
        self.decision: dict[str, Any] | None = None

    def brief(self, task: Any) -> str:
        try:
            store = SMapStore(self.root / "smap")
            if not store.exists():
                d = {"served": False, "why": "no_map: no structural map stored yet", "tokens": 0, "text": "",
                     "mode": "", "route": None, "budget": self.budget}
            else:
                d = decide(store.load(), RouteRecord(self.root).d, str(getattr(task, "instruction", "")),
                           env_tools=self.env_tools, budget=self.budget, learn=self.learn,
                           min_support=self.min_support, adapter=self.adapter, scope=self.scope)
        except Exception as ex:  # noqa: BLE001 -- a briefing is optional; the task goes on without it
            d = {"served": False, "why": f"error: {type(ex).__name__}: {ex}"[:200], "tokens": 0, "text": "",
                 "mode": "", "route": None, "budget": self.budget}
        self.decision = d
        self.trace.clear()
        self.trace.update({k: v for k, v in d.items() if k != "text"})
        if d["served"]:
            self.trace["sha256"] = hashlib.sha256(d["text"].encode()).hexdigest()[:16]
            self.trace["text"] = d["text"]
        return d["text"] if d["served"] else ""


def record_episode(root: str | Path, episode: str, *, instruction: str, steps: list[dict[str, Any]], score: float,
                   success: bool, decision: dict[str, Any] | None) -> dict[str, Any]:
    """Task end of a GRADED learning episode: add its line to the route record and settle the utility record."""
    rec = RouteRecord(root)
    e = rec.add(episode, instruction=instruction, steps=steps, score=score, success=success, decision=decision)
    off = settle(rec.d)
    rec.save()
    return {"recorded": True, "ops": len(e["ops"]), "discovery": e["disc"], "failed_calls": e["fails"],
            "switched_off": off}


__all__ = ["FORMAT", "MIN_SUPPORT", "MATCH_SIM", "CORE_SHARE", "MIN_OP_P", "SMALL_ENV_TOOLS", "FIX_MIN", "TRIAL_N",
           "HOLDOUT_EVERY", "SCORE_EPS", "EFFORT_GAIN", "MapBriefPlugin", "RouteRecord", "decide", "settle",
           "utility", "signature", "similarity", "like_episodes", "service_route", "services_of", "route_steps", "render", "render_pitfalls", "record_episode",
           "chain_key", "approx_tokens"]
