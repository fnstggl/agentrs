"""R3P: the live arm of policy-program synthesis (``SWMConfig.synth``).

Experience is a test suite, knowledge is an ENSEMBLE of K executable policy programs that each reproduce every graded
case of the current segment (``suite.consistent``), and the decision of a request is made in code:

  serving / test episode
    the executor looks up what it wants and makes its decision call -> ``SynthGuard.veto`` (the same hook compiled
    act skills call as their ``decision_guard``):
      1. the SYSTEM completes the facts (``closure``: every ``<x>_id`` value of a lookup answer is looked up with the
         read tool whose single required parameter is ``<x>_id`` -- the tool schemas only, no scenario knowledge);
      2. the surviving programs (consistent with ALL graded cases so far) run in the sandbox on the request;
      3. ``choose``: unanimous and the gate is met -> the system carries the decision out (``system:decision``), the
         executor only closes; split -> exploration in serving (a decision some surviving program proposes -- a
         surviving program never proposes a decision that failed on a case it treats alike --, the one that best
         separates them), plurality at test (marked low-confidence); no ensemble / errors -> the executor decides.
  after a graded serving episode (``after_episode``)
    the case joins the suite; every program is re-checked on the whole segment (a refuted one stops voting);
    every ``every`` cases (or when fewer than 3 survive, or failures cluster) the ensemble is re-synthesised:
    warm start = repair of the member's previous program from its failing cases; cold start after two failed repairs.
    If most members cannot be repaired within the parsimony bound (``loop.roster_ids``), the change-point scan runs
    (``split_scan``): "last consistent program before tau, a repair fitted to the cases after it from tau on";
    a zero-failure split accepted by a majority of members closes the segment (kept in ``segments``) and the new
    segment's programs decide from then on.

The gate (``gate``) -- from the offline learning curve (results/swm3/synth/RESULTS.md, section 3: single programs
are at 72 / 86-97 Hidden / FS with 40 cases, 93-98 with 70, and WORSE than the documents below 20-40):
  * fewer than ``n_min`` (40) graded cases: the executor decides as the plain agent does. Only on a SPLIT, from
    ``explore_min`` (20) cases on, a program proposal is tried, and the executor's own decision is taken whenever a
    surviving program proposes it (then the split is tested at no cost relative to the plain agent);
  * from ``n_min`` on: a unanimous decision is carried out when its signature (tool + the arguments that are not
    identifiers / numbers of this request) has at least one full score in the suite; an unsupported unanimous
    decision is carried out in serving only (it is the experiment; source ``program-unanimous-trial``) and left to
    the executor at test.

Generated code runs only through ``runner`` (``execbox.run_program``: ``swm2.sandbox``). Nothing here reads a task
category, a task id or anything of the verifier; a case is what ``rulecheck.case_of`` (via ``data._case``) extracts
from the episode's own steps plus the score.
"""
from __future__ import annotations

import collections
import concurrent.futures as cf
import json
import statistics
import time
from typing import Any, Callable

from swm2.runtime.loop import BasePlugin

from . import data as D
from . import loop as L
from . import suite as S

STATE_KEY = "synth"
DEFAULTS = {"k": 5, "every": 10, "first": 10, "n_min": 40, "explore_min": 20, "support_min": 1, "min_alive": 3,
            "roster_max": 4, "warm_iters": 3, "cold_iters": 5, "max_tokens": 40000, "max_lookups": 12,
            "cluster": 3, "seg_min": 30}
EXECUTED = "the system made the decision itself"


def state_of(state: dict[str, Any], create: bool = True, **opts: Any) -> dict[str, Any] | None:
    st = state.get(STATE_KEY)
    if st is None and create:
        st = state[STATE_KEY] = {"opts": {**DEFAULTS, **{k: v for k, v in opts.items() if v is not None}},
                                 "eps": [], "docs": {}, "members": [], "seg_start": 0, "segments": [],
                                 "last_synth": 0, "recent": [], "rounds": [], "cost_usd": 0.0, "calls": 0}
    return st


# ------------------------------------------------------------------------------------------------ cases
def _steps(transitions: list[Any], is_read: Callable[[str, dict[str, Any]], bool]) -> list[dict[str, Any]]:
    out = []
    for x in transitions:
        d = x if isinstance(x, dict) else {"action": x.action, "args": x.args, "ok": x.ok, "observation": x.observation}
        args = dict(d.get("args") or {})
        obs = d.get("observation", d.get("obs", ""))
        out.append({"action": str(d["action"]), "args": args, "ok": bool(d["ok"]),
                    "obs": obs if isinstance(obs, str) else json.dumps(obs, default=str),
                    "read": bool(is_read(str(d["action"]), args))})
    return out


def episode_case(instruction: str, steps: list[dict[str, Any]], score: float | None, t: int) -> dict[str, Any]:
    """One episode as a suite episode (``rulecheck.case_of`` + the full lookups and decision calls)."""
    c = D._case({"id": f"t{t}", "t": t, "instruction": instruction, "score": float(score or 0.0), "steps": steps})  # noqa: SLF001
    sc = float(score or 0.0)
    return {"t": t, "text_full": c["text_full"], "reads": c["reads"], "calls_full": c["calls_full"],
            "parts": bool(c.get("parts")), "score": sc * 100.0 if sc <= 1.0 else sc, "docs": c["docs"]}


def request_of(instruction: str, steps: list[dict[str, Any]]) -> dict[str, Any]:
    c = episode_case(instruction, [s for s in steps if s["read"]], None, 0)
    return {"text": c["text_full"], "lookups": S.lookups(c)}


def segment_cases(st: dict[str, Any], start: int | None = None, end: int | None = None) -> list[dict[str, Any]]:
    eps = st["eps"][st["seg_start"] if start is None else start: end]
    cases = sorted(S.build(eps), key=lambda c: c["meta"]["t"])
    by = {c["request"]["text"]: c for c in cases}
    for e in eps:   # a decision the environment REJECTED when the system tried it is a known-wrong one
        for d in e.get("rejected") or []:
            c = by[e["text_full"]]
            if d not in c["ok"] and d not in c["bad"]:
                c["bad"].append(d)
    return cases


def docs_obj(st: dict[str, Any], cases: list[dict[str, Any]]) -> dict[str, Any]:
    return {"docs": [st["docs"][k] for k in sorted(st["docs"])], "cases": cases, "tools": st.get("tools") or {}}


def note_tools(st: dict[str, Any], schemas: list[dict[str, Any]], is_read: Callable[[str, dict[str, Any]], bool]
               ) -> None:
    """The decision tools as the environment declares them (names, required arguments, types, enumerations)."""
    if st.get("tools") or not schemas:
        return
    out = {}
    for s in schemas:
        f = s.get("function") or {}
        if not f.get("name") or is_read(f["name"], {}):
            continue
        par = f.get("parameters") or {}
        out[f["name"]] = {"required": list(par.get("required") or []),
                          "args": {a: {k: v for k, v in (p or {}).items() if k in ("type", "enum", "items")}
                                   for a, p in (par.get("properties") or {}).items()}}
    st["tools"] = out


def invalid(out: Any, tools: dict[str, Any]) -> str | None:
    """Why a program's output is not a call the environment's schema accepts (None: it is, or no schema known)."""
    if not tools:
        return None
    calls = [out] if isinstance(out, dict) else out
    if not isinstance(calls, list) or not calls:
        return "not a decision"
    for c in calls:
        if not isinstance(c, dict) or not isinstance(c.get("tool"), str) or not isinstance(c.get("args") or {}, dict):
            return "not a decision"
        t = tools.get(c["tool"])
        if t is None:
            return f"unknown decision tool {c['tool']!r} (tools: {', '.join(sorted(tools))})"
        args = c.get("args") or {}
        for a in args:
            if a not in t["args"]:
                return f"{c['tool']} has no argument {a!r} (arguments: {', '.join(t['args'])})"
        for a in t["required"]:
            if args.get(a) is None:
                return f"{c['tool']} needs argument {a!r}"
        for a, v in args.items():
            en = t["args"][a].get("enum")
            if en and v not in en:
                return f"{c['tool']}.{a} must be one of {en}, not {v!r}"
    return None


def checked(runner: Callable[..., Any], tools: dict[str, Any]) -> Callable[..., Any]:
    """``runner`` whose outputs are held against the tool schemas: an invalid call counts as an error."""
    def run(src: str, requests: list[dict[str, Any]], **kw: Any) -> list[dict[str, Any]]:
        res = runner(src, requests, **kw)
        out = []
        for r in res:
            why = None if "err" in r else invalid(r.get("out"), tools)
            out.append({"err": "invalid call: " + why} if why else r)
        return out
    return run


def signature(decision: str | None, request: dict[str, Any]) -> str | None:
    """A decision without what belongs to this one request: the tool(s) and the arguments whose values are neither
    numbers nor strings that occur in the request text or its lookups (ids). List members are reduced to a set."""
    if decision is None:
        return None
    blob = request["text"] + json.dumps(request["lookups"], default=str)

    def strip(x: Any) -> Any:
        if isinstance(x, dict):
            out = {k: strip(v) for k, v in x.items()}
            return {k: v for k, v in out.items() if v not in (None, [], {})}
        if isinstance(x, list):
            ys = sorted({json.dumps(strip(v), sort_keys=True) for v in x})
            return [y for y in ys if y not in ("null", "{}", "[]")]
        if isinstance(x, bool) or not isinstance(x, str):
            return x if isinstance(x, bool) else None
        return None if (x in blob and any(ch.isdigit() for ch in x)) or len(x) > 60 else x
    return json.dumps([[tool, strip(args)] for tool, args in json.loads(decision)], sort_keys=True)


def support(st: dict[str, Any], sig: str | None) -> int:
    """Graded cases of the stream whose full-score decision has this signature."""
    return int((st.get("sig_ok") or {}).get(sig or "", 0))


# ------------------------------------------------------------------------------------------------ ensemble
def alive(st: dict[str, Any]) -> list[dict[str, Any]]:
    return [m for m in st["members"] if m.get("src") and m.get("ok")]


def run_ensemble(members: list[dict[str, Any]], request: dict[str, Any], runner: Callable[..., Any]
                 ) -> list[tuple[str | None, Any]]:
    """Per member: (canonical decision or None, the raw output to execute)."""
    def one(m: dict[str, Any]) -> tuple[str | None, Any]:
        try:
            r = runner(m["src"], [request])[0]
        except Exception as e:  # noqa: BLE001 -- a sandbox failure is "no output" of that member
            r = {"err": str(e)[:100]}
        return (None, None) if "err" in r else (S.canon(r.get("out")), r.get("out"))
    if len(members) <= 1:
        return [one(m) for m in members]
    with cf.ThreadPoolExecutor(len(members)) as ex:
        return list(ex.map(one, members))


def choose(st: dict[str, Any], outs: list[str | None], proposed: str | None, request: dict[str, Any], *,
           serving: bool) -> dict[str, Any]:
    """The decision rule (pure). -> {"source", "decision" (canonical, or None: the executor decides), "agreement",
    "n_alive", "low_conf", "why"}. ``outs``: one canonical output (or None) per surviving member."""
    o = st["opts"]
    n = len(st["eps"])
    base = {"n_alive": len(outs), "suite_n": n, "segment_n": n - st["seg_start"], "agreement": None,
            "low_conf": False, "decision": None}
    valid = [x for x in outs if x]
    if len(outs) < o["min_alive"]:
        return {**base, "source": "model", "why": "no_ensemble"}
    if len(valid) < o["min_alive"]:
        return {**base, "source": "model", "why": "program_error"}
    cnt = collections.Counter(valid)
    top, c = cnt.most_common(1)[0]
    base["agreement"] = round(c / len(outs), 3)
    base["candidates"] = len(cnt)
    if c == len(outs):
        sup = support(st, signature(top, request))
        base["support"] = sup
        if n < o["n_min"]:
            return {**base, "source": "model", "why": "gate_n", "program": top}
        if sup >= o["support_min"]:
            return {**base, "source": "program-unanimous", "decision": top, "why": "gate_met"}
        if serving:
            return {**base, "source": "program-unanimous-trial", "decision": top, "why": "unsupported_signature"}
        return {**base, "source": "model", "why": "gate_support", "program": top, "low_conf": True}
    base["low_conf"] = True
    if n < (o["explore_min"] if serving else o["n_min"]):
        return {**base, "source": "model", "why": "gate_n_split"}
    if not serving:   # plurality; among equals the executor's own decision, then member order
        best = max(cnt, key=lambda d: (cnt[d], d == proposed, -valid.index(d)))
        return {**base, "source": "program-split", "decision": best, "why": "plurality"}
    if n < o["n_min"] and proposed in cnt:
        return {**base, "source": "program-split", "decision": proposed, "why": "split_model_choice"}
    m = len(valid)   # the candidate whose outcome refutes most programs in expectation: n_d * (m - n_d)
    best = max(cnt, key=lambda d: (cnt[d] * (m - cnt[d]), cnt[d], d == proposed, -valid.index(d)))
    return {**base, "source": "program-split", "decision": best, "why": "split_explore"}


def closure(ctx: Any, schemas: list[dict[str, Any]], is_read: Callable[[str, dict[str, Any]], bool],
            limit: int) -> list[str]:
    """The system's own lookups: every ``<x>_id`` value in a JSON lookup answer of this episode goes to the read
    tool whose single required parameter has that name, until nothing new appears (at most ``limit`` calls)."""
    readers = {}
    for s in schemas:
        f = s.get("function") or {}
        req = list((f.get("parameters") or {}).get("required") or [])
        if len(req) == 1 and f.get("name") and is_read(f["name"], {req[0]: ""}) and req[0].endswith("_id"):
            readers.setdefault(req[0], f["name"])
    made: list[str] = []
    for _ in range(4):
        done = {json.dumps([x.action, x.args], sort_keys=True, default=str) for x in ctx.transitions}
        todo: list[tuple[str, dict[str, Any]]] = []

        def walk(x: Any) -> None:
            if isinstance(x, dict):
                for k, v in x.items():
                    if k in readers and isinstance(v, str) and v:
                        call = (readers[k], {k: v})
                        if json.dumps(list(call), sort_keys=True) not in done and call not in todo:
                            todo.append(call)
                    else:
                        walk(v)
            elif isinstance(x, list):
                for y in x:
                    walk(y)
        for tr in ctx.transitions:
            if tr.ok and is_read(tr.action, dict(tr.args or {})) and str(tr.observation).lstrip().startswith("{"):
                try:
                    walk(json.loads(tr.observation))
                except ValueError:
                    pass
        if not todo:
            break
        for tool, args in todo:
            if len(made) >= limit:
                return made
            ctx.execute(tool, args, source="system:lookup")
            made.append(tool)
    return made


def closing_call(st: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """How a request is closed after a real decision call: the last call of full-score cases that follows another
    decision call (most frequent tool and arguments); without such a case, the one decision tool that needs no
    argument and takes none of the others' place (a schema with no required argument), else None."""
    cnt: collections.Counter = collections.Counter()
    for e in st["eps"]:
        calls = e.get("calls_full") or []
        if e.get("score", 0) >= 100 and len(calls) >= 2:
            cnt[json.dumps(calls[-1], sort_keys=True)] += 1
    if cnt:
        tool, args = json.loads(cnt.most_common(1)[0][0])
        return tool, args
    free = [n for n, t in (st.get("tools") or {}).items() if not t["required"]]
    return (free[0], {}) if len(free) == 1 else None


def make_guard(st: dict[str, Any], *, is_read: Callable[[str, dict[str, Any]], bool], instruction: str,
               schemas: list[dict[str, Any]], runner: Callable[..., Any], serving: bool,
               trace: dict[str, Any]) -> Callable[[Any, str, dict[str, Any]], str | None]:
    state = {"done": False}
    note_tools(st, schemas, is_read)
    runner = checked(runner, st.get("tools") or {})
    trace.update({"source": "model", "why": "no_decision_call", "suite_n": len(st["eps"]),
                  "n_alive": len(alive(st)), "agreement": None, "low_conf": False, "serving": serving})

    def guard(ctx: Any, action: str, args: dict[str, Any]) -> str | None:
        if state["done"] or any(x.ok and not is_read(x.action, dict(x.args or {})) for x in ctx.transitions):
            return None
        state["done"] = True
        trace["sys_lookups"] = len(closure(ctx, schemas, is_read, st["opts"]["max_lookups"]))
        request = request_of(instruction, _steps(ctx.transitions, is_read))
        proposed = S.canon([[action, dict(args or {})]])
        members = alive(st)
        res = run_ensemble(members, request, runner) if len(members) >= st["opts"]["min_alive"] else []
        d = choose(st, [c for c, _ in res] if res else [None] * len(members), proposed, request, serving=serving)
        trace.update({k: v for k, v in d.items() if k not in ("decision", "program")})
        trace["proposed_sig"] = signature(proposed, request)
        trace["program_sig"] = signature(d.get("decision") or d.get("program"), request)
        trace["model_agrees"] = (d.get("decision") or d.get("program")) == proposed if (
            d.get("decision") or d.get("program")) else None
        if d["decision"] is None:
            trace["final"] = "model"
            return None
        if d["decision"] == proposed:
            trace["final"] = "agreed"
            return None
        raw = next(r for c, r in res if c == d["decision"])
        calls = [raw] if isinstance(raw, dict) else list(raw)
        calls = [c for c in calls if c.get("tool") != "finish"] or calls[-1:]
        shown = []
        for i, c in enumerate(calls):
            ok, obs = ctx.execute(str(c["tool"]), dict(c.get("args") or {}), source="system:decision")
            shown.append(f"{c['tool']}({json.dumps(c.get('args') or {}, ensure_ascii=False, default=str)}) -> "
                         f"{str(obs)[:200]}")
            if not ok:
                trace["final"] = "exec_failed" if i == 0 else "exec_partial"
                trace["exec_error"] = str(obs)[:200]
                trace["rejected"] = d["decision"]
                if i == 0:   # nothing was written: the executor's own call goes through
                    trace["source"], trace["why"] = "model", "exec_failed"
                    return None
                break
        else:
            trace["final"] = "executed"
            closing = closing_call(st)
            if st["opts"].get("close") and closing is not None and calls[-1].get("tool") != closing[0]:
                # the closing call is graded too: the system makes it, with the payload full-score cases closed with
                ok, obs = ctx.execute(closing[0], dict(closing[1]), source="system:decision")
                trace["closed"] = bool(ok)
        return (f"Your call was not executed: the policy learned from graded cases decides this request, so "
                f"{EXECUTED}: {'; '.join(shown)}. The decision of this request is made; do not make another one -- "
                "close the request now.")
    return guard


class SynthGuard(BasePlugin):
    name = "synth_guard"

    def __init__(self, guard: Callable[[Any, str, dict[str, Any]], str | None],
                 is_read: Callable[[str, dict[str, Any]], bool]) -> None:
        self.guard, self.is_read = guard, is_read

    def veto(self, ctx: Any, action: str, args: dict[str, Any]) -> str | None:
        return None if self.is_read(action, dict(args or {})) else self.guard(ctx, action, dict(args or {}))


# ------------------------------------------------------------------------------------------------ learning
def fails_of(src: str, cases: list[dict[str, Any]], runner: Callable[..., Any]) -> list[bool]:
    if not cases:
        return []
    return [e["verdict"] not in ("ok", "open") for e in L.evaluate(src, cases, runner)]


def split_scan(f_old: list[bool], f_new: list[bool]) -> dict[str, Any]:
    """Failures of "the old program before position tau, the new one from tau on" for every tau (cases in stream
    order). -> the minimum, the EARLIEST minimising tau (the longest new segment the new program explains), and the
    failures without a split."""
    n = len(f_old)
    scan = [sum(f_old[:k]) + sum(f_new[k:]) for k in range(n + 1)]
    best = min(scan)
    arg = [k for k, v in enumerate(scan) if v == best]
    return {"min": best, "tau": arg[0], "tau_last": arg[-1], "old_only": scan[n], "new_only": scan[0],
            "new_fails_before": sum(f_new[:arg[0]])}


class _Retry:
    """The proposer client with in-run retries (a refusal or a transient failure is retried; a cap is not)."""

    def __init__(self, chat: Any, st: dict[str, Any]) -> None:
        self.chat_, self.st = chat, st

    def chat(self, *a: Any, **kw: Any) -> Any:
        err: Exception | None = None
        for attempt in range(3):
            try:
                r = self.chat_.chat(*a, **kw)
                self.st["cost_usd"] = round(self.st["cost_usd"] + float(getattr(r.usage, "cost_usd", 0.0) or 0.0), 6)
                self.st["calls"] += 1
                return r
            except Exception as e:  # noqa: BLE001
                if type(e).__name__ == "BudgetExceeded":
                    raise
                err = e
                time.sleep(2 + 5 * attempt)
        raise err  # type: ignore[misc]


def _recheck(st: dict[str, Any], runner: Callable[..., Any]) -> tuple[int, int]:
    """Every member against the whole current segment; -> (surviving members the newest case refuted, members
    whose program fails the newest case -- the change monitor counts those also when they were refuted before)."""
    cases = segment_cases(st)
    obj = docs_obj(st, cases)
    ids = L.single_ids(obj, cases)

    def one(m: dict[str, Any]) -> tuple[bool, bool]:
        if not m.get("src"):
            return False, False
        f = fails_of(m["src"], cases, runner)
        bad = any(f) or any(t in m["src"] for t in ids) or \
            len(L.roster_ids(m["src"], obj, cases)) > st["opts"]["roster_max"]
        return not bad, bool(f and f[-1])
    with cf.ThreadPoolExecutor(max(1, len(st["members"]))) as ex:
        res = list(ex.map(one, st["members"]))
    refuted = 0
    for m, (ok, _) in zip(st["members"], res):
        if m.get("ok") and not ok:
            refuted += 1
        m["ok"] = ok
        if ok:
            m["good_src"], m["good_n"] = m["src"], len(st["eps"])
    return refuted, sum(1 for _, last in res if last)


def resynth(st: dict[str, Any], chat: Any, runner: Callable[..., Any],
            log: Callable[[str], None] = lambda s: None) -> dict[str, Any]:
    o = st["opts"]
    while len(st["members"]) < o["k"]:
        st["members"].append({"seed": len(st["members"]), "src": None, "ok": False, "stuck": 0})
    cases = segment_cases(st)
    obj = docs_obj(st, cases)
    rc_ = _Retry(chat, st)
    cost0, t0 = st["cost_usd"], time.time()

    def one(m: dict[str, Any]) -> dict[str, Any]:
        warm = m.get("src") if m.get("stuck", 0) < 2 else None
        return L.synthesize(rc_, obj, runner=runner, seed=m["seed"], start=warm, roster_max=o["roster_max"],
                            max_iters=o["warm_iters"] if warm else o["cold_iters"], max_tokens=o["max_tokens"])
    with cf.ThreadPoolExecutor(o["k"]) as ex:
        res = list(ex.map(one, st["members"]))
    info = []
    for m, r in zip(st["members"], res):
        if r.get("program"):
            m["src"], m["ok"] = r["program"], bool(r["consistent"])
        m["stuck"] = 0 if m.get("ok") else m.get("stuck", 0) + 1
        if m.get("ok"):
            m["good_src"], m["good_n"] = m["src"], len(st["eps"])
        info.append({"seed": m["seed"], "stop": r["stop"], "iters": len(r["iters"]), "consistent": bool(m.get("ok")),
                     "residual": len(r.get("residual") or []), "loc": r.get("loc")})
    rec = {"n": len(st["eps"]), "segment_n": len(cases), "members": info, "alive": len(alive(st)), "change": None}
    if len(alive(st)) < o["min_alive"] and len(cases) >= o["seg_min"]:
        rec["change"] = change_point(st, rc_, runner, cases)
    st["last_synth"] = len(st["eps"])
    rec.update(cost_usd=round(st["cost_usd"] - cost0, 4), seconds=round(time.time() - t0, 1), alive=len(alive(st)))
    st["rounds"].append(rec)
    log(f"synth round at n={rec['n']}: alive {rec['alive']}/{o['k']} cost {rec['cost_usd']} change {rec['change']}")
    return rec


def change_point(st: dict[str, Any], chat: Any, runner: Callable[..., Any], cases: list[dict[str, Any]]
                 ) -> dict[str, Any]:
    """Most members could not be repaired on the whole segment. Per member with an earlier consistent program P_old:
    P_new = P_old repaired on the cases from its first failure on; the split scan over the segment. A zero-failure
    split with a new program that does NOT fit the old part, found by a majority, closes the segment."""
    o = st["opts"]

    def one(m: dict[str, Any]) -> dict[str, Any] | None:
        old = m.get("good_src")
        if not old:
            return None
        f_old = fails_of(old, cases, runner)
        if not any(f_old):
            return None
        first = f_old.index(True)
        r = L.synthesize(chat, docs_obj(st, cases[first:]), runner=runner, seed=m["seed"], start=old,
                         roster_max=o["roster_max"], max_iters=o["warm_iters"], max_tokens=o["max_tokens"],
                         note=L.CHANGE_NOTE)
        if not r.get("program") or not r["consistent"]:
            return None
        sc = split_scan(f_old, fails_of(r["program"], cases, runner))
        return {**sc, "src": r["program"], "seed": m["seed"]}
    with cf.ThreadPoolExecutor(o["k"]) as ex:
        res = list(ex.map(one, st["members"]))
    votes = [r for r in res if r and r["min"] == 0 and r["new_fails_before"] >= 1 and len(cases) - r["tau"] >= 3]
    out = {"votes": len(votes), "taus": [r["tau"] for r in votes], "accepted": False}
    if len(votes) < o["min_alive"]:
        return out
    tau = int(statistics.median_low([r["tau"] for r in votes]))
    t_cut = cases[tau]["meta"]["t"]
    cut = next(i for i, e in enumerate(st["eps"]) if i >= st["seg_start"] and e["t"] >= t_cut)
    st["segments"].append({"start": st["seg_start"], "end": cut, "t_cut": t_cut,
                           "programs": [m.get("good_src") for m in st["members"]]})
    st["seg_start"] = cut
    new_cases = segment_cases(st)
    by = {r["seed"]: r for r in votes}
    for m in st["members"]:
        r = by.get(m["seed"])
        m["src"] = r["src"] if r else m.get("src")
        m["ok"] = bool(m.get("src")) and not any(fails_of(m["src"], new_cases, runner))
        m["stuck"] = 0
        if m["ok"]:
            m["good_src"], m["good_n"] = m["src"], len(st["eps"])
    return {**out, "accepted": True, "tau": tau, "t_cut": t_cut, "new_segment_n": len(new_cases)}


def after_episode(st: dict[str, Any], *, instruction: str, transitions: list[Any], score: float,
                  is_read: Callable[[str, dict[str, Any]], bool], chat: Any, runner: Callable[..., Any],
                  log: Callable[[str], None] = lambda s: None, rejected: str | None = None) -> dict[str, Any]:
    """A graded serving episode: suite, survival of the programs, change monitor, re-synthesis when due."""
    o = st["opts"]
    runner = checked(runner, st.get("tools") or {})
    e = episode_case(instruction, _steps(transitions, is_read), score, len(st["eps"]))
    if rejected:
        e["rejected"] = [rejected]
    for tool, args, text in e.pop("docs"):
        if len(text) < 200:   # a document, not a short text answer of a lookup
            continue
        st["docs"].setdefault(json.dumps([tool, args], sort_keys=True), {"args": args, "text": text})
    st["eps"].append(e)
    d = S.canon(e["calls_full"])
    if d is not None and e["score"] >= 100:
        sig = signature(d, {"text": e["text_full"], "lookups": S.lookups(e)})
        st.setdefault("sig_ok", {})[sig] = int(st.setdefault("sig_ok", {}).get(sig, 0)) + 1
    n = len(st["eps"])
    refuted, newest = _recheck(st, runner) if st["members"] else (0, 0)
    have = sum(1 for m in st["members"] if m.get("src"))
    st["recent"] = (st["recent"] + [int(have > 0 and 2 * newest > have)])[-10:]   # most programs fail the new case
    out: dict[str, Any] = {"suite_n": n, "refuted": refuted, "alive": len(alive(st)), "round": None}
    since = n - st["last_synth"]
    due = n >= o["first"] and (since >= o["every"] or (since >= 3 and (
        len(alive(st)) < o["min_alive"] or sum(st["recent"][-since:]) >= o["cluster"])))
    if due and chat is not None:
        out["round"] = resynth(st, chat, runner, log)
        out["alive"] = len(alive(st))
    out["cost_usd"] = st["cost_usd"]
    return out


def flush(st: dict[str, Any], chat: Any, runner: Callable[..., Any],
          log: Callable[[str], None] = lambda s: None) -> dict[str, Any] | None:
    """End of a window, before the snapshot is frozen: programs the last cases refuted are repaired now (otherwise
    the frozen system could be left without an ensemble by a refutation on its last served request)."""
    if chat is None or not st["eps"] or len(st["eps"]) < st["opts"]["first"]:
        return None
    if st["members"] and all(m.get("ok") for m in st["members"]) and len(st["members"]) >= st["opts"]["k"]:
        return None
    return resynth(st, chat, checked(runner, st.get("tools") or {}), log)


__all__ = ["flush", "SynthGuard", "after_episode", "alive", "change_point", "choose", "closure", "episode_case", "make_guard",
           "request_of", "resynth", "run_ensemble", "signature", "split_scan", "state_of", "support"]
