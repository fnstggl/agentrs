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
import threading
import time
from typing import Any, Callable

from swm2.runtime.loop import BasePlugin

from . import data as D
from . import loop as L
from . import suite as S

STATE_KEY = "synth"
DEFAULTS = {"k": 5, "every": 10, "first": 10, "n_min": 40, "explore_min": 20, "support_min": 1, "min_alive": 3,
            "roster_max": 4, "warm_iters": 3, "cold_iters": 5, "max_tokens": 40000, "max_lookups": 12,
            "cluster": 3, "seg_min": 30,
            # change-point evidence (RESULTS.md L7): the two false splits of window 0 had old programs failing 1-2
            # cases with a 3-case new segment and a consistent no-split member; the recorded real change makes the
            # old program fail 11 of 100 new cases
            "seg_new_min": 8, "old_fail_min": 3, "firm_fails": 6, "firm_n": 16,
            # (the former tau_tol = 8 and prov_window = 15 are gone: the split position is the pooled minimum of
            #  the voters' scans, a provisional change is judged on ALL cases since the split -- RESULTS.md L9)
            "serve_min": None,   # cases before a unanimous ensemble decides in SERVING (None: n_min)
            "folds": 0,
            # proposer budget: base + per graded case (USD; None: no bound). Beyond it only the regular rounds run,
            # with one repair attempt per refuted program and only while fewer than min_alive survive; no selection
            "budget_case": None, "budget_base": 0.15,
            # HARD proposer budget per window in USD (None: no bound). A window = the stream between two snapshots
            # (``flush``). No proposer call is started that could take the window's spend over it; the serving
            # rounds stop at (1 - FLUSH_SHARE) of it so that the end-of-window repair keeps a reserve. When it is
            # reached the last consistent ensemble of the segment keeps deciding (``voters``; rows marked stale)
            "budget_window": None,
            # what a proposer prompt LISTS of a suite (None: all of it), as cases and / or characters of listing: the
            # failing cases plus a stratified sample of the passing ones (``loop.sample`` / ``show_bound``);
            # programs are always checked on the whole suite
            "show_max": None, "show_chars": None}
FLUSH_SHARE = 0.2
EXECUTED = "the system made the decision itself"


def opts(st: dict[str, Any]) -> dict[str, Any]:
    """The options with the defaults of keys a state saved by an earlier version does not hold."""
    return {**DEFAULTS, **st["opts"]}


def over_budget(st: dict[str, Any]) -> bool:
    o = opts(st)
    return bool(o["budget_case"]) and st["cost_usd"] > o["budget_base"] + o["budget_case"] * len(st["eps"])


class WindowBudget(RuntimeError):
    """The proposer's budget of this window is used up: the call was not made."""


def window_spent(st: dict[str, Any]) -> float:
    return round(st["cost_usd"] - float(st.get("win_cost0") or 0.0), 6)


def window_left(st: dict[str, Any], flushing: bool = False) -> float | None:
    """USD the proposer may still spend in this window (None: no window budget)."""
    b = opts(st)["budget_window"]
    if not b:
        return None
    return round(float(b) * (1.0 if flushing else 1.0 - FLUSH_SHARE) - window_spent(st), 6)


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


def note_good(st: dict[str, Any]) -> None:
    """Remember the ensemble whenever one exists (``min_alive`` consistent programs): the stand-in of ``voters``."""
    ms = alive(st)
    if len(ms) >= opts(st)["min_alive"]:
        st["last_good"] = {"n": len(st["eps"]), "seg_start": st["seg_start"],
                           "members": [{"seed": m["seed"], "src": m["src"], "ok": True, "val_n": m.get("val_n", 0),
                                        "val_ok": m.get("val_ok", 0)} for m in ms]}


def voters(st: dict[str, Any], serving: bool) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """The programs that vote on a request: the consistent ones. When they are fewer than ``min_alive`` -- at test
    (a frozen snapshot: nothing will repair them), or in serving once the window budget allows no repair -- the
    last consistent ensemble OF THE CURRENT SEGMENT votes instead of handing the decision to the model; the second
    value then says how stale it is (cases graded since it was consistent, programs of it that those cases refuted).
    An ensemble of an earlier segment is never used."""
    ms = alive(st)
    lg = st.get("last_good")
    if len(ms) >= opts(st)["min_alive"] or not lg or lg["seg_start"] != st["seg_start"]:
        return ms, None
    left = window_left(st)
    if serving and (left is None or left >= float(st.get("call_max") or 0.02)):
        return ms, None
    cur = {m["src"] for m in ms}
    return lg["members"], {"since_n": lg["n"], "cases_since": len(st["eps"]) - lg["n"],
                           "refuted": sum(1 for m in lg["members"] if m["src"] not in cur)}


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


def score_of(m: dict[str, Any]) -> float:
    """Held-out validation score of a member's CURRENT program: (right + 1) / (cases + 2) over the cases it was
    checked on that were not part of its synthesis (the left-out fold of ``select``; every case graded after it)."""
    return round((float(m.get("val_ok", 0)) + 1.0) / (float(m.get("val_n", 0)) + 2.0), 4)


def choose(st: dict[str, Any], outs: list[str | None], proposed: str | None, request: dict[str, Any], *,
           serving: bool, weights: list[float] | None = None) -> dict[str, Any]:
    """The decision rule (pure). -> {"source", "decision" (canonical, or None: the executor decides), "agreement",
    "n_alive", "low_conf", "why"}. ``outs``: one canonical output (or None) per surviving member."""
    o = opts(st)
    n = len(st["eps"])
    n_gate = o["n_min"] if not serving or o["serve_min"] is None else o["serve_min"]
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
        if n < n_gate:
            return {**base, "source": "model", "why": "gate_n", "program": top}
        if sup >= o["support_min"]:
            return {**base, "source": "program-unanimous", "decision": top, "why": "gate_met"}
        if serving:
            return {**base, "source": "program-unanimous-trial", "decision": top, "why": "unsupported_signature"}
        return {**base, "source": "model", "why": "gate_support", "program": top, "low_conf": True}
    base["low_conf"] = True
    if n < (o["explore_min"] if serving else o["n_min"]):
        return {**base, "source": "model", "why": "gate_n_split"}
    if not serving:   # the vote weighted by held-out validation (equal weights: plurality); among equals the larger
        w = collections.Counter()   # group, the executor's own decision, then member order
        for x, wt in zip(outs, weights or [1.0] * len(outs)):
            if x:
                w[x] += float(wt)
        best = max(cnt, key=lambda d: (round(w[d], 6), cnt[d], d == proposed, -valid.index(d)))
        return {**base, "source": "program-split", "decision": best,
                "why": "plurality" if best == top or cnt[best] == c else "validation_vote"}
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
    decision call (most frequent tool and graded arguments -- free text left out); without such a case, the one
    decision tool that needs no argument (a schema with no required argument), else None."""
    cnt: collections.Counter = collections.Counter()
    for e in st["eps"]:
        calls = e.get("calls_full") or []
        if e.get("score", 0) >= 100 and len(calls) >= 2 and calls[-2][0] != calls[-1][0]:
            cnt[json.dumps([calls[-1][0], S._norm(calls[-1][1])], sort_keys=True)] += 1  # noqa: SLF001
    if cnt:
        tool, args = json.loads(cnt.most_common(1)[0][0])
        return tool, args
    free = [n for n, t in (st.get("tools") or {}).items() if not t["required"]]
    return (free[0], {}) if len(free) == 1 else None


HELD = "Your closing call was not executed"


def hold_closing(closing: tuple[str, dict[str, Any]] | None, action: str, args: dict[str, Any]) -> str | None:
    """After a decision that was carried out, the executor's closing call is graded too. A closing call whose graded
    payload differs from how full-score cases were closed after a decision (e.g. it states ANOTHER decision) is held
    back once, with the reason; None when there is nothing to hold."""
    if closing is None or action != closing[0] or S._norm(dict(args or {})) == S._norm(closing[1]):  # noqa: SLF001
        return None
    return (f"{HELD}: the decision of this request has ALREADY been carried out (see the call above), and your "
            f"closing payload {json.dumps(S._norm(dict(args or {})), ensure_ascii=False)} states something else. "  # noqa: SLF001
            f"Requests that were decided by a call are closed with {closing[0]}("
            f"{json.dumps(closing[1], ensure_ascii=False)}). Close the request now.")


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
            if st["opts"].get("close") and state.get("carried") and not state.get("held"):
                msg = hold_closing(closing_call(st), action, args)   # a contradicting closing payload: held once
                if msg:
                    state["held"] = True
                    trace["close_held"] = True
                    return msg
            return None
        state["done"] = True
        trace["sys_lookups"] = len(closure(ctx, schemas, is_read, st["opts"]["max_lookups"]))
        request = request_of(instruction, _steps(ctx.transitions, is_read))
        proposed = S.canon([[action, dict(args or {})]])
        members, stale = voters(st, serving)
        if stale:
            trace["stale"] = stale
        res = run_ensemble(members, request, runner) if len(members) >= st["opts"]["min_alive"] else []
        d = choose(st, [c for c, _ in res] if res else [None] * len(members), proposed, request, serving=serving,
                   weights=[score_of(m) for m in members])
        trace.update({k: v for k, v in d.items() if k not in ("decision", "program")})
        if stale:
            trace["n_alive"], trace["low_conf"] = len(alive(st)), True
        trace["proposed_sig"] = signature(proposed, request)
        trace["program_sig"] = signature(d.get("decision") or d.get("program"), request)
        trace["model_agrees"] = (d.get("decision") or d.get("program")) == proposed if (
            d.get("decision") or d.get("program")) else None
        if d["decision"] is None:
            trace["final"] = "model"
            return None
        if d["decision"] == proposed:
            trace["final"] = "agreed"
            state["carried"] = len(json.loads(proposed)) > 0 and action != (closing_call(st) or ("",))[0]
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
                state["carried"] = True   # (if the system's closing call fails, the executor's is held once)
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
    """The proposer client with in-run retries (a refusal or a transient failure is retried; a cap is not) and the
    hard window budget: a call is refused (``WindowBudget``) when the window's spend plus a reserve of the dearest
    call seen so far for every call in flight and for this one would exceed ``window_left``."""

    def __init__(self, chat: Any, st: dict[str, Any], flushing: bool = False) -> None:
        self.chat_, self.st, self.flushing = chat, st, flushing
        self.lock, self.inflight = threading.Lock(), 0

    def chat(self, *a: Any, **kw: Any) -> Any:
        st = self.st
        with self.lock:
            left = window_left(st, self.flushing)
            if left is not None and left < (self.inflight + 1) * float(st.get("call_max") or 0.02):
                if st.get("win_hit") is None:
                    st["win_hit"] = len(st["eps"])
                    st.setdefault("budget_hits", []).append({"n": len(st["eps"]), "window_usd": window_spent(st),
                                                             "flush": self.flushing})
                raise WindowBudget(f"window budget {opts(st)['budget_window']} USD: {window_spent(st)} spent")
            self.inflight += 1
        try:
            err: Exception | None = None
            for attempt in range(3):
                try:
                    r = self.chat_.chat(*a, **kw)
                    c = float(getattr(r.usage, "cost_usd", 0.0) or 0.0)
                    with self.lock:
                        st["cost_usd"] = round(st["cost_usd"] + c, 6)
                        st["calls"] += 1
                        st["call_max"] = max(float(st.get("call_max") or 0.0), round(c, 6))
                    return r
                except Exception as e:  # noqa: BLE001
                    if type(e).__name__ == "BudgetExceeded":
                        raise
                    err = e
                    time.sleep(2 + 5 * attempt)
            raise err  # type: ignore[misc]
        finally:
            with self.lock:
                self.inflight -= 1


def _recheck(st: dict[str, Any], runner: Callable[..., Any], newest_is_new: bool = True) -> tuple[int, int]:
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
        m["ns"] = sum(f) + int(m.get("ns_grow") or 0)
        return not bad, bool(f and f[-1])
    with cf.ThreadPoolExecutor(max(1, len(st["members"]))) as ex:
        res = list(ex.map(one, st["members"]))
    refuted = 0
    for m, (ok, last) in zip(st["members"], res):
        if m.get("ok") and not ok:
            refuted += 1
        if m.get("src") and newest_is_new:   # the newest case was not part of this program's synthesis
            m["val_n"], m["val_ok"] = m.get("val_n", 0) + 1, m.get("val_ok", 0) + (0 if last else 1)
        m["ok"] = ok
        if ok:
            m["good_src"], m["good_n"] = m["src"], len(st["eps"])
    return refuted, sum(1 for _, last in res if last)


def _set_src(m: dict[str, Any], src: str | None) -> None:
    """A member's program changes: its validation record starts again."""
    if src != m.get("src"):
        m["src"], m["val_n"], m["val_ok"] = src, 0, 0


def complexity(src: str, obj: dict[str, Any], cases: list[dict[str, Any]]) -> int:
    """Conditions plus named entities of a program (the parsimony measure of the split / no-split comparison)."""
    return int(L.size(src)["ifs"]) + len(L.roster_ids(src, obj, cases))


def resynth(st: dict[str, Any], chat: Any, runner: Callable[..., Any],
            log: Callable[[str], None] = lambda s: None, flushing: bool = False) -> dict[str, Any]:
    o = opts(st)
    while len(st["members"]) < o["k"]:
        st["members"].append({"seed": len(st["members"]), "src": None, "ok": False, "stuck": 0})
    cases = segment_cases(st)
    obj = docs_obj(st, cases)
    rc_ = _Retry(chat, st, flushing)
    cost0, t0, hit0 = st["cost_usd"], time.time(), st.get("win_hit")
    sus = st.get("suspect")
    # a suspected change (the whole-segment repair failed for most members): every other early round only looks at
    # the change-point evidence (no model call while it is thin) instead of repeating the whole-segment repairs
    full = not sus or sus.get("skips", 0) >= 1 or len(alive(st)) >= o["min_alive"]
    lean = over_budget(st)
    if lean:
        full = len(alive(st)) < o["min_alive"]
    info = []
    if full:
        def one(m: dict[str, Any]) -> dict[str, Any]:
            warm = m.get("src") if m.get("stuck", 0) < 2 or (lean and m.get("src")) else None
            return L.synthesize(rc_, obj, runner=runner, seed=m["seed"], start=warm, roster_max=o["roster_max"],
                                max_iters=(1 if lean else o["warm_iters"]) if warm else o["cold_iters"],
                                max_tokens=o["max_tokens"], show_max=o["show_max"], show_chars=o["show_chars"],
                                note=L.DOC_NOTE if len(cases) < 3 else "")
        with cf.ThreadPoolExecutor(o["k"]) as ex:
            res = list(ex.map(one, st["members"]))
        for m, r in zip(st["members"], res):
            if r.get("program"):
                _set_src(m, r["program"])
                m["ok"] = bool(r["consistent"])
            if m.get("ok"):
                m["stuck"] = 0
            elif "WindowBudget" not in str(r.get("stop")):   # (a repair the budget refused was not an attempt)
                m["stuck"] = m.get("stuck", 0) + 1
            # the cost of explaining the segment WITHOUT a split: cases left unexplained + entity ids added
            grow = (len(L.roster_ids(m["src"], obj, cases)) - len(L.roster_ids(m["good_src"], obj, cases))
                    if m.get("src") and m.get("good_src") else 0)
            m["ns_grow"] = max(0, grow)
            m["ns"] = len(r.get("residual") or []) + max(0, grow) if r.get("program") else None
            if m.get("ok"):
                m["good_src"], m["good_n"] = m["src"], len(st["eps"])
            info.append({"seed": m["seed"], "stop": r["stop"], "iters": len(r["iters"]),
                         "consistent": bool(m.get("ok")), "residual": len(r.get("residual") or []),
                         "loc": r.get("loc")})
    rec = {"n": len(st["eps"]), "segment_n": len(cases), "members": info, "alive": len(alive(st)), "change": None,
           "full": full, "lean": lean}
    if len(cases) >= o["seg_min"]:
        rec["change"] = change_point(st, rc_, runner, cases)
        st["suspect"] = None if rec["change"].get("accepted") or len(alive(st)) >= o["min_alive"] else {
            "n": (sus or {}).get("n", len(st["eps"])), "skips": 0 if full else (sus or {}).get("skips", 0) + 1}
    else:
        st["suspect"] = None
    st["last_synth"] = len(st["eps"])
    rec.update(cost_usd=round(st["cost_usd"] - cost0, 4), seconds=round(time.time() - t0, 1), alive=len(alive(st)))
    if st.get("win_hit") is not None and hit0 is None:
        rec["budget_stop"] = True
        log(f"synth: the proposer's window budget ({o['budget_window']} USD) was reached at n={rec['n']} "
            f"({window_spent(st)} USD spent in this window): a proposer call is made only while it fits what is "
            f"left (the end-of-window repair has its reserve); without repairs the last consistent ensemble is kept")
    st["rounds"].append(rec)
    log(f"synth round at n={rec['n']}: alive {rec['alive']}/{o['k']} cost {rec['cost_usd']} change {rec['change']}")
    return rec


def change_point(st: dict[str, Any], chat: Any, runner: Callable[..., Any], cases: list[dict[str, Any]]
                 ) -> dict[str, Any]:
    """Per member with an old program P_old: P_new = P_old repaired on the cases from its first failure on; the
    split scan over the segment. A member VOTES for a split when
      * P_old is consistent with every case before some tau and P_new with every case from tau on,
      * P_new does not fit the earlier part (if it does it is a no-split repair and simply becomes the program),
      * the new segment has at least ``seg_new_min`` cases and P_old fails at least ``old_fail_min`` of them.
    POSITION: the earliest tau that minimises the voters' failures of "old before tau, new from tau on" summed over
    the voters (``pooled_split``). The voters' own earliest positions may lie far apart (a new program that happens
    to fit some older cases moves its earliest position back): what counts is that a COMMON position exists at
    which ``min_alive`` voters have no failure and the new segment still has ``seg_new_min`` cases.
    The split is ACCEPTED unless at least as many members as vote hold a program that explains the whole segment
    WITHOUT a split while adding no more conditions and named entities to its old program than the split programs
    add to theirs (``complexity``). (Before: ONE such member stopped the split. In the recorded retail streams one
    member of five kept absorbing a real change with one added condition for 20 and for 50+ cases while all five
    voted for the split; no recorded false split was stopped by that clause.)
    The old program of a member is its anchor -- the program the last snapshot was taken with (``flush``; a program
    that merely survived some cases is NOT an anchor) -- else, for a member without a consistent program, its last
    consistent one. Evidence below ``firm_fails`` failures / ``firm_n`` cases makes the change PROVISIONAL
    (``check_provisional``); after a reverted change only firm evidence is accepted, and that change is final.
    No model call is made while the evidence is too thin for any vote."""
    o = opts(st)

    obj = docs_obj(st, cases)

    def one(m: dict[str, Any]) -> dict[str, Any] | None:
        old = m.get("anchor_src") or (None if m.get("ok") else m.get("good_src"))
        if not old:
            return None
        f_old = fails_of(old, cases, runner)
        if not any(f_old):   # the old program explains the whole segment: the simplest no-split program there is
            return {"thin": True, "seed": m["seed"], "old_fails": 0, "n_new": 0, "grow_ns": 0}
        first = f_old.index(True)
        if sum(f_old) < o["old_fail_min"] or len(cases) - first < o["seg_new_min"]:
            return {"thin": True, "seed": m["seed"], "old_fails": sum(f_old), "n_new": len(cases) - first,
                    "grow_ns": complexity(m["src"], obj, cases) - complexity(old, obj, cases)
                    if m.get("ok") and m.get("src") else None}
        r = L.synthesize(chat, docs_obj(st, cases[first:]), runner=runner, seed=m["seed"],
                         start=m.get("cp_src") or old, roster_max=o["roster_max"],
                         max_iters=1 if over_budget(st) else o["warm_iters"],
                         max_tokens=o["max_tokens"], note=L.CHANGE_NOTE, show_max=o["show_max"], show_chars=o["show_chars"])
        if not r.get("program") or not r["consistent"]:
            return None
        m["cp_src"] = r["program"]
        f_new = fails_of(r["program"], cases, runner)
        sc = split_scan(f_old, f_new)
        cx = complexity(old, obj, cases)
        return {**sc, "src": r["program"], "seed": m["seed"], "old_fails": sum(f_old), "f_old": f_old, "f_new": f_new,
                "n_new": len(cases) - sc["tau"], "grow": complexity(r["program"], obj, cases) - cx,
                "grow_ns": complexity(m["src"], obj, cases) - cx if m.get("ok") and m.get("src") else None}
    with cf.ThreadPoolExecutor(o["k"]) as ex:
        res = list(ex.map(one, st["members"]))
    by = {r["seed"]: r for r in res if r and not r.get("thin")}
    for m in st["members"]:   # a repair that also fits the earlier part needs no split: it is the member's program
        r = by.get(m["seed"])
        if r and r["new_only"] == 0:
            _set_src(m, r["src"])
            m["ok"], m["stuck"], m["ns"], m["good_src"], m["good_n"] = True, 0, 0, r["src"], len(st["eps"])
            m["ns_grow"] = 0
    need_f, need_n = ((o["firm_fails"], o["firm_n"]) if st.get("reverted") else   # after a revert: firm evidence
                      (o["old_fail_min"], o["seg_new_min"]))
    votes = [r for r in by.values() if r["min"] == 0 and r["new_fails_before"] >= 1
             and r["n_new"] >= need_n and r["old_fails"] >= need_f]
    # parsimony: what the split programs add to their old programs (conditions + named entities), against what a
    # member's program that explains the WHOLE segment without a split adds to its old program
    g_split = [r["grow"] for r in votes]
    g_ns = [r["grow_ns"] for r in by.values() if r.get("grow_ns") is not None and r["new_only"] > 0]
    g_ns += [r["grow_ns"] for r in res if r and r.get("thin") and r.get("grow_ns") is not None]
    out = {"votes": len(votes), "taus": [r["tau"] for r in votes], "accepted": False,
           "thin": sum(1 for r in res if r and r.get("thin")), "old_fails": [r["old_fails"] for r in res if r],
           "split_adds": g_split, "no_split_adds": g_ns}
    if len(votes) < o["min_alive"]:
        return {**out, "why": "votes"}
    g_med = statistics.median_high(g_split)
    simple = sum(1 for g in g_ns if g <= g_med)
    out["no_split_as_simple"] = simple
    if simple >= len(votes):
        return {**out, "why": "as many no-split programs as simple"}
    ps = pooled_split([(r["f_old"], r["f_new"]) for r in votes])
    tau = ps["tau"]
    out["pooled"] = {k: ps[k] for k in ("tau", "min", "no_split")}
    votes = [r for r, z in zip(votes, ps["zero"]) if z]
    if len(votes) < o["min_alive"] or len(cases) - tau < need_n:
        return {**out, "why": "positions disagree"}
    t_cut = cases[tau]["meta"]["t"]
    cut = next(i for i, e in enumerate(st["eps"]) if i >= st["seg_start"] and e["t"] >= t_cut)
    st["segments"].append({"start": st["seg_start"], "end": cut, "t_cut": t_cut,
                           "programs": [m.get("anchor_src") or m.get("good_src") for m in st["members"]],
                           "anchored": [bool(m.get("anchor_src")) for m in st["members"]],
                           "new_programs": [r["src"] for r in votes]})   # (frozen: ``check_provisional``)
    st["seg_start"] = cut
    new_cases = segment_cases(st)
    by = {r["seed"]: r for r in votes}
    for m in st["members"]:
        r = by.get(m["seed"])
        _set_src(m, r["src"] if r else m.get("src"))
        m["ok"] = bool(m.get("src")) and not any(fails_of(m["src"], new_cases, runner))
        m["stuck"], m["cp_src"], m["ns"], m["ns_grow"], m["anchor_src"] = 0, None, None, 0, None
        if m["ok"]:
            m["good_src"], m["good_n"] = m["src"], len(st["eps"])
    fails = int(statistics.median_low([sum(r["f_old"][tau:]) for r in votes]))
    firm = bool(st.get("reverted")) or (fails >= o["firm_fails"] and len(new_cases) >= o["firm_n"])
    st["provisional"] = None if firm else {"n": len(st["eps"])}
    ch = {"n": len(st["eps"]), "cut": cut, "t_cut": t_cut, "new_segment_n": len(new_cases), "old_fails": fails,
          "votes": len(votes), "provisional": not firm}
    st.setdefault("changes", []).append(ch)
    return {**out, "accepted": True, "tau": tau, "t_cut": t_cut, "new_segment_n": len(new_cases),
            "provisional": not firm}


def pooled_split(pairs: list[tuple[list[bool], list[bool]]]) -> dict[str, Any]:
    """The split position of several (old program, new program) failure records over the same cases: the EARLIEST
    tau minimising the summed failures of "old before tau, new from tau on". -> tau, that minimum, the summed
    failures without a split (per pair the better of old-only and new-only), and per pair whether it has no failure
    at tau."""
    n = len(pairs[0][0])
    scans = [[sum(fo[:k]) + sum(fn[k:]) for k in range(n + 1)] for fo, fn in pairs]
    tot = [sum(sc[k] for sc in scans) for k in range(n + 1)]
    tau = tot.index(min(tot))
    return {"tau": tau, "min": tot[tau], "no_split": sum(min(sc[0], sc[n]) for sc in scans),
            "zero": [sc[tau] == 0 for sc in scans]}


def check_provisional(st: dict[str, Any], runner: Callable[..., Any]) -> str | None:
    """A change accepted on thin evidence, after every further graded case. Both hypotheses are held against ALL
    cases since the split: the old programs (the segment before the split; a case counts against them when their
    majority fails it) and the programs the change was accepted with (frozen at the acceptance, so every later case
    is a test of them too). 'confirmed' when the old programs fail ``firm_fails`` cases of a new segment of
    ``firm_n``; 'reverted' when the accepted programs fail at least as many cases since the split as the old ones
    -- the change then explains nothing the old programs do not -- and the segment is re-opened with the old
    programs (after that a change needs the firm evidence to be accepted, and is final). A run of cases that both
    explain decides nothing."""
    pv, o = st.get("provisional"), opts(st)
    if not pv or not st["segments"]:
        return None
    seg = st["segments"][-1]
    olds = [p for p in seg["programs"] if p]
    news = [p for p in seg.get("new_programs") or [] if p]
    cases = segment_cases(st)

    def majority(progs: list[str]) -> list[bool]:
        if not progs:
            return [False] * len(cases)
        with cf.ThreadPoolExecutor(len(progs)) as ex:
            f = list(ex.map(lambda p: fails_of(p, cases, runner), progs))
        return [2 * sum(x[i] for x in f) > len(progs) for i in range(len(cases))]
    bad, bad_new = majority(olds), majority(news)
    pv.update(old_fails=sum(bad), new_fails=sum(bad_new))
    if sum(bad) >= o["firm_fails"] and len(cases) >= o["firm_n"]:
        st["provisional"] = None
        st["changes"][-1].update(provisional=False, confirmed_n=len(st["eps"]))
        return "confirmed"
    if news and sum(bad_new) >= sum(bad):
        st["seg_start"] = seg["start"]
        st["segments"].pop()
        for m, p, anch in zip(st["members"], seg["programs"], seg.get("anchored") or [False] * len(seg["programs"])):
            _set_src(m, p or m.get("src"))
            m["good_src"], m["cp_src"], m["stuck"] = p or m.get("good_src"), None, 0
            m["anchor_src"] = p if anch else None
        st["provisional"], st["suspect"], st["reverted"] = None, None, True
        st["changes"][-1].update(reverted_n=len(st["eps"]), old_fails_then=sum(bad), new_fails_then=sum(bad_new))
        _recheck(st, runner, newest_is_new=False)
        return "reverted"
    return None


def select(st: dict[str, Any], chat: Any, runner: Callable[..., Any]) -> dict[str, Any] | None:
    """Before a window's test: ``folds`` further candidates, each synthesised WITHOUT one fold of the segment's cases
    and scored on that fold (held-out validation), then made consistent with the whole segment (a candidate that
    cannot be is dropped). The ``k`` programs with the best validation score (``score_of``; a member's record is the
    cases graded since its program was written) form the ensemble; the test vote is weighted by the same score."""
    o = opts(st)
    cases = segment_cases(st)
    nf = int(o["folds"])
    if nf < 2 or len(cases) < 4 * nf or chat is None or over_budget(st):
        return None
    rc_ = _Retry(chat, st, flushing=True)

    def one(j: int) -> dict[str, Any] | None:
        held = [c for i, c in enumerate(cases) if i % nf == j]
        r = L.synthesize(rc_, docs_obj(st, [c for i, c in enumerate(cases) if i % nf != j]), runner=runner,
                         seed=1000 + 17 * len(st["eps"]) + j, roster_max=o["roster_max"],
                         max_iters=o["warm_iters"], max_tokens=o["max_tokens"], show_max=o["show_max"], show_chars=o["show_chars"])
        if not r.get("program") or not r["consistent"]:
            return None
        f = fails_of(r["program"], held, runner)
        src = r["program"]
        if any(f):   # scored; then repaired on everything, as every voting program must be
            r2 = L.synthesize(rc_, docs_obj(st, cases), runner=runner, seed=1000 + j, start=src,
                              roster_max=o["roster_max"], max_iters=o["warm_iters"], max_tokens=o["max_tokens"],
                              show_max=o["show_max"], show_chars=o["show_chars"])
            if not r2.get("program") or not r2["consistent"]:
                return {"fold": j, "val_n": len(f), "val_ok": len(f) - sum(f), "src": None}
            src = r2["program"]
        elif any(fails_of(src, cases, runner)) or any(t in src for t in L.single_ids(docs_obj(st, cases), cases)):
            return {"fold": j, "val_n": len(f), "val_ok": len(f), "src": None}
        return {"fold": j, "val_n": len(f), "val_ok": len(f) - sum(f), "src": src}
    with cf.ThreadPoolExecutor(nf) as ex:
        cands = [c for c in ex.map(one, range(nf)) if c]
    pool = [m for m in st["members"] if m.get("src") and m.get("ok")]
    for c in cands:
        if c["src"]:
            pool.append({"seed": 100 + c["fold"], "src": c["src"], "ok": True, "stuck": 0, "val_n": c["val_n"],
                         "val_ok": c["val_ok"], "good_src": c["src"], "good_n": len(st["eps"]), "fold": c["fold"]})
    if len(pool) < o["min_alive"]:
        return {"candidates": [{k: c[k] for k in ("fold", "val_n", "val_ok")} for c in cands], "kept": None}
    order = sorted(range(len(pool)), key=lambda i: (-score_of(pool[i]), i))[:o["k"]]
    keep = [pool[i] for i in sorted(order)]
    for i, m in enumerate(keep):
        m["seed"] = i
    st["members"] = keep
    return {"candidates": [{**{k: c[k] for k in ("fold", "val_n", "val_ok")}, "usable": bool(c["src"])}
                           for c in cands],
            "kept": [{"seed": m["seed"], "score": score_of(m), "fold": m.get("fold")} for m in keep]}


def after_episode(st: dict[str, Any], *, instruction: str, transitions: list[Any], score: float,
                  is_read: Callable[[str, dict[str, Any]], bool], chat: Any, runner: Callable[..., Any],
                  log: Callable[[str], None] = lambda s: None, rejected: str | None = None) -> dict[str, Any]:
    """A graded serving episode: suite, survival of the programs, change monitor, re-synthesis when due."""
    e = episode_case(instruction, _steps(transitions, is_read), score, len(st["eps"]))
    if rejected:
        e["rejected"] = [rejected]
    return after_case(st, e, chat=chat, runner=runner, log=log)


def after_case(st: dict[str, Any], e: dict[str, Any], *, chat: Any, runner: Callable[..., Any],
               log: Callable[[str], None] = lambda s: None) -> dict[str, Any]:
    """``after_episode`` for an episode already in suite form (``episode_case``; replays of recorded streams)."""
    o = opts(st)
    runner = checked(runner, st.get("tools") or {})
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
    pv = check_provisional(st, runner)
    if pv:
        out["provisional"] = pv
        log(f"provisional change {pv} at n={n}")
    since = n - st["last_synth"]
    due = n >= o["first"] and (not st["members"] or since >= o["every"] or (since >= 3 and not over_budget(st) and (
        len(alive(st)) < o["min_alive"] or sum(st["recent"][-since:]) >= o["cluster"])))
    if due and chat is not None:
        out["round"] = resynth(st, chat, runner, log)
        out["alive"] = len(alive(st))
    out["cost_usd"] = st["cost_usd"]
    note_good(st)
    return out


def flush(st: dict[str, Any], chat: Any, runner: Callable[..., Any],
          log: Callable[[str], None] = lambda s: None, key: str | None = None) -> dict[str, Any] | None:
    """End of a window, before the snapshot is frozen: programs the last cases refuted are repaired now (otherwise
    the frozen system could be left without an ensemble by a refutation on its last served request); then, with
    ``folds``, the held-out selection (``select``); the programs become the anchors a later change is measured from
    and the proposer's window budget starts again.
    IDEMPOTENT per ``key`` (the caller's name of the window; default: the stream position): the state records which
    windows were flushed, in the same checkpoint as everything the flush changed, and a second call for a flushed
    window -- a resumed stream walks through its finished windows again -- does nothing at all: no repair, no
    selection, no new anchors, no budget reset."""
    if chat is None or not st["eps"] or len(st["eps"]) < opts(st)["first"]:
        return None
    key = key if key is not None else f"n{len(st['eps'])}"
    if key in st.setdefault("flushed", {}):
        return None
    runner = checked(runner, st.get("tools") or {})
    rec = None
    if not (st["members"] and all(m.get("ok") for m in st["members"]) and len(st["members"]) >= opts(st)["k"]):
        rec = resynth(st, chat, runner, log, flushing=True)
    cost0 = st["cost_usd"]
    sel = select(st, chat, runner)
    for m in st["members"]:   # the programs a window's test is taken with: what a later change is measured from
        if m.get("ok") and m.get("src"):
            m["anchor_src"] = m["src"]
    rec = rec or {"n": len(st["eps"]), "alive": len(alive(st)), "cost_usd": 0.0}
    if sel is not None:
        rec["select"] = {**sel, "cost_usd": round(st["cost_usd"] - cost0, 4)}
        rec["alive"] = len(alive(st))
        log(f"synth selection at n={len(st['eps'])}: {json.dumps(sel)[:300]}")
    note_good(st)
    rec["window_usd"] = window_spent(st)
    st["flushed"][key] = len(st["eps"])
    st["win_cost0"], st["win_hit"] = st["cost_usd"], None
    return rec


__all__ = ["flush", "SynthGuard", "voters", "note_good", "pooled_split", "window_left", "window_spent", "after_episode", "alive", "change_point", "check_provisional", "choose", "closure",
           "episode_case", "make_guard", "request_of", "resynth", "run_ensemble", "score_of", "select", "signature",
           "split_scan", "state_of", "support"]
