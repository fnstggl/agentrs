"""Counterexample-guided synthesis of a policy program.

``synthesize(chat, suite_obj, ...)``: the proposer (an LLM behind ``chat``) writes ``decide(request) -> decision``;
the SYSTEM runs it in the sandbox on every case of the suite, checks every case (``suite.consistent``) and returns
the failing cases; the proposer repairs; until the program is consistent with all recorded experience or the
iteration budget is used. The proposer sees request texts, lookups, the decisions taken and their scores, and the
documents the agent read -- never a category, a task id or anything of the grader.
"""
from __future__ import annotations

import json
import random
import re
from typing import Any, Callable

from . import suite as S

SYSTEM = """You maintain the decision policy of a customer-operations desk as ONE executable Python program.

The program defines `decide(request) -> decision`.
- `request` is a dict: {"text": <the request as written>, "lookups": [{"tool": <read tool>, "args": {...}, "result": <its JSON answer>}, ...]} -- the facts looked up for this request. A lookup may be absent; write small helpers that find a lookup by tool name (and by argument when a tool was called several times) and tolerate a missing one.
- `decision` is {"tool": <decision tool>, "args": {...}} with the COMPLETE arguments of the call (ids included, taken from the request / lookups), or a list of such calls if the request needs several. Declining a request is the closing call with a decision and a reason code, as in the examples you are shown. `decide` must ALWAYS return a decision.

What you know:
1. The written documents. They describe a policy, but the policy ACTUALLY IN FORCE differs from them in a few unpublished ways. Expect the true policy to be a SMALL EDIT of the documented one: a moved threshold, a roster of particular entities (merchants, payees, products, regions ...) treated differently, an additional condition on a combination of attributes, a different reason code, a different precedence between two checks.
2. Experience: graded cases. Each case lists the decisions that were tried on that request and the score each got: 100 (right) or 0 (wrong; a wrong reason code or a wrong argument also scores 0).

The program must be CONSISTENT WITH EVERY CASE:
- a case with a decision that scored 100: `decide` must return exactly that decision;
- a case with only decisions that scored 0: `decide` must NOT return any of them -- it returns the decision you now believe is right (think about WHY the tried ones were wrong and which general rule would make another decision right; cases that scored 100 elsewhere usually tell you).

Rules of the craft:
- Start from the documented policy and make the fewest, most general edits that explain all cases. Every edit must be a rule over ATTRIBUTES of the request (kind, category, region, tier, standing, amounts, days, status, the ids of recurring entities such as merchants / payees / products) -- NEVER over the identifiers of a single request (its case id, order id, account id, customer name, exact amount). A program that names such an identifier is rejected.
- Requests with several parts (ranked alternatives, batch lines, several items): decide each part with the SAME rules as a single request, then combine as the documents and the cases show.
- Only the Python standard library (re, math, json, datetime); no I/O. Keep the program compact and readable: thresholds and rosters as named constants at the top.

Answer with the complete program in ONE ```python block. Before it, at most five short lines saying which edits of the documented policy you assume."""


def forms(cases: list[dict[str, Any]]) -> str:
    seen: dict[str, Any] = {}
    for c in cases:
        for d in c["ok"] + c["bad"]:
            for tool, args in json.loads(d):
                seen.setdefault(tool, args)
    return "\n".join(f"- {t}: e.g. {json.dumps(a, ensure_ascii=False)}" for t, a in sorted(seen.items()))


def material(obj: dict[str, Any], cases: list[dict[str, Any]], total: int | None = None, n_fail: int = 0) -> str:
    """The first message. ``total``: the size of the whole suite when ``cases`` is only a part of it (``sample``:
    the ``n_fail`` cases the current program fails plus a sample of the others)."""
    docs = "\n\n".join(f"### read_docs {json.dumps(d['args'])}\n{d['text']}" for d in obj["docs"])
    rows = "\n".join(json.dumps(S.shown(c), separators=(",", ":"), ensure_ascii=False) for c in cases)
    n_ok = sum(1 for c in cases if c["ok"])
    tools = ""
    if obj.get("tools"):   # the live arm: the environment's own tool schemas (what the executor is given)
        tools = ("# Decision tools (the call interface: exact argument names, allowed values)\n\n" + "\n".join(
            f"- {n}: {json.dumps(t, ensure_ascii=False)}" for n, t in sorted(obj["tools"].items())) + "\n\n")
    part = ""
    if total is not None and total > len(cases):
        part = (f"The experience holds {total} graded cases in all; {len(cases)} of them are listed here: "
                + (f"the {n_fail} your current program is inconsistent with (or the first of them) and " if n_fail
                   else "") + "a sample of the others, drawn across the kinds of decision. Your program is "
                "checked against ALL of them, so keep every rule that is not contradicted by a listed case.\n\n")
    return (f"# Documents\n\n{docs}\n\n{tools}# Decision calls seen so far (one example of each)\n\n{forms(cases)}\n\n"
            f"# Experience: {len(cases)} graded cases ({n_ok} with a decision that scored 100, {len(cases) - n_ok} "
            f"with only decisions that scored 0)\n\n{part}One JSON object per line: id, request, scored_100, scored_0. In "
            f"this listing, members of large collections that the request does not mention are left out ('...'); "
            f"the program receives the full lookup results.\n\n{rows}\n\nWrite the program.")


def kind(decision: str | None) -> str:
    """A decision without what belongs to one request: tools and the short digit-free argument values (reason
    codes, enumerations, flags). The strata of ``sample``."""
    if not decision:
        return "-"
    out = []
    for tool, args in json.loads(decision):
        vals = sorted(f"{k}={v}" for k, v in (args or {}).items()
                      if isinstance(v, bool) or (isinstance(v, str) and len(v) <= 40 and not any(
                          ch.isdigit() for ch in v)))
        out.append(tool + "(" + ",".join(vals) + ")")
    return "+".join(out)


def show_bound(cases: list[dict[str, Any]], show_max: int | None, show_chars: int | None) -> int | None:
    """The number of cases a prompt may list: ``show_max``, and / or as many as fit ``show_chars`` characters of
    listing at the suite's mean case length (a bound on the prompt's SIZE, whatever a case weighs; at least 12)."""
    n = int(show_max) if show_max else None
    if show_chars and cases:
        mean = sum(len(json.dumps(S.shown(c), separators=(",", ":"), ensure_ascii=False)) for c in cases) / len(cases)
        by_chars = max(12, int(show_chars / max(mean, 1.0)))
        n = by_chars if n is None else min(n, by_chars)
    return n


def sample(cases: list[dict[str, Any]], ev: list[dict[str, Any]] | None, show_max: int | None, seed: int = 0
           ) -> tuple[list[dict[str, Any]], int]:
    """The cases a prompt lists when the suite is larger than ``show_max``: the cases the current program fails
    (``ev`` = its evaluation; at most half of ``show_max``, in the order of ``feedback``) plus a stratified sample
    of the others. Strata = the kind of the case's graded decision (``kind``; cases with only failing decisions are
    strata of their own). Half of the sample goes to the strata the failing cases touch (the kind that was wanted
    and the kind the program returned: the cases the edit must not break), the rest round-robin over all strata.
    -> (listed cases in suite order, number of failing cases among them). The CHECK is always on the whole suite."""
    if not show_max or len(cases) <= show_max:
        return cases, sum(1 for e in ev or [] if e["verdict"] not in ("ok", "open"))
    by = {c["id"]: c for c in cases}
    fails = [e for e in ev or [] if e["verdict"] not in ("ok", "open")]
    fails.sort(key=lambda e: (e["verdict"] != "none", not by[e["id"]]["ok"]))
    failing = {e["id"] for e in fails}
    fails = fails[:max(1, show_max // 2)]
    take = {e["id"] for e in fails}

    def stratum(c: dict[str, Any]) -> str:
        return kind(c["ok"][0]) if c["ok"] else "0:" + kind(c["bad"][0] if c["bad"] else None)
    rng = random.Random(1000 + seed)
    pools: dict[str, list[dict[str, Any]]] = {}
    for c in sorted(cases, key=lambda c: c["id"]):
        if c["id"] not in failing:
            pools.setdefault(stratum(c), []).append(c)
    for v in pools.values():
        rng.shuffle(v)
    touched = []
    for e in fails:
        for k in (stratum(by[e["id"]]), kind(e.get("decision"))):
            if k in pools and k not in touched:
                touched.append(k)

    def draw(keys: list[str], n: int) -> None:
        keys = [k for k in keys if pools.get(k)]
        while n > 0 and keys:
            for k in list(keys):
                if n <= 0:
                    break
                take.add(pools[k].pop()["id"])
                n -= 1
                if not pools[k]:
                    keys.remove(k)
    room = show_max - len(take)
    draw(touched, room // 2)
    draw(sorted(pools, key=lambda k: (-len(pools[k]), k)), show_max - len(take))
    return [c for c in cases if c["id"] in take], len(fails)


_ID_RE = re.compile(r"[#\w-]*\d{3,}[\w-]*")


def single_ids(obj: dict[str, Any], cases: list[dict[str, Any]]) -> set[str]:
    """Identifier-like tokens that occur in the text or the lookup ARGUMENTS of exactly one case and in no document:
    a program that contains one is tied to a single request."""
    cnt: dict[str, int] = {}
    for c in cases:
        toks = set(_ID_RE.findall(c["request"]["text"]))
        for x in c["request"]["lookups"]:
            toks |= set(_ID_RE.findall(json.dumps(x["args"])))
        for t in toks:
            cnt[t] = cnt.get(t, 0) + 1
    doc = " ".join(d["text"] for d in obj["docs"])
    return {t for t, n in cnt.items() if n == 1 and t not in doc and len(t) >= 5}


def extract(text: str) -> str | None:
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if not m:
        return None
    src = max(m, key=len)
    return src if "def decide" in src else None


def size(src: str) -> dict[str, int]:
    lines = [x for x in src.splitlines() if x.strip() and not x.strip().startswith("#")]
    return {"loc": len(lines), "ifs": sum(1 for x in lines if re.match(r"\s*(if|elif)\b", x)), "chars": len(src)}


def evaluate(src: str, cases: list[dict[str, Any]], runner: Callable[..., list[dict[str, Any]]]
             ) -> list[dict[str, Any]]:
    res = runner(src, [c["request"] for c in cases])
    out = []
    for c, r in zip(cases, res):
        d = None if "err" in r else S.canon(r.get("out"))
        v = S.verdict(c, d)
        out.append({"id": c["id"], "verdict": v, "decision": d, "err": r.get("err") or (
            None if d is not None else f"not a decision: {json.dumps(r.get('out'), default=str)[:120]}")})
    return out


def feedback(cases: list[dict[str, Any]], ev: list[dict[str, Any]], lint: list[str], hist: list[int],
             limit: int = 14) -> str:
    by = {c["id"]: c for c in cases}
    fails = [e for e in ev if e["verdict"] not in ("ok", "open")]
    fails.sort(key=lambda e: (e["verdict"] != "none", not by[e["id"]]["ok"]))
    lines = []
    if lint:
        lines.append("REJECTED: the program names identifiers of single requests, or too many particular entities: "
                     + ", ".join(lint[:8]) + ". Replace them by rules over attributes.")
    lines.append(f"The program is inconsistent with {len(fails)} of {len(cases)} cases "
                 f"(failing counts of your programs so far: {', '.join(map(str, hist))}).")
    for e in fails[:limit]:
        c = by[e["id"]]
        got = e["err"] if e["decision"] is None else e["decision"]
        want = ("must return " + " or ".join(c["ok"])) if c["ok"] else (
            "must NOT return any of " + " ; ".join(c["bad"]) + " (all scored 0) -- another decision is right")
        lines.append(f"- {c['id']} \"{c['request']['text'][:110]}\"\n    your program: {got}\n    {want}")
    if len(fails) > limit:
        lines.append(f"... and {len(fails) - limit} more (ids: {', '.join(e['id'] for e in fails[limit:limit + 40])}).")
    lines.append("Look these cases up in the listing, find the GENERAL rule that explains them together with the "
                 "cases that already pass (do not patch case by case), and answer with the complete corrected "
                 "program in one ```python block.")
    return "\n".join(lines)


def roster_ids(src: str, obj: dict[str, Any], cases: list[dict[str, Any]]) -> list[str]:
    """Entity identifiers a program names (id-shaped tokens of the program that occur in the requests or lookups of
    the suite and in no document): its rosters and special cases. The parsimony bound of the live arm is on their
    number -- a policy change must not be explained by per-entity exceptions."""
    doc = " ".join(d["text"] for d in obj["docs"])
    blob = " ".join(c["request"]["text"] + json.dumps(c["request"]["lookups"], default=str) for c in cases)
    return sorted({t for t in _ID_RE.findall(src) if len(t) >= 5 and t in blob and t not in doc})


DOC_NOTE = ("\n\nNOTE: there is (almost) no experience yet. Implement the DOCUMENTED policy faithfully and completely "
            "-- every check, threshold, reason code and precedence the documents state -- and assume no unpublished edit "
            "that a case does not force.")
CHANGE_NOTE = ("\n\nNOTE: the policy in force may have CHANGED recently. The cases listed are the ones graded since "
               "the suspected change. The program you are shown first was consistent with everything before it: keep "
               "it and edit only what these cases require (a moved threshold, a changed constant or precedence).")


def synthesize(chat: Any, obj: dict[str, Any], *, runner: Callable[..., list[dict[str, Any]]], seed: int = 0,
               max_iters: int = 8, max_tokens: int = 16000, log: Callable[[str], None] = lambda s: None,
               start: str | None = None, roster_max: int | None = None, note: str = "",
               show_max: int | None = None, show_chars: int | None = None) -> dict[str, Any]:
    """``start``: warm start -- a previous program; it is checked first (no model call when it is still consistent)
    and otherwise REPAIRED from its failing cases. ``roster_max``: parsimony bound on ``roster_ids``.
    ``show_max`` / ``show_chars``: bound on the cases a prompt LISTS, as a number of cases and / or as characters of
    listing (``show_bound``; ``sample``: the failing cases plus a stratified sample of the passing ones; no bound or
    a suite within it: the whole suite). Every program is still run and checked on the WHOLE
    suite, and 'consistent' means consistent with every case of it."""
    cases = list(obj["cases"])
    random.Random(seed).shuffle(cases)
    base_ev: list[dict[str, Any]] | None = None
    show_max = show_bound(cases, show_max, show_chars)

    def first_msg() -> str:
        shown, nf = sample(cases, base_ev, show_max, seed)
        return material(obj, shown, total=len(cases), n_fail=nf) + note
    ids = single_ids(obj, cases)
    hist: list[int] = []
    best: dict[str, Any] | None = None
    last_src: str | None = None
    fb: str | None = None
    iters = []
    stop = "budget"

    def judge(src: str, it: int) -> tuple[int, list[str], list[dict[str, Any]]]:
        nonlocal best
        lint = sorted(t for t in ids if t in src)
        ros = roster_ids(src, obj, cases) if roster_max is not None else []
        if roster_max is not None and len(ros) > roster_max:
            lint = lint + [f"(more than {roster_max} entity ids: {', '.join(ros[:10])})"]
        ev = evaluate(src, cases, runner)
        n_fail = sum(1 for e in ev if e["verdict"] not in ("ok", "open"))
        hist.append(n_fail)
        rec = {"iter": it, "fail": n_fail, "lint": len(lint), "roster": len(ros), **size(src),
               "verdicts": {v: sum(1 for e in ev if e["verdict"] == v) for v in ("ok", "open", "miss", "bad", "none")}}
        iters.append(rec)
        log(f"iter {it}: fail {n_fail}/{len(cases)} lint {len(lint)} loc {rec['loc']}")
        key = (len(lint) > 0, n_fail)
        if best is None or key < best["key"]:
            best = {"key": key, "src": src, "iter": it, "ev": ev, "lint": lint}
        return n_fail, lint, ev

    if start:
        n_fail, lint, ev = judge(start, 0)
        if n_fail == 0 and not lint:
            stop = "kept"
            max_iters = 0
        else:
            last_src, fb, base_ev = start, feedback(cases, ev, lint, hist), ev
    for it in range(1, max_iters + 1):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": first_msg()}]
        if last_src is not None:
            msgs += [{"role": "assistant", "content": f"```python\n{last_src}\n```"}, {"role": "user", "content": fb}]
        try:
            r = chat.chat(msgs, purpose="synth_propose" if last_src is None else "synth_repair",
                          max_tokens=max_tokens, meta={"iter": it, "seed": seed})
        except Exception as e:  # noqa: BLE001 -- budget cap or API failure ends this synthesis, the best is kept
            stop = f"error: {type(e).__name__}: {str(e)[:200]}"
            break
        src = extract(r.text)
        if src is None:
            iters.append({"iter": it, "fail": None, "note": "no program in the answer"})
            if last_src is None:
                last_src, fb = "def decide(request):\n    return None", "Your answer held no ```python block with `decide`. Send the complete program."
            continue
        n_fail, lint, ev = judge(src, it)
        key = (len(lint) > 0, n_fail)
        if n_fail == 0 and not lint:
            stop = "consistent"
            break
        base = best if key > best["key"] and it >= 3 else {"src": src, "ev": ev, "lint": lint}
        last_src, base_ev = base["src"], base["ev"]
        fb = feedback(cases, base["ev"], base["lint"], hist)
        if base is best and best["src"] != src:
            fb = ("Your last program was WORSE than an earlier one; the earlier one is shown above again. "
                  "Continue from it.\n") + fb
    if best is None:
        return {"stop": stop, "iters": iters, "program": None, "consistent": False, "n_cases": len(cases)}
    by = {c["id"]: c for c in cases}
    resid = [{"id": e["id"], "verdict": e["verdict"], "cat": by[e["id"]]["meta"].get("cat"),
              "multi": by[e["id"]]["meta"].get("multi")} for e in best["ev"] if e["verdict"] not in ("ok", "open")]
    return {"stop": stop, "iters": iters, "program": best["src"], "best_iter": best["iter"],
            "consistent": not resid and not best["lint"], "residual": resid, "lint": best["lint"],
            "n_cases": len(cases), **size(best["src"])}
