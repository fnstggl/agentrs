"""Systematic exploration of decisions (system-side, mechanical, no model, no scenario knowledge).

The system owns a DECISION TABLE: one row per graded serving case (``rulecheck.case_of``) -- request type, looked-up
facts, generic features of the request text (``request_features``), the decision taken (tool + CHOICE arguments)
and whether it scored 100. Grading is deterministic, so a row with a full score says what is right in its situation
and a row below full says that its decision is wrong there (it is ELIMINATED in that situation).

Per request type the table is partitioned by a small decision tree (``derive``): tests over the features are added,
greedily and only while they help, until no leaf holds a CONFLICT -- two full-score rows with different decisions,
or a full-score row and a failed row with the same decision. A leaf with full-score rows is SOLVED (its decision
is a rule: support = its full-score rows); a leaf with failed rows only is an UNSOLVED REGION whose condition is
the path of contrast tests that separates it. Everything is re-derived from the rows after every graded case, so a
wrong region assumption corrects itself: a rule that starts failing gets its failures split off (by a feature, or,
when no feature separates them and they are all newer than the rule's last full score, by TIME -- the policy
changed, the older rows are set aside and the region is open again), and a region in which every decision of the
space has failed is split further (its cases cannot be one situation).

Decision space (``space``): the decision tools of the environment's own schemas x their choice arguments (an enum;
for a free string argument the values already used with it and the code list of the documents). Experiment plan of
a region (``plan``): the untried decisions, ordered by (i) what scored 100 in the nearest regions of the type,
(ii) what the documents attach to the fields that distinguish the region, (iii) ONE ranking proposed by the
learner, (iv) the rest in schema order; the source of every candidate is recorded with its trial.

Only what the agent saw and the scalar score enter; never a task category, a task id or grader internals.
"""
from __future__ import annotations

import itertools
import json
import re
from typing import Any

from . import rulecheck as rc

REQ_DECISION, REQ_REASON, REQ_THRESHOLD, REQ_LENGTH = ("req_states_decision", "req_states_reason",
                                                       "req_states_threshold", "req_length")
REQ_FIELDS = (REQ_DECISION, REQ_REASON, REQ_THRESHOLD, REQ_LENGTH)
NONE = "-"
MAX_ENUM = 8
MAX_DEPTH = 8
MAX_SPACE = 48
MAX_THRESHOLDS = 60
RULE_PREFIX = "X"
SOURCES = ("model", "nearest", "documents", "learner", "schema")
_THRESH = re.compile(r"\b(?:over|above|under|below|exceed\w*|at most|at least|up to|no more than|less than|more than|"
                     r"threshold of|cap of|maximum of|minimum of)\b[^.;]{0,30}?\$?\d", re.I)
_STAMP = re.compile(r"^\s*Current timestamp:\s*\d+\s*", re.I)


# ================================================================================================ tools and space
def tools_view(schemas: list[dict[str, Any]], is_read: Any) -> dict[str, Any]:
    """The environment's tools as the exploration needs them: decision tools in schema order with their CHOICE
    arguments (an enum, or a free string that names no object: not ``*_id``), the arguments that index a part
    (integers, lists), and the lookups with their required arguments."""
    out: dict[str, Any] = {"decision": {}, "read": {}}
    for s in schemas:
        f = s.get("function") or s
        name, par = str(f.get("name") or ""), f.get("parameters") or {}
        props, req = par.get("properties") or {}, list(par.get("required") or [])
        if not name or name.startswith(("skill", "recall", "wm", "map")):
            continue
        if is_read(name, {}):
            out["read"][name] = req
            continue
        choice: dict[str, Any] = {}
        index: list[str] = []
        for a, p in props.items():
            p = p if isinstance(p, dict) else {}
            if p.get("enum"):
                choice[a] = [str(x) for x in p["enum"]]
            elif p.get("type") == "string" and not re.search(r"(?:^|_)ids?$", a):
                choice[a] = None
            elif p.get("type") in ("integer", "number", "array", "object"):
                index.append(a)
        out["decision"][name] = {"choice": choice, "required": req, "index": index}
    return out


def dkey(tool: str, args: dict[str, Any] | None, tv: dict[str, Any] | None = None) -> str:
    """A decision as the table compares it: the tool and its choice arguments (sorted)."""
    ch = ((tv or {}).get("decision") or {}).get(tool, {}).get("choice")
    kept = {k: v for k, v in sorted((args or {}).items()) if rc._scalar(v) and (ch is None or k in ch)}  # noqa: SLF001
    return rc.call_text(tool, kept)


def parse_key(key: str) -> tuple[str, dict[str, str]]:
    tool, _, rest = key.partition("(")
    args = {}
    for part in rest.rstrip(")").split(", "):
        if "=" in part:
            k, _, v = part.partition("=")
            args[k.strip()] = v
    return tool, args


def case_key(case: dict[str, Any], tv: dict[str, Any] | None) -> str | None:
    d = case.get("decisions") or []
    return dkey(d[0][0], d[0][1], tv) if d else None


def code_list(doc_codes: dict[str, list[str]] | None, tv: dict[str, Any], fields: set[str]) -> list[str]:
    """The documents' code list: the code-like tokens of the document that has most of them, without the names of
    tools and looked-up fields."""
    names = set(tv.get("decision") or {}) | set(tv.get("read") or {}) | fields
    best: list[str] = []
    for d in (doc_codes or {}).values():
        cs = [c for c in d if c not in names]
        if len(cs) > len(best):
            best = cs
    return best


def space(tv: dict[str, Any], codes: list[str], used: dict[str, list[str]] | None = None) -> list[str]:
    """Every decision of the schema: decision tools x values of their choice arguments, in schema order. A tool
    whose required arguments include a part index (``execute_leg(leg)``) or that has no choice and is the plain
    closing call (``finish()``) is no single decision. ``used``: {"tool.arg": values already given, in order}."""
    out: list[str] = []
    for tool, d in (tv.get("decision") or {}).items():
        if any(a in d["required"] for a in d["index"]):
            continue
        ch = d["choice"]
        if not ch:
            if d["required"]:
                out.append(f"{tool}()")
            continue
        vals = []
        for a, enum in ch.items():
            if enum:
                vals.append([(a, v) for v in enum])
                continue
            seen = list((used or {}).get(f"{tool}.{a}") or [])
            own = [v for v in seen if v not in codes]
            vs = seen if (own and len(own) == len(seen)) else list(dict.fromkeys(seen + codes))
            if not vs and a in d["required"]:
                vs = list(codes)
            if vs:
                vals.append([(a, v) for v in vs])
            elif a in d["required"]:
                vals = []
                break
        if not vals and any(a in d["required"] for a in ch):
            continue
        for combo in itertools.islice(itertools.product(*vals), MAX_SPACE):
            if not combo and not d["required"]:
                continue
            out.append(rc.call_text(tool, dict(sorted(combo))))
    return list(dict.fromkeys(out))


def used_values(cases: list[dict[str, Any]], tv: dict[str, Any]) -> dict[str, list[str]]:
    """Values given at least twice to a free choice argument (a value given once is particular to its request)."""
    n: dict[tuple[str, str], int] = {}
    for c in cases:
        for tool, args in (c.get("decisions") or [])[:1]:
            for a, enum in (((tv.get("decision") or {}).get(tool) or {}).get("choice") or {}).items():
                if enum is None and a in (args or {}):
                    n[(f"{tool}.{a}", str(args[a]))] = n.get((f"{tool}.{a}", str(args[a])), 0) + 1
    out: dict[str, list[str]] = {}
    for (k, v), m in n.items():
        if m >= 2:
            out.setdefault(k, []).append(v)
    return out


# ================================================================================================ request text
def request_features(text: str, tv: dict[str, Any] | None, codes: list[str] | None = None, *,
                     intent_typed: bool = False, common: set[str] | None = None) -> dict[str, Any]:
    """Generic features of the request text itself: does it STATE a decision (a word of exactly one decision
    tool's own name -- not under intent typing, where that word is what the request asks for and already its
    type, and not a word most requests use: ``common``), a reason code (a known choice value), a threshold (a
    comparison phrase before a number); and how long it is. Never the task category."""
    t = _STAMP.sub("", str(text or ""))
    low = t.lower()
    ws = set(re.findall(r"[a-z]{3,}", low))
    stated = NONE
    if tv and not intent_typed:
        tools = [x for x, d in (tv.get("decision") or {}).items() if (d["required"] or d["choice"])
                 and not any(a in d["required"] for a in d["index"])]
        tk: dict[str, int] = {}
        for x in tools:
            for p in set(x.split("_")):
                tk[p] = tk.get(p, 0) + 1
        hit = [x for x in tools if any(tk[p] == 1 and len(p) >= 4 and p[:5] not in (common or set())
                                       and any(w[:5] == p[:5] or (len(p) <= 4 and w[:3] == p[:3] and len(w) <= 7)
                                               for w in ws) for p in set(x.split("_")))]
        if len(hit) == 1:
            stated = hit[0]
    reason = NONE
    for v in codes or []:
        if len(v) >= 4 and (v.lower() in low or v.lower().replace("_", " ") in low):
            reason = v
            break
    return {REQ_DECISION: stated, REQ_REASON: reason, REQ_THRESHOLD: bool(_THRESH.search(t)),
            REQ_LENGTH: min(3, len(t) // 120)}


def common_stems(cases: list[dict[str, Any]], share: float = 0.25, min_cases: int = 8) -> set[str]:
    """Word stems that at least ``share`` of the graded requests use: request boilerplate, not a stated decision."""
    if len(cases) < min_cases:
        return set()
    n: dict[str, int] = {}
    for c in cases:
        for s in {w[:5] for w in c.get("words") or []}:
            n[s] = n.get(s, 0) + 1
    return {s for s, m in n.items() if m >= share * len(cases)}


# ================================================================================================ rows
def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def feats_of(facts: dict[str, Any], derived: list[str] | tuple[str, ...] = ()) -> dict[str, Any]:
    out = {k: v for k, v in facts.items() if "." not in k and k != rc.KIND_FIELD}
    for f in derived:
        v = rc.values_of(f, facts)
        if v:
            out[f] = v[0]
    return out


def row_of(case: dict[str, Any], tv: dict[str, Any] | None, derived: list[str] | tuple[str, ...] = ()
           ) -> dict[str, Any] | None:
    k = case_key(case, tv)
    if k is None:
        return None
    return {"id": case["id"], "t": int(case.get("t") or 0), "feats": feats_of(case["facts"], derived), "dec": k,
            "full": float(case["score"]) >= 1.0}


# ================================================================================================ the tree
def _hold(test: dict[str, Any], feats: dict[str, Any]) -> bool:
    """A test on a row; a field that was not looked up is on the 'no' side."""
    if test["f"] not in feats:
        return False
    x = feats[test["f"]]
    if test["op"] == "eq":
        return rc._same(x, test["v"]) and isinstance(x, bool) == isinstance(test["v"], bool)  # noqa: SLF001
    n = rc._num(x)  # noqa: SLF001
    return n is not None and n <= test["v"]


def _conflicts(rows: list[dict[str, Any]]) -> int:
    p: dict[str, int] = {}
    n: dict[str, int] = {}
    for r in rows:
        d = p if r["full"] else n
        d[r["dec"]] = d.get(r["dec"], 0) + 1
    tot = sum(p.values())
    cross = (tot * tot - sum(v * v for v in p.values())) // 2
    return cross + sum(v * n.get(k, 0) for k, v in p.items())


LAMBDA = 1.0             # conflicts a test must resolve more than a test one rank simpler
UNDOC = 1.5              # rank added to a field the documents never mention


def documented(f: str, stems: set[str] | None) -> bool:
    """Do the documents mention the field (every part of a derived ``a+b``): a word of its name, by its stem?"""
    if stems is None:
        return True
    parts = [p for p in re.split(r"(?<=.)[+-]", f) if p]
    toks = [w for p in parts for w in re.split(r"[^a-z]+", p.lower()) if len(w) >= 4]
    return bool(toks) and all(w[:5] in stems for w in toks)


def _errors(rows: list[dict[str, Any]]) -> int:
    """The fewest rows that would have to go for a leaf to be consistent: either one decision is right (the full
    scores of other decisions and the failures of this one go), or nothing is known (every full score goes)."""
    p: dict[str, int] = {}
    n: dict[str, int] = {}
    for r in rows:
        d = p if r["full"] else n
        d[r["dec"]] = d.get(r["dec"], 0) + 1
    tot = sum(p.values())
    return min([tot] + [tot - v + n.get(k, 0) for k, v in p.items()])


def _rank(f: str, op: str, enum: bool, stems: set[str] | None = None) -> float:
    if f in REQ_FIELDS:
        return 0.5 if f != REQ_LENGTH else 3.0
    base = (0.0 if enum else 2.0) if op == "eq" else (1.5 if ("+" in f[1:] or "-" in f[1:]) else 1.0)
    return base + (0.0 if documented(f, stems) else UNDOC)


def _tests(rows: list[dict[str, Any]], allrows: list[dict[str, Any]], stems: set[str] | None = None
           ) -> list[tuple[float, dict[str, Any]]]:
    vals: dict[str, list[Any]] = {}
    for r in rows:
        for k, v in r["feats"].items():
            vals.setdefault(k, []).append(v)
    card: dict[str, set[str]] = {}
    for r in allrows:
        for k, v in r["feats"].items():
            card.setdefault(k, set()).add(str(v))
    out: list[tuple[float, dict[str, Any]]] = []
    for f in sorted(vals):
        vs = vals[f]
        if all(_is_num(v) for v in vs) and len({float(v) for v in vs}) > 2:
            pts = sorted({float(v) for v in vs})
            mids = [(a + b) / 2 for a, b in zip(pts, pts[1:])]
            if len(mids) > MAX_THRESHOLDS:
                step = len(mids) / MAX_THRESHOLDS
                mids = [mids[int(i * step)] for i in range(MAX_THRESHOLDS)]
            out += [(_rank(f, "le", False, stems), {"f": f, "op": "le", "v": round(m, 4)}) for m in mids]
            continue
        n: dict[str, int] = {}
        first: dict[str, Any] = {}
        for v in vs:
            n[str(v)] = n.get(str(v), 0) + 1
            first.setdefault(str(v), v)
        enum = len(card.get(f, ())) <= MAX_ENUM
        if len(n) < 2 and len(vs) == len(rows):
            continue
        for s, m in sorted(n.items()):
            if enum or m >= 2:
                out.append((_rank(f, "eq", enum, stems), {"f": f, "op": "eq", "v": first[s]}))
    return out


def _split(rows: list[dict[str, Any]], test: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    yes, no = [], []
    for r in rows:
        (yes if _hold(test, r["feats"]) else no).append(r)
    return yes, no


def _time_cut(rows: list[dict[str, Any]]) -> int | None:
    """The stream position from which a conflict-laden leaf is a NEW regime: every conflict is between an older
    full score and at least two newer failures of the same decision, and no full score of that decision comes
    after its first failure. None when time does not explain the conflicts."""
    cut = None
    for d in {r["dec"] for r in rows if r["full"]}:
        ok = [r["t"] for r in rows if r["full"] and r["dec"] == d]
        bad = [r["t"] for r in rows if not r["full"] and r["dec"] == d]
        if not bad:
            continue
        if len(bad) < 2 or min(bad) <= max(ok):
            return None
        cut = min(bad) if cut is None else min(cut, min(bad))
    if cut is None:
        return None
    new = [r for r in rows if r["t"] >= cut]
    return cut if _conflicts(new) == 0 else None


def _grow(rows: list[dict[str, Any]], allrows: list[dict[str, Any]], n_space: int, depth: int,
          path: list[tuple[dict[str, Any], bool]], leaves: list[dict[str, Any]], stems: set[str] | None = None) -> None:
    c = _conflicts(rows)
    tried = {r["dec"] for r in rows if not r["full"]}
    exhausted = c == 0 and not any(r["full"] for r in rows) and n_space > 0 and len(tried) >= n_space
    if (c or exhausted) and depth < MAX_DEPTH and len(rows) >= 2:
        best = None
        e0 = _errors(rows)
        for rank, t in _tests(rows, allrows, stems):
            yes, no = _split(rows, t)
            if not yes or not no:
                continue
            if c:
                after = _errors(yes) + _errors(no)
                if after >= e0 or (rank >= 2.0 and e0 - after < (2 if t["op"] == "eq" else 3)):
                    continue   # (one row is no evidence for a rule about a particular entity or about a field the
                    #            documents never mention)
                score = (after + LAMBDA * rank, rank, abs(len(yes) - len(no)), after)
            else:   # an exhausted region: the split that leaves the fewest eliminated decisions on its worse side
                ty, tn = {r["dec"] for r in yes}, {r["dec"] for r in no}
                if max(len(ty), len(tn)) >= len(tried):
                    continue
                score = (max(len(ty), len(tn)), rank, abs(len(yes) - len(no)), 0)
            if best is None or score < best[0]:
                best = (score, t, yes, no)
        if c and best is None:
            # no single test helps: a test on an enumerated field after which ONE further test does (a situation
            # that takes two facts to state: this category in that region)
            tests = _tests(rows, allrows, stems)
            for rank, t in tests:
                if rank >= 1.0 or t["op"] != "eq":
                    continue
                yes, no = _split(rows, t)
                if not yes or not no:
                    continue
                side = []
                for part in (yes, no):
                    e = _errors(part)
                    for rank2, t2 in tests:
                        if rank2 >= 2.0 or t2["f"] == t["f"]:
                            continue
                        y2, n2 = _split(part, t2)
                        if y2 and n2:
                            e = min(e, _errors(y2) + _errors(n2))
                    side.append(e)
                if sum(side) < e0:
                    score = (sum(side) + LAMBDA * (rank + 1.0), rank, abs(len(yes) - len(no)), sum(side))
                    if best is None or score < best[0]:
                        best = (score, t, yes, no)
        if c and (best is None or best[0][3] > 0):
            cut = _time_cut(rows)
            if cut is not None:   # the policy changed: the older rows are set aside, the region is open again
                new = [r for r in rows if r["t"] >= cut]
                leaves.append(_leaf(new, path, since=cut, set_aside=len(rows) - len(new)))
                return
        if best is not None:
            _, t, yes, no = best
            _grow(yes, allrows, n_space, depth + 1, path + [(t, True)], leaves, stems)
            _grow(no, allrows, n_space, depth + 1, path + [(t, False)], leaves, stems)
            return
    leaves.append(_leaf(rows, path, exhausted=exhausted))


def _leaf(rows: list[dict[str, Any]], path: list[tuple[dict[str, Any], bool]], *, since: int = 0,
          set_aside: int = 0, exhausted: bool = False) -> dict[str, Any]:
    p: dict[str, int] = {}
    tried: dict[str, int] = {}
    for r in rows:
        d = p if r["full"] else tried
        d[r["dec"]] = d.get(r["dec"], 0) + 1
    label = max(sorted(p), key=lambda k: p[k]) if p else None
    clean = _conflicts(rows) == 0
    return {"path": [(dict(t), bool(b)) for t, b in path], "when": path_when(path), "label": label,
            "support": p.get(label, 0) if label else 0, "tried": tried, "n": len(rows), "clean": clean,
            "ids": [r["id"] for r in rows], "since": since, "set_aside": set_aside, "exhausted": exhausted,
            "last_t": max((r["t"] for r in rows), default=0)}


def path_when(path: list[tuple[dict[str, Any], bool]]) -> list[dict[str, Any]]:
    """The path of a leaf as rule conditions (``rulecheck`` form); numeric bounds on one field are merged."""
    out: list[dict[str, Any]] = []
    lo: dict[str, float] = {}
    hi: dict[str, float] = {}
    for t, b in path:
        if t["op"] == "eq":
            out.append({"field": t["f"], "op": "=" if b else "!=", "value": t["v"]})
        elif b:
            hi[t["f"]] = min(hi.get(t["f"], t["v"]), t["v"])
        else:
            lo[t["f"]] = max(lo.get(t["f"], t["v"]), t["v"])
    eq = {c["field"] for c in out if c["op"] == "="}
    out = [c for c in out if c["op"] == "=" or c["field"] not in eq]
    out += [{"field": f, "op": ">", "value": v} for f, v in sorted(lo.items())]
    out += [{"field": f, "op": "<=", "value": v} for f, v in sorted(hi.items())]
    return out


def enum_fields(rows: list[dict[str, Any]]) -> list[str]:
    """The enumerated fields of a type: text / boolean fields with 2..MAX_ENUM distinct values."""
    vals: dict[str, set[str]] = {}
    num: set[str] = set()
    for r in rows:
        for k, v in r["feats"].items():
            vals.setdefault(k, set()).add(str(v))
            if _is_num(v):
                num.add(k)
    return sorted(k for k, vs in vals.items() if k not in num and 2 <= len(vs) <= MAX_ENUM
                  and k not in (REQ_LENGTH, REQ_THRESHOLD))


def signature(feats: dict[str, Any], fields: list[str]) -> str:
    return json.dumps([[f, str(feats[f])] for f in fields if f in feats])


def derive(rows: list[dict[str, Any]], n_space: int = 0, stems: set[str] | None = None) -> dict[str, Any]:
    """The regions of one request type from its rows. -> {"leaves": [...], "fields": the tested fields,
    "enum": the enumerated fields}; every leaf keeps, per failed decision, the enum signatures it failed with."""
    leaves: list[dict[str, Any]] = []
    if rows:
        _grow(sorted(rows, key=lambda r: r["t"]), rows, n_space, 0, [], leaves, stems)
    ef = [f for f in enum_fields(rows) if documented(f, stems) or f in REQ_FIELDS] or enum_fields(rows)
    by_id = {r["id"]: r for r in rows}
    for lf in leaves:
        fs: dict[str, list[str]] = {}
        for i in lf["ids"]:
            r = by_id[i]
            if not r["full"]:
                fs.setdefault(r["dec"], []).append(signature(r["feats"], ef))
        lf["fail_sigs"] = {k: sorted(set(v)) for k, v in fs.items()}
    return {"leaves": leaves, "n": len(rows), "enum": ef,
            "fields": sorted({t["f"] for lf in leaves for t, _ in lf["path"]})}


def tried_for(leaf: dict[str, Any], model: dict[str, Any], feats: dict[str, Any]) -> dict[str, int]:
    """The decisions eliminated for a request in a region: those that failed there on a request with the same
    enumerated facts (a region that no full score delimits can hold several situations; what failed in one of
    them is not eliminated in another)."""
    sig = signature(feats, model.get("enum") or [])
    return {k: 1 for k, sigs in (leaf.get("fail_sigs") or {}).items() if sig in sigs}


def failed_for(leaf: dict[str, Any], model: dict[str, Any], feats: dict[str, Any], key: str) -> bool:
    """Did decision ``key`` fail in this region on a request with the same enumerated facts as this one? (The
    executor's own decision is set aside only on that evidence: a region can be drawn too wide.)"""
    return signature(feats, model.get("enum") or []) in (leaf.get("fail_sigs") or {}).get(key, [])


def locate(model: dict[str, Any] | None, feats: dict[str, Any]) -> dict[str, Any] | None:
    """The leaf a request falls into (a tested field that was not looked up counts as on the 'no' side)."""
    for lf in (model or {}).get("leaves") or []:
        if all(_hold(t, feats) == b for t, b in lf["path"]):
            return lf
    return None


def region_key(kind: str, leaf: dict[str, Any]) -> str:
    return f"[{kind}] " + (rc.when_text(leaf["when"]) or "(the whole type)")


# ================================================================================================ the plan
def _terms(leaf: dict[str, Any], model: dict[str, Any], kind: str = "") -> set[str]:
    """Words that name what distinguishes a region: the tested fields (their name parts) and the string values of
    its conditions; for a region without conditions the fields the type's tree tests at all."""
    fields = [c["field"] for c in leaf["when"]] or list(model.get("fields") or [])
    out = {str(c["value"]).lower() for c in leaf["when"] if isinstance(c["value"], str) and c["op"] == "="}
    for f in fields:
        out |= {p for p in re.split(r"[^a-z]+", f.lower()) if len(p) >= 4}
    for part in kind.split(", "):   # the words of the request type's own label values
        if "=" in part:
            out |= {p for p in re.split(r"[^a-z]+", part.split("=", 1)[1].lower()) if len(p) >= 4}
    return {x for x in out if len(x) >= 4}


def _kind_words(kind: str) -> set[str]:
    return {p[:5] for part in kind.split(", ") if "=" in part
            for p in re.split(r"[^a-z]+", part.split("=", 1)[1].lower()) if len(p) >= 4}


def doc_decisions(leaf: dict[str, Any], model: dict[str, Any], doc_lines: list[Any], sp: list[str],
                  kind: str = "", liked: list[str] | None = None, other_kinds: list[str] | None = None) -> list[str]:
    """Decisions of the space that the documents attach to the fields distinguishing the region: a sentence that
    uses one of the region's terms and names a choice value (and, when it also uses a word of a tool's name, that
    tool first)."""
    terms = _terms(leaf, model, kind)
    score: dict[str, float] = {}
    parsed = [(k, *parse_key(k)) for k in sp]
    tk: dict[str, int] = {}
    for tool in {t for _, t, _ in parsed}:
        for p in set(tool.split("_")):
            tk[p] = tk.get(p, 0) + 1
    liked = list(liked or [])
    own = _kind_words(kind)
    others = set().union(*[_kind_words(k) for k in other_kinds or []]) - own if other_kinds else set()
    lines = []
    for item in doc_lines:   # [document key, sentence]; a document named after ANOTHER request type says nothing
        key, line = (item if isinstance(item, (list, tuple)) else ("", item))  # about this one, one named after
        kw = {w[:5] for w in re.findall(r"[a-z]{4,}", str(key).lower())}       # this type speaks about it directly
        if kw & others and not kw & own:
            continue
        lines.append((line.lower(), set(re.findall(r"[a-z]{3,}", line.lower())), bool(kw & own)))
    df = {t: sum(1 for _, ws, _o in lines if t[:5] in {w[:5] for w in ws}) for t in terms}
    for low, words, mine in lines:
        stems = {w[:4] for w in words}
        for k, tool, args in parsed:
            vals = [v for v in args.values() if len(v) >= 4]
            if vals and all(v.lower() in low for v in vals):
                rest = low
                for v in vals:   # the code's own words say nothing about the region
                    rest = rest.replace(v.lower(), " ")
                ws = {w[:5] for w in re.findall(r"[a-z]{3,}", rest)}
                hit = sum(1.0 / df[t] for t in terms if t[:5] in ws) + (2.0 if mine else 0.0)
                if hit:
                    named = any(tk[p] == 1 and p[:3] in {s[:3] for s in stems} for p in tool.split("_") if len(p) >= 4)
                    score[k] = max(score.get(k, 0.0), hit + (0.25 if named else 0.0))
    # equal by the documents: the tool that already earned a full score first (``liked``), then schema order
    pos = lambda k: liked.index(parse_key(k)[0]) if parse_key(k)[0] in liked else len(liked)  # noqa: E731
    return sorted(score, key=lambda k: (-round(score[k], 3), pos(k), sp.index(k)))


def nearest_decisions(leaf: dict[str, Any], model: dict[str, Any], elsewhere: list[str]) -> list[str]:
    """Decisions with a full score in the other regions of the type, nearest region first (longest shared path,
    then most support); then what scored 100 in other types."""
    def shared(o: dict[str, Any]) -> int:
        n = 0
        for (a, x), (b, y) in zip(leaf["path"], o["path"]):
            if a != b:
                break
            n += 1
            if x != y:
                break
        return n
    others = [o for o in model.get("leaves") or [] if o is not leaf and o["label"]]
    others.sort(key=lambda o: (-shared(o), -o["support"]))
    del elsewhere   # (what scored 100 in OTHER types only orders the tools of the remaining candidates)
    return list(dict.fromkeys(o["label"] for o in others))


def plan(leaf: dict[str, Any], model: dict[str, Any], sp: list[str], *, doc_lines: list[str] | None = None,
         ranking: list[str] | None = None, elsewhere: list[str] | None = None,
         skip: set[str] | None = None, kind: str = "", other_kinds: list[str] | None = None
         ) -> list[tuple[str, str]]:
    """The experiment plan of an unsolved region: its untried decisions in order, each with the source that put
    it there. Eliminated decisions (``leaf["tried"]``) and those in ``skip`` (not possible there) are left out."""
    out: dict[str, str] = {}
    gone = set(leaf["tried"]) | set(skip or ())
    near = nearest_decisions(leaf, model, elsewhere or [])
    liked = list(dict.fromkeys(parse_key(k)[0] for k in near + list(elsewhere or []) if parse_key(k)[1]))
    rest = sorted(sp, key=lambda k: (liked.index(parse_key(k)[0]) if parse_key(k)[0] in liked else len(liked)))
    for src, ks in (("nearest", near), ("documents", doc_decisions(leaf, model, doc_lines or [], sp, kind, liked, other_kinds)),
                    ("learner", list(ranking or [])), ("schema", rest)):
        for k in ks:
            if k in sp and k not in gone and k not in out:
                out[k] = src
    return list(out.items())


def doc_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.;])\s+|\n+|\s\|\s", str(text or "")) if len(s.strip()) >= 12]


__all__ = ["REQ_FIELDS", "REQ_DECISION", "RULE_PREFIX", "SOURCES", "case_key", "code_list", "common_stems", "derive",
           "dkey", "doc_decisions", "documented", "enum_fields", "failed_for", "signature", "tried_for", "doc_sentences", "feats_of", "locate", "nearest_decisions", "parse_key",
           "path_when", "plan", "region_key", "request_features", "row_of", "space", "tools_view", "used_values"]
