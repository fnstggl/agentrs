"""Independent re-scan of a stored experience against the raw records of its source episodes.

Used by the hygiene gate (before an experience is written) and by the audit (on what is stored). It does not call
the extractor's slotting code: it re-reads the raw records with its own traversal and checks what can be served --
goal, brief, body, rendering, and every string, key and action key of the payload's reusable part.

Findings (``scan`` -> ``[{"class", "where"}]``; the offending value is never included):
* ``email`` / ``numeric_id`` / ``alnum_id`` / ``long_hex``: an e-mail address anywhere; a number of >= 3 digits
  (not a 1xx-5xx status code), a token of >= 4 characters with a letter and a digit, or >= 16 hex digits, that
  occurs in a source episode's instruction, arguments or observations. Route text of action keys is exempt.
* ``constant_in_instruction`` / ``constant_in_observation`` / ``constant_not_structural``: a constant argument
  value (also a quoted literal inside a query template) that breaks the slotting rule of ``extract`` -- it occurs
  in the instruction (and is not lower case + structural), in an earlier observation (and is not structural), or
  nowhere without being structural. Structural = in the documentation text returned earlier in the episode, or
  attested across episodes (``Attest``).
* ``instance_key`` / ``instance_route_segment``: an argument key or a static route segment that is a whole leaf of
  an earlier observation or named in the instruction, and not structural.
* ``data_key_in_field``: an observation key that is data (sibling keys of same-shaped objects, or a capitalised
  word of the instruction) in ``returns``, a slot's source field or a consulted source's fields.
* ``goal_instruction_run`` / ``goal_instruction_word``: the goal holds >= ``GOAL_MAX_RUN`` consecutive instruction
  words, or an instruction word that is not a word of the experience's own operations and argument names.
* ``error_message_word`` / ``error_class_in_instruction``: a pitfall's error text holds a word that is neither
  error vocabulary nor a word of the failing call.
* ``step_unresolved`` / ``pitfall_unresolved``: a step or pitfall that no transition of a source episode shows.
"""
from __future__ import annotations

import json
import re
from typing import Any, Iterator

from swm2.knowledge.retrieval import stem

from .extract import (_ERR_SAFE, _METHOD_VERB, _ACTIONS, DOC_KEYS, GOAL_MAX_RUN, Attest, key_matches, key_parts,
                      reusable_part)

_MARK = re.compile(r"<[a-z]+(?:_\d+)?>|<S>|<key>")
_MAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_TOKEN = re.compile(r"[A-Za-z0-9][\w@-]*[A-Za-z0-9]")
_VER = re.compile(r"^(v\d+(\.\d+)*|\d{1,2}(\.\d+)?)$")
_ENUM = re.compile(r"^(?:[a-z]+|[A-Z][a-z]+|[a-z]+(?:[A-Z][a-z]+)+|[A-Z][A-Z_]*[A-Z])$")
_GOAL_WORDS = frozenset("using about look up more read write reads operation operations and no environment action "
                        "create update delete".split()) | frozenset(_METHOD_VERB.values()) | _ACTIONS


def _has(hay: str, s: str, ci: bool = False) -> bool:
    if not s:
        return False
    if (s.lower() not in hay.lower()) if ci else (s not in hay):
        return False
    return re.search(r"(?<![A-Za-z0-9_])" + re.escape(s) + r"(?![A-Za-z0-9_])", hay, re.I if ci else 0) is not None


def _words(text: str) -> list[str]:
    return [w.lower() for w in re.findall(r"[A-Za-z]+", re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(text or "")))]


def _flat(x: Any, values: list[str], data_keys: set[str], schema_keys: set[str], docs: str, instruction: str) -> None:
    """Own flattening of an observation: leaf values; keys split into data keys and schema keys."""
    if isinstance(x, dict):
        vals = list(x.values())
        same = len(x) >= 2 and all(isinstance(v, dict) and v for v in vals) and all(set(v) == set(vals[0]) for v in vals)
        data_map = same and not all(_has(docs, str(k)) for k in x)
        for k, v in x.items():
            ks = str(k)
            named = ks[:1].isupper() and len(ks) >= 3 and _has(instruction, ks) and not _has(docs, ks)
            if data_map or named or re.search(r"\d{2,}", ks) or not re.match(r"^[A-Za-z_][\w .-]{0,40}$", ks):
                data_keys.add(ks)
                values.append(ks)
            else:
                schema_keys.add(ks)
            _flat(v, values, data_keys, schema_keys, docs, instruction)
    elif isinstance(x, list):
        for v in x[:200]:
            _flat(v, values, data_keys, schema_keys, docs, instruction)
    elif isinstance(x, bool) or x is None:
        return
    elif isinstance(x, float) and x.is_integer():
        values.append(str(int(x)))
    elif isinstance(x, (int, float)):
        values.append(str(x))
    else:
        s = str(x)
        values.append(s)
        if s.strip()[:1] in "{[" and len(s) < 20000:
            try:
                _flat(json.loads(s), values, data_keys, schema_keys, docs, instruction)
            except ValueError:
                pass


class World:
    """What one raw episode record showed, step by step."""

    def __init__(self, raw: dict[str, Any]) -> None:
        self.raw = raw
        self.ref = str(raw.get("ref") or raw.get("episode_id") or "")
        self.instruction = str(raw.get("instruction") or "")
        self.steps = []
        for t in raw.get("transitions") or []:
            key = str(t.get("key") or t.get("action") or "")
            args = t.get("kargs") if isinstance(t.get("kargs"), dict) else (t.get("args") or {})
            self.steps.append({"id": str(t.get("id") or ""), "key": key, "args": args, "ok": bool(t.get("ok")),
                               "obs": str(t.get("observation") or ""), "read": bool(t.get("read")),
                               "doc": key in DOC_KEYS})
        self.docs_all = "\n".join(s["obs"] for s in self.steps if s["ok"] and s["doc"])
        self.data_keys: set[str] = set()
        self.schema_keys: set[str] = set()
        self._texts: list[tuple[str, set[str], set[str]] | None] = []
        for s in self.steps:
            if not s["ok"] or s["doc"]:
                self._texts.append(None)
                continue
            try:
                d = json.loads(s["obs"])
            except ValueError:
                quoted = [m.group(1) for m in re.finditer(r'"((?:[^"\\]|\\.){1,300})"\s*(?!:)', s["obs"])]
                self._texts.append((s["obs"], set(quoted), {q.lower() for q in quoted}))
                continue
            vals: list[str] = []
            _flat(d, vals, self.data_keys, self.schema_keys, self.docs_all, self.instruction)
            self._texts.append(("\n".join(vals), set(vals), {v.lower() for v in vals}))
        self.everything = self.instruction + "\n" + "\n".join(s["obs"] for s in self.steps) + "\n" + \
            "\n".join(json.dumps(s["args"], default=str, ensure_ascii=False) for s in self.steps) + "\n" + \
            "\n".join(json.dumps(t.get("args"), default=str, ensure_ascii=False) for t in raw.get("transitions") or [])

    def in_instruction(self, s: str, exact: bool = False) -> bool:
        return len(s) >= 2 and _has(self.instruction, s, ci=len(s) >= 3 and not exact)

    def docs_before(self, s: str, at: int) -> bool:
        return len(s) >= 2 and any(_has(st["obs"], s) for st in self.steps[:at] if st["ok"] and st["doc"])

    def whole_before(self, s: str, at: int) -> bool:
        return len(s) >= 2 and any(t is not None and (s in t[1] or (len(s) >= 4 and s.lower() in t[2]))
                                   for t in self._texts[:at])

    def obs_before(self, s: str, at: int) -> bool:
        return len(s) >= 2 and any(t is not None and _has(t[0], s, ci=len(s) >= 4) for t in self._texts[:at])

    def steps_matching(self, key: str, ok: bool | None = None) -> list[int]:
        return [i for i, s in enumerate(self.steps) if key_matches(key, s["key"]) and (ok is None or s["ok"] == ok)]


def _arg_leaves(x: Any, path: str = "") -> Iterator[tuple[str, str, Any]]:
    """(kind, path, value): kind ``key`` for dictionary keys, ``leaf`` for leaves."""
    if isinstance(x, dict):
        for k, v in x.items():
            ks = str(k)
            slot = bool(_MARK.fullmatch(ks))
            if not slot:
                yield "key", path, ks
            yield from _arg_leaves(v, (f"{path}.<key>" if slot else f"{path}.{ks}") if path else ("<key>" if slot else ks))
    elif isinstance(x, list):
        for v in x:
            yield from _arg_leaves(v, path + "[]")
    else:
        yield "leaf", path, x


def world_items(w: World) -> dict[str, list[list[str]]]:
    """The structural-constant evidence of one episode, recomputed from its raw record (for ``Attest.add``)."""
    doc: set[tuple[str, ...]] = set()
    free: set[tuple[str, ...]] = set()
    for i, s in enumerate(w.steps):
        if not s["ok"]:
            continue
        _, service, segs = key_parts(s["key"])
        for seg in segs if service else []:
            seg = seg.partition(":")[0]
            if "{" in seg or _VER.match(seg) or len(seg) < 2 or not re.search(r"[A-Za-z]", seg):
                continue
            item = ("seg", service, "", seg)
            if w.docs_before(seg, i):
                doc.add(item)
            elif not ((len(seg) >= 3 and w.in_instruction(seg)) or w.whole_before(seg, i)):
                free.add(item)
        for kind, path, v in _arg_leaves({k: v for k, v in s["args"].items() if k not in ("service", "method")}):
            if not isinstance(v, str) or len(v) < 2 or re.search(r"[\d\n]", v) or len(v) > 48:
                continue
            item = ("arg" if kind == "leaf" else "key", s["key"], path, v)
            if w.docs_before(v, i):
                doc.add(item)
            elif kind == "leaf" and _ENUM.match(v) and len(v) <= 32 and not w.in_instruction(v) \
                    and not w.obs_before(v, i):
                free.add(item)
    return {"doc": sorted(map(list, doc)), "free": sorted(map(list, free))}


def _strong(text: str, worlds: list[World], where: str, skip: str = "") -> list[dict[str, str]]:
    out = []
    val = _MARK.sub(" ", text)
    if _MAIL.search(val):
        out.append({"class": "email", "where": where})
    for tok in set(_TOKEN.findall(val)):
        if skip and _has(skip, tok):
            continue  # route text of an action key: API surface
        cls = ""
        if re.fullmatch(r"\d{3,}", tok) and not re.fullmatch(r"[1-5]\d\d", tok):
            cls = "numeric_id"
        elif len(tok) >= 4 and re.search(r"\d", tok) and re.search(r"[A-Za-z]", tok) \
                and not re.fullmatch(r"v\d+(\.\d+)*", tok):
            cls = "long_hex" if re.fullmatch(r"[0-9a-fA-F]{16,}", tok) else "alnum_id"
        if cls and any(_has(w.everything, tok) for w in worlds):
            out.append({"class": cls, "where": where})
    return out


def _strings(x: Any, path: str = "") -> Iterator[tuple[str, str]]:
    if isinstance(x, dict):
        for k, v in x.items():
            yield f"{path}.{k}", str(k)
            yield from _strings(v, f"{path}.{k}")
    elif isinstance(x, list):
        for v in x:
            yield from _strings(v, path + "[]")
    elif isinstance(x, (str, int, float)) and not isinstance(x, bool):
        yield path, str(x)


def _check_call(w: World, at: int, raw_key: str, gkey: str, args: Any, attest: Attest, where: str) -> list[dict[str, str]]:
    """The slotting rule, re-checked for one stored call against the step ``at`` of ``w`` that it came from."""
    out = []

    def structural(item: tuple[str, ...], v: str, seen: bool, enum_like: bool = True) -> bool:
        return w.docs_before(v, at) or attest.ok(item, w.ref, seen, enum_like)
    _, service, segs = key_parts(gkey)
    for seg in segs if service else []:
        seg = seg.partition(":")[0]
        if "{" in seg or _VER.match(seg) or len(seg) < 2 or not re.search(r"[A-Za-z]", seg):
            continue
        seen = (len(seg) >= 3 and w.in_instruction(seg)) or w.whole_before(seg, at)
        if seen and not structural(("seg", service, "", seg), seg, True):
            out.append({"class": "instance_route_segment", "where": where + ".key"})
    for kind, path, v in _arg_leaves(args):
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out.append({"class": "constant_not_structural", "where": f"{where}.args.{path}"})  # a number is a slot
            continue
        if not isinstance(v, str):
            continue
        if kind == "key":
            seen = w.whole_before(v, at) or (v[:1].isupper() and w.in_instruction(v, exact=True))
            if len(v) >= 3 and seen and not structural(("key", raw_key, path, v), v, True):
                out.append({"class": "instance_key", "where": f"{where}.args.{path}"})
            continue
        lits = [(v, path)]
        if _MARK.search(v) or re.match(r"^\s*select\b.+\bfrom\b", v, re.I | re.S):  # a template: its quoted literals
            lits = [(m.group(1).strip("%"), path + "'") for m in re.finditer(r"['\"]((?:[^'\"\\]|\\.)*)['\"]", v)]
        for lit, p in lits:
            if len(lit) < 2 or _MARK.search(lit) or re.search(r"\s", lit) and not lit.strip():
                continue
            if re.search(r"\s", lit) or len(lit) > 48 or re.search(r"\d", lit):
                if not (len(lit) <= 40 and not re.search(r"[\d\n]", lit) and not w.in_instruction(lit)
                        and structural(("arg", raw_key, p, lit), lit, w.obs_before(lit, at), False)):
                    out.append({"class": "constant_not_structural", "where": f"{where}.args.{p}"})  # must be a slot
                continue
            item = ("arg", raw_key, p, lit)
            enum_like = bool(_ENUM.match(lit)) and len(lit) <= 32
            inst = w.in_instruction(lit)
            seen = inst or w.obs_before(lit, at)
            ok = structural(item, lit, seen, enum_like)
            if inst and not (lit.islower() and ok):
                out.append({"class": "constant_in_instruction", "where": f"{where}.args.{p}"})
            elif seen and not inst and not ok:
                out.append({"class": "constant_in_observation", "where": f"{where}.args.{p}"})
            elif not seen and not ok:
                out.append({"class": "constant_not_structural", "where": f"{where}.args.{p}"})
    return out


def _best(checks: list[list[dict[str, str]]]) -> list[dict[str, str]]:
    return min(checks, key=len) if checks else []


def scan(payload: dict[str, Any], brief: str, body: str, raws: list[dict[str, Any]], attest: Attest | None = None,
         rendered: str = "") -> list[dict[str, str]]:
    """Leak findings of one experience (module docstring). ``raws``: raw records of its source episodes, the origin
    first; an empty list checks only what needs no source."""
    attest = attest if attest is not None else Attest()
    worlds = [World(r) for r in raws]
    by_ev = {w.raw.get("episode_id"): w for w in worlds}
    p = reusable_part(payload)
    out: list[dict[str, str]] = []
    pat = p.get("pattern") or []
    keys = [str(s.get("key")) for s in pat] + [str(c.get("key")) for c in p.get("consulted") or []] + \
        list((p.get("exploration") or {}).get("keys") or {})
    for pf in p.get("pitfalls") or []:
        keys += [str(pf.get("key"))] + ([str(pf["fix"].get("key"))] if pf.get("fix") else [])
    route_text = " ".join(keys)
    # ---- strong identifiers, everywhere
    skip_fields = (".signature", ".format", ".scope", ".env", ".extraction_version", ".code")
    for path, val in _strings({k: v for k, v in p.items() if k not in ("signature", "format", "scope", "env")}):
        if path.endswith(skip_fields) or ".key" in path and path.endswith(".key"):
            continue
        if path.startswith(".exploration.keys."):
            continue
        out += _strong(val, worlds, "payload" + path, route_text)
    for where, text in (("brief", brief), ("body", str(body or "").split("\n\nSources:")[0]), ("render", rendered)):
        out += _strong(re.sub(r"Signature: \w+", " ", str(text or "")), worlds, where, route_text)
    # ---- the slotting rule, per stored call
    origin = next((s for s in payload.get("sources") or [] if s.get("role") == "origin"), None)
    w0 = by_ev.get((origin or {}).get("episode"))
    if w0 is not None:
        idx = {s["id"]: i for i, s in enumerate(w0.steps)}
        tids = list(origin.get("transitions") or [])
        n = 0
        for k, st in enumerate(pat):
            at = idx.get(tids[n]) if n < len(tids) else None
            n += int(st.get("repeat") or 1)
            if at is None:
                if k < 60:
                    out.append({"class": "step_unresolved", "where": f"pattern[{k}]"})
                continue
            out += _check_call(w0, at, w0.steps[at]["key"], str(st.get("key")), st.get("args"), attest, f"pattern[{k}]")
    for k, pf in enumerate(p.get("pitfalls") or []):
        cands = []
        for w in worlds:
            for at in w.steps_matching(str(pf.get("key")), ok=False):
                c = _check_call(w, at, w.steps[at]["key"], str(pf.get("key")), pf.get("args"), attest, f"pitfalls[{k}]")
                fix = pf.get("fix")
                if fix:
                    later = [j for j in w.steps_matching(str(fix.get("key")), ok=True) if j > at]
                    if not later:
                        continue
                    c = c + _best([_check_call(w, j, w.steps[j]["key"], str(fix.get("key")), fix.get("args"), attest,
                                               f"pitfalls[{k}].fix") for j in later])
                cands.append(c)
        if worlds and not cands:
            out.append({"class": "pitfall_unresolved", "where": f"pitfalls[{k}]"})
        out += _best(cands)
    for k in keys if worlds else []:
        if k in [str(s.get("key")) for s in pat]:
            continue
        cands = [_check_call(w, at, w.steps[at]["key"], k, {}, attest, "keys") for w in worlds
                 for at in w.steps_matching(k)]
        out += _best(cands) if cands else [{"class": "step_unresolved", "where": "keys"}]
    # ---- observation keys that are data
    data = set().union(*[w.data_keys for w in worlds]) if worlds else set()
    schema = set().union(*[w.schema_keys for w in worlds]) if worlds else set()
    fields = [(f"pattern[{k}].returns", x) for k, s in enumerate(pat) for x in s.get("returns") or []]
    fields += [(f"slots.{n}.from.field", seg) for n, d in (p.get("slots") or {}).items()
               if isinstance(d.get("from"), dict)
               for seg in re.split(r"[.\[\]]+", str(d["from"].get("field") or "").replace("<key>", ""))]
    fields += [(f"consulted[{k}].fields", seg) for k, c in enumerate(p.get("consulted") or [])
               for f in c.get("fields") or [] for seg in re.split(r"[.\[\]]+", str(f))]
    for where, seg in fields:
        if seg and seg != "*" and seg in data and seg not in schema:
            out.append({"class": "data_key_in_field", "where": where})
    # ---- goal
    goal = str(p.get("goal") or "")
    api = {x for k in keys for x in _words(k)} | {x for s in pat for kind, _, v in _arg_leaves(s.get("args"))
                                                  if kind == "key" for x in _words(v)} | set(p.get("services") or [])
    api_stems = {stem(x) for x in api}
    for w in worlds:
        g = re.findall(r"<[a-z_0-9]+>|\w+", goal)
        inst = " " + " ".join(re.findall(r"\w+", w.instruction)).lower() + " "
        run = 0
        for a in range(len(g)):
            for b in range(a + 1, len(g) + 1):
                if g[b - 1].startswith("<") or (" " + " ".join(g[a:b]).lower() + " ") not in inst:
                    break
                run = max(run, b - a)
        if run >= GOAL_MAX_RUN:
            out.append({"class": "goal_instruction_run", "where": "goal"})
        for word in set(re.findall(r"[A-Za-z]{3,}", _MARK.sub(" ", goal))):
            lw = word.lower()
            if _has(w.instruction, word, ci=True) and lw not in api and lw not in _GOAL_WORDS \
                    and stem(lw) not in api_stems:
                out.append({"class": "goal_instruction_word", "where": "goal"})
    # ---- error text of pitfalls
    for k, pf in enumerate(p.get("pitfalls") or []):
        err = pf.get("error") or {}
        own = set(_words(str(pf.get("key")))) | {x for kind, _, v in _arg_leaves(pf.get("args")) if kind == "key"
                                                 for x in _words(v)}
        cls = str(err.get("class") or "")
        own |= {cls.lower()} if cls else set()
        for word in re.findall(r"[A-Za-z]+(?:['-][A-Za-z]+)*", _MARK.sub(" ", str(err.get("message") or ""))):
            if word.lower() not in _ERR_SAFE and word.lower() not in own:
                out.append({"class": "error_message_word", "where": f"pitfalls[{k}].error.message"})
        for what in (cls, err.get("code") if isinstance(err.get("code"), str) else ""):
            if what and len(what) >= 3 and any(_has(w.instruction, what, ci=True) for w in worlds):
                out.append({"class": "error_class_in_instruction", "where": f"pitfalls[{k}].error"})
    uniq: dict[tuple[str, str], dict[str, str]] = {}
    for f in out:
        uniq.setdefault((f["class"], f["where"]), f)
    return list(uniq.values())
