"""Independent re-scan of a stored experience against the raw records of its source episodes.

Used by the hygiene gate (before an experience is written) and by the audit (on what is stored). It does not call
the extractor's slotting, attestation or observation-walking code: it re-reads the raw records with its own
traversal (``World``), rebuilds the evidence for structural constants from the raw records of the store
(``Evidence`` -- never from outcome files, never from the extractor's ``Attest`` index), and checks what can be
served -- goal, brief, body, rendering, and every string, key and action key of the payload's reusable part.

Structural constants (``Evidence``; the rule, stated once more because this module decides on its own): a constant
is structural only on evidence that is independent of the episode's own instance data --
* documentation for that operation and argument: a documentation lookup (in the episode -- before or after the
  call -- or in another episode of the store at the same operation and argument path) gives the value in a value
  position of
  the argument (``_doc_value``); for a route segment, an argument key or a bare word of a query: as a name of the
  API (``_doc_name``). When the episode was not shown the value at all, a lookup that names both the value and the
  argument is enough;
* recurrence, for enum-shaped values: >= 2 episodes of different task refs used it at that operation and argument
  path, none of them had been shown it (instruction, or ANY earlier observation as logged: failed calls and long
  lists included), their instructions differ and the other argument values of their calls differ. An episode
  that was shown the value needs two such other episodes.

Findings (``scan`` -> ``[{"class", "where"}]``; the offending value is never included):
* ``email`` / ``numeric_id`` / ``alnum_id`` / ``long_hex``: an e-mail address anywhere; a number of >= 3 digits
  (not a 1xx-5xx status code), a token of >= 4 characters with a letter and a digit, or >= 16 hex digits, that
  occurs in a source episode's instruction, arguments or observations. Route text of action keys is exempt.
* ``constant_in_instruction`` / ``constant_in_observation`` / ``constant_not_structural``: a constant argument
  value (also a quoted literal or an instance word inside a query template) that breaks the slotting rule -- it
  occurs in the instruction (and is not lower case + structural), was shown by an earlier observation (and is not
  structural), or nowhere without being structural.
* ``instance_key`` / ``instance_route_segment``: an argument key or a static route segment that is a whole leaf of
  an earlier observation, named in the instruction, a proper-name-shaped part of an observation leaf (keys), or a
  slug of task words / of an observation leaf -- and not structural.
* ``data_key_in_field``: an observation key that is data (sibling keys of similar objects, a capitalised word of
  the instruction, or a container-valued key that neither the documentation, the operation's route, generic API
  nouns nor recurrence attest) in ``returns``, a slot's source field, a consulted source's fields or a decision
  path.
* ``goal_instruction_run`` / ``goal_instruction_word``: the goal holds >= ``GOAL_MAX_RUN`` consecutive instruction
  words, or an instruction word that is not a word of the experience's own operations and argument names.
* ``error_message_word`` / ``error_class_in_instruction`` / ``error_class_is_instance``: a pitfall's error text
  holds a word that is neither error vocabulary nor a word of the failing call; its class is a word of the task,
  was shown to a source episode, or is not error vocabulary.
* ``task_key_not_a_hash``: ``task_keys`` holds something that is not a 10-hex-digit hash.
* ``step_unresolved`` / ``pitfall_unresolved``: a step or pitfall that no transition of a source episode shows.
* conditions (``applies_when`` / ``not_when`` / ``decision.reads[].observed``; own rule, not ``decision.py``'s
  code): ``condition_value_class`` (a value class that is not a JSON constant, a list / comparison class or an
  enum), ``condition_value_shape`` (an enum value with a digit, whitespace, > 24 characters or not enum-shaped),
  ``condition_value_in_instruction`` (it occurs in a source or evidence episode's instruction),
  ``condition_value_not_attested`` (neither given by the documentation an episode read as a value of its field,
  nor a whole observation leaf in >= 2 source / evidence episodes of different task refs with different
  instructions), ``condition_threshold`` (a comparison source that is not ``task#j`` / ``<read>::<path>#j``).
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Iterator

from swm2.knowledge.retrieval import stem

# Only vocabularies (word lists), key syntax and constants are shared with the extractor -- no slotting, attestation
# or observation-walking code.
from .extract import (_ACTIONS, _CLASS_WORDS, _ERR_SAFE, _GENERIC_KEYS, _METHOD_VERB, _SQL_WORDS, DOC_KEYS,
                      GOAL_MAX_RUN, key_matches, key_parts, reusable_part)

_MARK = re.compile(r"<[a-z]+(?:_\d+)?>|<S>|<key>")
_MAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_TOKEN = re.compile(r"[A-Za-z0-9][\w@-]*[A-Za-z0-9]")
_VER = re.compile(r"^(v\d+(\.\d+)*|\d{1,2}(\.\d+)?)$")
_ENUM = re.compile(r"^(?:[a-z]+|[A-Z][a-z]+|[a-z]+(?:[A-Z][a-z]+)+|[A-Z][A-Z_]*[A-Z])$")
_PROPER_NAME = re.compile(r"^[A-Z][a-z]+(?:[ .'-][A-Z][a-z]+)*$")
_GENERIC = frozenset(stem(w) for w in _GENERIC_KEYS)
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


def _squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text).lower())


def _slug_in(token: str, text: str) -> bool:
    """``token`` is 2..4 consecutive words of ``text`` glued together (any separators, any case), >= 6 characters."""
    sq = _squash(token)
    if len(sq) < 6:
        return False
    ws = re.findall(r"[a-z0-9]+", str(text).lower())
    return any("".join(ws[i:i + n]) == sq for n in (2, 3, 4) for i in range(len(ws) - n + 1))


def _route_words(key: str, instruction: str) -> set[str]:
    """Stems of the words of an operation's own route that the task does not name."""
    method, service, segs = key_parts(key)
    if not service:
        return {stem(w) for w in _words(key)}
    out = {stem(w) for w in _words(service)} | {stem(method)}
    for seg in segs:
        base = seg.partition(":")[0]
        if "{" in base or _VER.match(base) or re.search(r"\d", base) or not re.search(r"[A-Za-z]", base):
            continue
        if (len(base) >= 3 and _has(instruction, base, ci=True)) or _slug_in(base, instruction):
            continue
        out |= {stem(w) for w in _words(seg)}
    return out


def _holds_records(v: Any) -> bool:
    return (isinstance(v, dict) and bool(v)) or (isinstance(v, list) and any(isinstance(e, (dict, list)) for e in v[:20]))


def _repeats(x: Any, counts: dict[tuple[str, str], int], path: str = "") -> dict[tuple[str, str], int]:
    if isinstance(x, dict):
        for k, v in x.items():
            if _holds_records(v):
                counts[(path, str(k))] = counts.get((path, str(k)), 0) + 1
            if isinstance(v, (dict, list)):
                _repeats(v, counts, f"{path}.{k}")
    elif isinstance(x, list):
        for v in x[:200]:
            if isinstance(v, (dict, list)):
                _repeats(v, counts, path + "[]")
    return counts


def _flat(x: Any, values: list[str], data_keys: set[str], schema_keys: set[str], docs: str, instruction: str,
          route: set[str] | None = None, counts: dict[tuple[str, str], int] | None = None, path: str = "") -> None:
    """Own flattening of an observation: leaf values; keys split into data keys and schema keys. A key is data when
    it is one of >= 2 siblings holding similar objects, capitalised and named by the task, not identifier-like --
    or when its value holds records and nothing independent of the instance says it is schema (documentation, the
    operation's route, generic API nouns for lower-case keys, or recurrence in >= 2 records)."""
    counts = counts if counts is not None else {}
    if isinstance(x, dict):
        vals = list(x.values())
        same = len(x) >= 2 and all(isinstance(v, dict) and v for v in vals) and all(
            len(set(v) & set(vals[0])) * 2 >= min(len(v), len(vals[0])) and set(v) & set(vals[0]) for v in vals)
        data_map = same and not all(_has(docs, str(k)) for k in x)
        for k, v in x.items():
            ks = str(k)
            named = ks[:1].isupper() and len(ks) >= 3 and _has(instruction, ks) and not _has(docs, ks)
            filed = False
            if route is not None and _holds_records(v) and counts.get((path, ks), 0) < 2 and not _has(docs, ks):
                ws = [stem(w) for w in _words(ks)]
                filed = not ws or not (all(w in route for w in ws) or (
                    not ks[:1].isupper() and all(w in route or w in _GENERIC for w in ws)))
            if data_map or named or filed or re.search(r"\d{2,}", ks) or not re.match(r"^[A-Za-z_][\w .-]{0,40}$", ks):
                data_keys.add(ks)
                values.append(ks)
            else:
                schema_keys.add(ks)
            _flat(v, values, data_keys, schema_keys, docs, instruction, route, counts, f"{path}.{ks}")
    elif isinstance(x, list):
        for v in x[:200]:
            _flat(v, values, data_keys, schema_keys, docs, instruction, route, counts, path + "[]")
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
                d = json.loads(s)
            except ValueError:
                return
            _flat(d, values, data_keys, schema_keys, docs, instruction, route, _repeats(d, {}) if route is not None else None)


def _doc_value(text: str, name: str, value: str) -> bool:
    """Own check that a documentation text gives ``value`` as a value of the argument / field ``name``: the value
    follows the name in the same sentence (<= 200 characters) after a ``:`` ``=`` ``(`` ``[`` or ``|``."""
    if not name or not value or value not in text:
        return False
    for m in re.finditer(r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])", text, re.I):
        tail = text[m.end():m.end() + 200]
        cut = re.search(r"\.\s|[\n;]", tail)
        tail = tail[:cut.start()] if cut else tail
        v = re.search(r"(?<![A-Za-z0-9_])" + re.escape(value) + r"(?![A-Za-z0-9_])", tail)
        if v and re.search(r"[:=(\[|]", tail[:v.start()]):
            return True
    return False


def _doc_name(text: str, word: str) -> bool:
    """Own check that a documentation text shows ``word`` as a name of the API: a route or operation-id segment
    (``/word``, ``.word``), the object after FROM, a quoted name, a name before ``:`` / ``=``, or an item of a
    bracketed list of >= 3 names."""
    e = re.escape(word)
    if re.search(r"(?:[/.]|\bFROM\s+|[\"'`])" + e + r"(?![\w-])|(?<![A-Za-z0-9_])" + e + r"[\"'`]?\s*[:=]", text):
        return True
    # ... or enumerated in a bracketed list of names: {FirstName, LastName (required), Company}
    item = re.compile(r"^[\"'`]?[A-Za-z_][\w.]*[\"'`]?(?:\s*\([^()]{0,40}\))?(?:\s*:\s*[\w<>\[\]|.]+)?$")
    for m in re.finditer(r"(?<![A-Za-z0-9_])" + e + r"(?![A-Za-z0-9_])", text):
        lo, hi, depth = -1, -1, 0
        for i in range(m.start() - 1, max(-1, m.start() - 601), -1):  # the innermost bracket that is still open
            if text[i] in ")]}":
                depth += 1
            elif text[i] in "([{":
                if depth == 0:
                    lo = i
                    break
                depth -= 1
        depth = 0
        for j in range(m.end(), min(len(text), m.end() + 600)) if lo >= 0 else ():
            if text[j] in "([{":
                depth += 1
            elif text[j] in ")]}":
                if depth == 0:
                    hi = j
                    break
                depth -= 1
        if hi < 0:
            continue
        items = [x.strip() for x in re.split(r",(?![^()]*\))", text[lo + 1:hi]) if x.strip()]
        names = [x for x in items if item.match(x)]
        if len(items) >= 3 and len(names) * 5 >= len(items) * 4 and any(
                re.match(r"^[\"'`]?" + e + r"(?![\w.])", x) for x in names):
            return True
    return False


def _name_of(path: str) -> str:
    last = re.sub(r"(?:\[\]|')+$", "", str(path)).split(".")[-1].replace("[]", "")
    return last if re.fullmatch(r"[A-Za-z_][\w-]*", last) else ""


def _field_before(query: str) -> str:
    m = re.search(r"([A-Za-z_][\w.]*)\s*(?:=|!=|<>|<=|>=|<|>|\bLIKE\b|\b(?:NOT\s+)?IN\s*\(|\bINCLUDES\s*\()\s*"
                  r"(?:(?:'[^']*'|\"[^\"]*\")\s*,\s*)*$", query, re.I)
    return m.group(1).split(".")[-1] if m else ""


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
            obs = shown = str(t.get("observation") or "")
            if "\\" in obs:  # escapes: also what the text decodes to
                try:
                    shown = obs + "\n" + json.dumps(json.loads(obs), ensure_ascii=False)
                except ValueError:
                    pass
            self.steps.append({"id": str(t.get("id") or ""), "key": key, "args": args, "ok": bool(t.get("ok")),
                               "obs": obs, "shown": shown, "read": bool(t.get("read")), "doc": key in DOC_KEYS})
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
            _flat(d, vals, self.data_keys, self.schema_keys, self.docs_all, self.instruction,
                  _route_words(s["key"], self.instruction), _repeats(d, {}))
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

    def shown_before(self, s: str, at: int) -> bool:
        """``s`` occurs in the logged text of any earlier observation that is not documentation (failed calls
        included; the raw text, so no list or leaf cap applies)."""
        if len(s) < 2:
            return False
        ci = len(s) >= 3
        return any(_has(st["shown"], s, ci) for st in self.steps[:at] if not (st["ok"] and st["doc"]))

    def seen_before(self, s: str, at: int) -> bool:
        return self.in_instruction(s) or self.obs_before(s, at) or self.shown_before(s, at)

    def part_before(self, s: str, at: int) -> bool:
        """exact-case bounded part of a leaf of an earlier successful observation"""
        return len(s) >= 2 and any(t is not None and _has(t[0], s) for t in self._texts[:at])

    def slug_before(self, s: str, at: int) -> bool:
        """``s`` is a slug of consecutive instruction words or of an earlier observation leaf"""
        sq = _squash(s)
        if len(sq) < 6:
            return False
        if _slug_in(s, self.instruction):
            return True
        return any(t is not None and s not in t[1] and any(6 <= len(v) <= 80 and _squash(v) == sq for v in t[1])
                   for t in self._texts[:at])

    def doc_strength(self, s: str, at: int, name: str = "", kind: str = "arg") -> str:
        """"arg": a documentation lookup of the episode gives ``s`` as a value of the argument ``name`` (as a name of
        the API for ``kind`` seg / name); "text": it names the value and the argument; "": neither. Every lookup
        of the episode counts, whenever it was made (``at`` is not used): documentation is not instance data."""
        if len(s) < 2:
            return ""
        out = ""
        for st in self.steps:
            if not (st["ok"] and st["doc"]) or not _has(st["obs"], s):
                continue
            if kind == "arg":
                named = bool(name) and _has(st["obs"], name, ci=True)
                if named and _doc_value(st["obs"], name, s):
                    return "arg"
                if named or not name:
                    out = "text"
            else:
                if _doc_name(st["obs"], s):
                    return "arg"
                out = "text"
        return out

    def fingerprint(self, at: int, s: str) -> str:
        """``<hash of the call's other argument values>.<hash of the instruction>``"""
        rest = sorted({x for _, _, v in _arg_leaves({k: v for k, v in self.steps[at]["args"].items()
                                                     if k not in ("service", "method")}, keys=True)
                       for x in [_text(v)] if x is not None and x != s})
        b = _h(self.instruction)
        return (_h(rest) if rest else b) + "." + b

    def steps_matching(self, key: str, ok: bool | None = None) -> list[int]:
        return [i for i, s in enumerate(self.steps) if key_matches(key, s["key"]) and (ok is None or s["ok"] == ok)]


def _h(x: Any) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _text(v: Any) -> str | None:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def _arg_leaves(x: Any, path: str = "", keys: bool = False) -> Iterator[tuple[str, str, Any]]:
    """(kind, path, value): kind ``key`` for dictionary keys, ``leaf`` for leaves. ``keys``: slot-shaped keys too."""
    if isinstance(x, dict):
        for k, v in x.items():
            ks = str(k)
            slot = bool(_MARK.fullmatch(ks))
            if not slot or keys:
                yield "key", path, ks
            yield from _arg_leaves(v, (f"{path}.<key>" if slot else f"{path}.{ks}") if path else ("<key>" if slot else ks),
                                   keys)
    elif isinstance(x, list):
        for v in x:
            yield from _arg_leaves(v, path + "[]", keys)
    else:
        yield "leaf", path, x


def _in_path(path: str) -> bool:
    return path == "path" or path.startswith(("path.", "path["))


_SELECT = re.compile(r"^\s*select\b.+\bfrom\b", re.I | re.S)
_QLIT = re.compile(r"'((?:[^'\\]|\\.)*)'|\"((?:[^\"\\]|\\.)*)\"")


def _literals(v: str, path: str) -> list[tuple[str, str, str]]:
    """(literal, path, field it is compared with) of the quoted literals of a query text / template."""
    out = []
    for m in _QLIT.finditer(v):
        lit = m.group(1) if m.group(1) is not None else m.group(2)
        out.append((lit.strip("%"), path + "'", _field_before(v[:m.start()])))
    return out


class Evidence:
    """What the raw records of a store attest about constants -- recomputed here from the records themselves, by
    this module's own reading of them (never from outcome files, never by the extractor's code).

    A constant ``(kind, operation key or service, argument path, value)`` is STRUCTURAL for an episode only on
    evidence that is independent of the episode's own instance data:
    * documentation: a documentation lookup, in this episode or in another one of the store, gives the value as
      a value of that argument (``_doc_value``; for a route segment, argument key or query word:
      as a name of the API, ``_doc_name``). For a value the episode was NOT shown (it occurs neither in the
      instruction nor in any earlier observation, failed calls included) it is enough that the lookup names the
      value and the argument;
    * recurrence (enum-shaped values only): >= 2 episodes of DIFFERENT task refs used the value at that operation
      and argument path while they had not been shown it, their instructions differ, and the other argument values
      of those calls differ. An episode that WAS shown the value needs two such other episodes.
    """

    def __init__(self, raws: Any = ()) -> None:
        self.doc: dict[tuple[str, ...], str] = {}
        self.free: dict[tuple[str, ...], dict[str, set[str]]] = {}
        for r in raws:
            self.add(r)

    def merge(self, other: "Evidence") -> "Evidence":
        for item, strength in other.doc.items():
            self._doc(item, strength)
        for item, by in other.free.items():
            for ref, fps in by.items():
                self.free.setdefault(item, {}).setdefault(ref, set()).update(fps)
        return self

    def _doc(self, item: tuple[str, ...], strength: str) -> None:
        if strength and self.doc.get(item) != "arg":
            self.doc[item] = strength

    def add(self, raw: Any) -> None:
        w = raw if isinstance(raw, World) else World(raw)
        if w.raw.get("learn") is False:
            return  # a frozen probe run attests nothing
        for i, st in enumerate(w.steps):
            if not st["ok"]:
                continue  # a failed call attests nothing
            _, service, segs = key_parts(st["key"])
            for seg in segs if service else []:
                seg = seg.partition(":")[0]
                if "{" in seg or _VER.match(seg) or len(seg) < 2 or not re.search(r"[A-Za-z]", seg):
                    continue
                item = ("seg", service, "", seg)
                self._doc(item, w.doc_strength(seg, i, "", "seg"))
                if not ((len(seg) >= 3 and w.in_instruction(seg)) or w.whole_before(seg, i) or w.slug_before(seg, i)):
                    self.free.setdefault(item, {}).setdefault(w.ref, set()).add(w.fingerprint(i, seg))
            for kind, path, v in _arg_leaves({k: v for k, v in st["args"].items() if k not in ("service", "method")}):
                if not isinstance(v, str):
                    continue
                if kind == "key":
                    self._doc(("key", st["key"], path, v), w.doc_strength(v, i, "", "name"))
                    continue
                cands = _literals(v, path) if _SELECT.match(v) else [(v, path, _name_of(path))]
                for lit, p, name in cands:
                    if len(lit) < 2 or re.search(r"[\d\n]", lit) or len(lit) > 48:
                        continue
                    route = _in_path(p)  # a route parameter: one item path, attested as a name of the API
                    item = ("arg", st["key"], "path" if route else p, lit)
                    strength = w.doc_strength(lit, i, "", "name") if route else w.doc_strength(lit, i, name)
                    self._doc(item, strength)
                    if not strength and _ENUM.match(lit) and len(lit) <= 32 and not w.seen_before(lit, i):
                        self.free.setdefault(item, {}).setdefault(w.ref, set()).add(w.fingerprint(i, lit))

    def ok(self, item: tuple[str, ...], ref: str, seen: bool, enum_like: bool = True, fp: str = "") -> bool:
        d = self.doc.get(item)
        if d == "arg" or (d and not seen):
            return True
        if not enum_like:
            return False
        by = {r: f for r, f in self.free.get(item, {}).items() if r != ref}
        if not seen and fp:
            by[ref] = {fp}
        if len(by) < 2:
            return False
        # one fingerprint per task ref such that both halves (arguments, instruction) differ between two refs
        refs = sorted(by)
        return any(a.split(".")[0] != b.split(".")[0] and a.split(".")[-1] != b.split(".")[-1]
                   for n, r1 in enumerate(refs) for r2 in refs[n + 1:] for a in by[r1] for b in by[r2])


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


def _check_call(w: World, at: int, raw_key: str, gkey: str, args: Any, ev: Evidence, where: str) -> list[dict[str, str]]:
    """The slotting rule, re-checked for one stored call against the step ``at`` of ``w`` that it came from."""
    out = []

    def structural(item: tuple[str, ...], v: str, seen: bool, enum_like: bool = True, name: str = "",
                   kind: str = "arg") -> bool:
        if item[0] == "arg" and _in_path(item[2]):  # a route parameter (see ``Evidence.add``)
            item, name, kind = (item[0], item[1], "path", item[3]), "", "name"
        st = w.doc_strength(v, at, name, kind)
        if st == "arg" or (st and not seen):
            return True
        return ev.ok(item, w.ref, seen, enum_like, "" if seen else w.fingerprint(at, v))
    _, service, segs = key_parts(gkey)
    for seg in segs if service else []:
        seg = seg.partition(":")[0]
        if "{" in seg or _VER.match(seg) or len(seg) < 2 or not re.search(r"[A-Za-z]", seg):
            continue
        inst = len(seg) >= 3 and w.in_instruction(seg)
        whole = w.whole_before(seg, at)
        slug = not (inst or whole) and w.slug_before(seg, at)
        if not (inst or whole or slug) or structural(("seg", service, "", seg), seg, True, kind="seg"):
            continue
        if inst and not whole and seg.islower() and seg in _ACTIONS:
            continue  # an action word of the API ("archive") that the task uses too
        out.append({"class": "instance_route_segment", "where": where + ".key"})
    for kind, path, v in _arg_leaves(args):
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out.append({"class": "constant_not_structural", "where": f"{where}.args.{path}"})  # a number is a slot
            continue
        if not isinstance(v, str):
            continue
        if kind == "key":
            if len(v) < 3:
                continue
            seen = w.whole_before(v, at) or (v[:1].isupper() and w.in_instruction(v, exact=True)) \
                or (bool(_PROPER_NAME.match(v)) and v not in w.schema_keys and w.part_before(v, at)) \
                or w.slug_before(v, at)
            if seen and not structural(("key", raw_key, path, v), v, True, kind="name"):
                out.append({"class": "instance_key", "where": f"{where}.args.{path}"})
            continue
        lits = [(v, path, _name_of(path))]
        if _MARK.search(v) or _SELECT.match(v):  # a template: its quoted literals, and its bare words
            lits = _literals(v, path)
            bare = _QLIT.sub(" '' ", v)
            for m in re.finditer(r"<[^<>\s]*>|[A-Za-z_][\w.]*", bare):
                t = m.group(0)
                if t.startswith("<") or re.search(r"\d", t):
                    continue
                obj = re.search(r"\b(?:from|join|update|into)\s+$", bare[:m.start()], re.I) is not None
                for word in dict.fromkeys([t] + t.split(".")):
                    if len(word) < 2 or word.upper() in _SQL_WORDS:
                        continue
                    named = (obj or not word.islower()) and len(word) >= 3 and any(
                        not x.group(0).islower() for x in re.finditer(
                            r"(?<![A-Za-z0-9_])" + re.escape(word) + r"(?![A-Za-z0-9_])", w.instruction, re.I))
                    if not (named or w.whole_before(word, at) or w.slug_before(word, at)):
                        continue
                    if w.doc_strength(word, at, "", "name") != "arg":
                        out.append({"class": "constant_in_instruction" if named else "constant_in_observation",
                                    "where": f"{where}.args.{path}"})
        for lit, p, name in lits:
            if len(lit) < 2 or _MARK.search(lit) or re.search(r"\s", lit) and not lit.strip():
                continue
            if re.search(r"\s", lit) or len(lit) > 48 or re.search(r"\d", lit):
                if not (len(lit) <= 40 and not re.search(r"[\d\n]", lit) and not w.in_instruction(lit)
                        and structural(("arg", raw_key, p, lit), lit, w.obs_before(lit, at) or w.shown_before(lit, at),
                                       False, name)):
                    out.append({"class": "constant_not_structural", "where": f"{where}.args.{p}"})  # must be a slot
                continue
            item = ("arg", raw_key, p, lit)
            enum_like = bool(_ENUM.match(lit)) and len(lit) <= 32
            inst = w.in_instruction(lit)
            seen = inst or w.obs_before(lit, at) or w.shown_before(lit, at)
            ok = structural(item, lit, seen, enum_like, name)
            if inst and not (lit.islower() and ok):
                out.append({"class": "constant_in_instruction", "where": f"{where}.args.{p}"})
            elif seen and not inst and not ok:
                out.append({"class": "constant_in_observation", "where": f"{where}.args.{p}"})
            elif not seen and not ok:
                out.append({"class": "constant_not_structural", "where": f"{where}.args.{p}"})
    return out


def _best(checks: list[list[dict[str, str]]]) -> list[dict[str, str]]:
    return min(checks, key=len) if checks else []


_CONST_CLASSES = frozenset(("bool:true", "bool:false", "null", "list:empty", "list:nonempty", "absent", "cmp:gt",
                            "cmp:lt", "cmp:eq"))


def condition_values(p: dict[str, Any]) -> list[tuple[str, str, str, str]]:
    """(where, field path, comparison source, value class) of everything a payload's conditions can show."""
    out = []
    for name in ("applies_when", "not_when"):
        for k, c in enumerate(p.get(name) or []):
            for v in list(c.get("values") or []) + list(c.get("excludes") or []):
                out.append((f"{name}[{k}]", str(c.get("path") or ""), str(c.get("against") or ""), str(v)))
    for k, r in enumerate((p.get("decision") or {}).get("reads") or []):
        for path, v in (r.get("observed") or {}).items():
            out.append((f"decision.reads[{k}].observed", str(path), "", str(v)))
    return out


def has_enum_condition(p: dict[str, Any]) -> bool:
    return any("enum:" in v for _, _, _, v in condition_values(p))


def _conditions(p: dict[str, Any], worlds: list[World]) -> list[dict[str, str]]:
    out = []
    for where, path, against, v in condition_values(p):
        if against and not re.fullmatch(r"(?:task|[^#~]+::[^#~]+)#[1-9]", against):
            out.append({"class": "condition_threshold", "where": where})
        name = [x for x in re.split(r"[.\[\]#]+", path) if x and x != "*"][-1:] or [""]
        for cls in v.split("|"):
            if cls in _CONST_CLASSES:
                continue
            typ, _, val = cls.partition(":")
            if typ != "enum":
                out.append({"class": "condition_value_class", "where": where})
            elif not _ENUM_VALUE.match(val) or len(val) > 24:
                out.append({"class": "condition_value_shape", "where": where})
            elif any(_has(w.instruction, val, ci=True) for w in worlds):
                out.append({"class": "condition_value_in_instruction", "where": where})
            elif worlds:
                doc = any(_doc_value(w.docs_all, name[0], val) for w in worlds)
                refs = {w.ref: _h(w.instruction) for w in worlds
                        if any(t is not None and val in t[1] for t in w._texts)}  # noqa: SLF001
                if not doc and (len(refs) < 2 or len(set(refs.values())) < 2):
                    out.append({"class": "condition_value_not_attested", "where": where})
    return out


_ENUM_VALUE = re.compile(r"^(?:[a-z]+(?:_[a-z]+)*|[A-Z][a-z]+|[a-z]+(?:[A-Z][a-z]+)+|[A-Z][A-Z_]*[A-Z])$")


def scan(payload: dict[str, Any], brief: str, body: str, raws: list[dict[str, Any]], evidence: Any = None,
         rendered: str = "", evidence_raws: list[dict[str, Any]] | None = None) -> list[dict[str, str]]:
    """Leak findings of one experience (module docstring). ``raws``: raw records of its source episodes, the origin
    first; an empty list checks only what needs no source. ``evidence``: the ``Evidence`` of the store's raw
    records; anything else (None, the extractor's attestation index) is ignored and the evidence is recomputed
    from ``raws`` and ``evidence_raws`` alone."""
    worlds = [World(r) for r in raws]
    attest = evidence if isinstance(evidence, Evidence) else Evidence(
        worlds + [World(r) for r in evidence_raws or [] if r.get("episode_id") not in {x.get("episode_id") for x in raws}])
    by_ev = {w.raw.get("episode_id"): w for w in worlds}
    p = reusable_part(payload)
    out: list[dict[str, str]] = []
    pat = p.get("pattern") or []
    keys = [str(s.get("key")) for s in pat] + [str(c.get("key")) for c in p.get("consulted") or []] + \
        list((p.get("exploration") or {}).get("keys") or {}) + \
        [str(r.get("key")) for r in (p.get("decision") or {}).get("reads") or []] + \
        [str(c.get("key")) for n in ("applies_when", "not_when") for c in p.get(n) or []]
    for pf in p.get("pitfalls") or []:
        keys += [str(pf.get("key"))] + ([str(pf["fix"].get("key"))] if pf.get("fix") else [])
    route_text = " ".join(keys)
    # ---- strong identifiers, everywhere
    skip_fields = (".signature", ".format", ".scope", ".env", ".extraction_version", ".code", ".shape", ".group",
                   ".write")
    for path, val in _strings({k: v for k, v in p.items() if k not in ("signature", "format", "scope", "env",
                                                                       "task_keys")}):
        if path.endswith(skip_fields) or ".key" in path and path.endswith(".key"):
            continue
        if path.startswith(".exploration.keys."):
            continue
        out += _strong(val, worlds, "payload" + path, route_text)
    tk = p.get("task_keys")
    if tk is not None and not (isinstance(tk, list) and all(isinstance(x, str) and re.fullmatch(r"[0-9a-f]{10}", x)
                                                            for x in tk)):
        out.append({"class": "task_key_not_a_hash", "where": "payload.task_keys"})  # only hashes may sit there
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
    # ---- the query templates of consulted sources: their bare words and literals, against the reads they describe
    for k, c in enumerate(p.get("consulted") or [] if worlds else []):
        if not c.get("query"):
            continue
        cands = [_check_call(w, at, w.steps[at]["key"], str(c.get("key")), {"query": str(c["query"])}, attest,
                             f"consulted[{k}]") for w in worlds for at in w.steps_matching(str(c.get("key")), ok=True)]
        out += [f for f in _best(cands) if f["where"].endswith(("args.query", "args.query'"))]
    # ---- observation keys that are data
    data = set().union(*[w.data_keys for w in worlds]) if worlds else set()
    schema = set().union(*[w.schema_keys for w in worlds]) if worlds else set()
    fields = [(f"pattern[{k}].returns", x) for k, s in enumerate(pat) for x in s.get("returns") or []]
    fields += [(f"slots.{n}.from.field", seg) for n, d in (p.get("slots") or {}).items()
               if isinstance(d.get("from"), dict)
               for seg in re.split(r"[.\[\]]+", str(d["from"].get("field") or "").replace("<key>", ""))]
    fields += [(f"consulted[{k}].fields", seg) for k, c in enumerate(p.get("consulted") or [])
               for f in c.get("fields") or [] for seg in re.split(r"[.\[\]]+", str(f))]
    dpaths = [(f"decision.reads[{k}]", f) for k, r in enumerate((p.get("decision") or {}).get("reads") or [])
              for f in list(r.get("fields") or []) + list(r.get("observed") or {})]
    dpaths += [(f"{n}[{k}].path", str(c.get("path") or "") + " " + str(c.get("against") or "").partition("::")[2])
               for n in ("applies_when", "not_when") for k, c in enumerate(p.get(n) or [])]
    fields += [(where, seg) for where, f in dpaths for seg in re.split(r"[.\[\]#~ ]+", str(f))]
    seen_worlds = worlds + [World(r) for r in evidence_raws or []
                            if r.get("episode_id") not in by_ev]
    out += _conditions(p, seen_worlds)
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
        if cls:
            parts = [x for x in cls.lower().split("_") if x]
            safe = [x in _ERR_SAFE or x in own or x in _CLASS_WORDS for x in parts]
            shown = any(len(x) >= 3 and not ok_ and any(
                _has(w.instruction, x, ci=True) or _has(json.dumps([st["args"] for st in w.steps], default=str), x, ci=True)
                or any(st["ok"] and not st["doc"] and _has(st["obs"], x, ci=True) for st in w.steps)
                for w in worlds) for x, ok_ in zip(parts, safe))
            if not parts or sum(safe) * 2 < len(parts) or (len(parts) == 1 and not safe[0]) or shown:
                out.append({"class": "error_class_is_instance", "where": f"pitfalls[{k}].error"})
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
