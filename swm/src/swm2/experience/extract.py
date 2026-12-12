"""Deterministic (LLM-free) extraction of structured experiences from one raw episode record.

Eligibility (``extract``)
-------------------------
* score >= full score (1.0)  -> exactly one **positive** experience, or the skip reason ``no_successful_actions``
  when the episode has no successful environment action.
* score < full score         -> **negative** experiences only when the trace carries causal information:
  - ``error_fix``: an errored action followed later by a successful corrected variant -- the same action key (the
    arguments changed), or the same method and service on a similar route (>= half of the static route segments
    shared); one experience per distinct error->fix signature, at most ``MAX_NEGATIVES``;
  - ``terminal_failure``: the last errored action that was never corrected, when it is a write or the last action
    of the episode.
  Otherwise the episode is skipped with ``failed_no_errors`` (no errored action at all) or
  ``failed_errors_without_fix_or_terminal_action``.

Parameterization (``Slotter``)
------------------------------
Every argument leaf of every action is either kept as a constant or replaced by a typed slot ``<type_n>``; the same
concrete value always gets the same slot, which is what makes value flow visible.
* ``None`` and booleans are kept. Numbers -> ``number`` (``id`` in a path position).
* Strings, first match: e-mail -> ``email``; URL -> ``url``; ISO / written date -> ``date`` / ``datetime``;
  SELECT...FROM text -> ``query``; whitespace or > 48 chars -> ``text`` (``name`` for 2-4 capitalised words);
  a path identifier or an identifier-shaped token (digit, ``_``/``-``/``@`` mix, hash, uuid) -> ``id``.
* What is left is constant-shaped (``lower``, ``Capitalised``, ``camelCase``, ``UPPER_ENUM``, <= 32 chars). It stays
  a constant only if it does not occur in the instruction and is not a value of any earlier non-documentation
  observation; otherwise it is instance data and becomes a ``name`` (capitalised) or ``value`` slot.
* Each slot records where its value came from: ``instruction``, ``{"step": i, "field": path}`` for the earliest
  earlier successful non-documentation step whose observation contains the value, or ``agent`` (composed by the
  executor). Text-like slots list the slots whose values they contain (``mentions``).

Dependency slice: the successful writes, plus (transitively) every read that a slot of a kept step is bound to.
All other steps are exploration and are only counted by action key. A read-only full-score episode keeps its
successful non-documentation reads. Consecutive identical steps (same key and argument shape) are one step with a
repeat count.

Signature (dedup key): env, polarity, and the sequence of write steps as (action key, argument shape), with
immediately repeated blocks of up to 3 steps collapsed; argument shape = sorted (path, slot-or-constant value).
Reads, slot numbering, slot types, concrete values and repeat counts are not part of it. Read-only patterns use
their read keys instead. Negative experiences are keyed by (failing key, error code/class, fix kind, fix key,
argument-shape difference).
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from typing import Any

from swm2.knowledge.hygiene import identifier_tokens

VERSION = "1"
PAYLOAD_TYPE = "swm3.experience/1"
DOC_KEYS = ("search_api", "read_docs")  # documentation lookups: their observations are not world data
MAX_NEGATIVES = 4
MAX_PATTERN_STEPS = 40
FULL_SCORE = 1.0

SKIP_NO_ACTIONS = "no_successful_actions"
SKIP_FAILED_NO_ERRORS = "failed_no_errors"
SKIP_FAILED_NO_CAUSE = "failed_errors_without_fix_or_terminal_action"
SKIP_REASONS = (SKIP_NO_ACTIONS, SKIP_FAILED_NO_ERRORS, SKIP_FAILED_NO_CAUSE)

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_URL = re.compile(r"(?:https?|ftp)://\S+", re.I)
_MONTH = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|"
          r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
_DATETIME = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?")
_DATE = re.compile(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|"
                   rf"{_MONTH}\.? \d{{1,2}}(?:st|nd|rd|th)?,? \d{{4}}|\d{{1,2}} {_MONTH}\.? \d{{4}}|"
                   rf"{_MONTH}\.? \d{{1,2}}(?:st|nd|rd|th)?\b", re.I)
_QUERY = re.compile(r"^\s*select\b.+\bfrom\b", re.I | re.S)
_CONST = re.compile(r"^(?:[a-z]+|[A-Z][a-z]+|[a-z]+(?:[A-Z][a-z]+)+|[A-Z][A-Z_]*[A-Z])$")
_NAME = re.compile(r"^(?:[A-Z][\w'.&-]*)(?: (?:[A-Z][\w'.&-]*|of|and|the|&)){1,3}$")
_SLOT = re.compile(r"^<([a-z]+_\d+)>$")
_VERSION = re.compile(r"^(v\d+(\.\d+)*|\d{1,2}(\.\d+)?)$")
_QUOTED = re.compile(r"'[^'\n]{1,200}'|\"[^\"\n]{1,200}\"|`[^`\n]{1,200}`")
_IDISH = re.compile(r"(?<![\w<])(?=[\w.@-]*[\d_@])(?=[\w.@-]*[A-Za-z_@])(?!v?\d{1,2}(?:\.\d+)*(?![\w.-]))"
                    r"[A-Za-z0-9][\w.@-]*[A-Za-z0-9]")
_ERR_KEEP = frozenset("get post put patch delete head options json api id ids url uri http https invalid unknown input "
                      "error field value type object required missing not found bad request unauthorized forbidden "
                      "no handler payload name received".split())
_NUM = re.compile(r"(?<![\w<])[$€£]?\d[\d,]*(?:\.\d+)?%?(?![\w>])")
_CAPWORD = re.compile(r"\b[A-Z][A-Za-z'&-]*[a-z][A-Za-z'&-]*\b|\b[A-Z]{2,}\b")
_STARTERS = frozenset(
    "review check find update create send use when if the for today please then make add look get our we a an i all "
    "each any once after before also note do identify determine draft reply post log schedule follow there this "
    "that these those it its you your they their compile prepare process handle run go read write set mark move "
    "close open notify email message record ensure verify confirm calculate summarize summarise generate build "
    "search list fetch pull match assign route flag remove delete cancel reschedule escalate refund respond answer "
    "with from in on at by as to of and or but not no every some only new next last first second third finally "
    "using based given according while until since because so both either neither who what which where why how "
    "can could should would may might must will shall is are was were be been being have has had here need want "
    "let s he she his her them us me my one two three four five six seven eight nine ten".split())


def sha(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def is_slot(x: Any) -> bool:
    return isinstance(x, str) and bool(_SLOT.match(x))


# ================================================================================================ observations
def _walk(x: Any, path: str, out: dict[str, str], cap: int = 4000) -> None:
    if len(out) >= cap:
        return
    if isinstance(x, dict):
        for k, v in x.items():
            ks = str(k)
            seg = "*" if (identifier_tokens(ks) or _EMAIL.fullmatch(ks) or not re.match(r"^[A-Za-z_][\w .-]{0,40}$", ks)
                          or re.search(r"\d{2,}", ks)) else ks
            _walk(v, f"{path}.{seg}" if path else seg, out, cap)
    elif isinstance(x, list):
        for v in x[:200]:
            _walk(v, path + "[]", out, cap)
    elif isinstance(x, bool) or x is None:
        return
    elif isinstance(x, (int, float)):
        out.setdefault(_numstr(x), path)
    elif isinstance(x, str):
        out.setdefault(x, path)
        s = x.strip()
        if s[:1] in "{[" and len(s) < 20000:  # JSON carried as a string
            try:
                _walk(json.loads(s), path, out, cap)
            except ValueError:
                pass


def _numstr(x: Any) -> str:
    if isinstance(x, float) and x.is_integer():
        return str(int(x))
    return str(x)


def obs_values(obs: str) -> dict[str, str]:
    """value (as text) -> field path, for every leaf of a JSON observation; quoted strings of a non-JSON (or
    truncated) one, with an empty path."""
    out: dict[str, str] = {}
    s = str(obs or "")
    try:
        _walk(json.loads(s), "", out)
        return out
    except ValueError:
        pass
    for m in re.finditer(r'"((?:[^"\\]|\\.){1,300})"\s*(:)?', s):
        if m.group(2):
            continue  # a key
        try:
            out.setdefault(json.loads('"' + m.group(1) + '"'), "")
        except ValueError:
            out.setdefault(m.group(1), "")
    for m in re.finditer(r"(?<![\w.\"])(\d{4,})(?![\w.\"])", s):
        out.setdefault(m.group(1), "")
    return out


def top_keys(obs: str, cap: int = 6) -> list[str]:
    try:
        d = json.loads(str(obs or ""))
    except ValueError:
        return []
    if isinstance(d, list):
        d = d[0] if d and isinstance(d[0], dict) else {}
    if not isinstance(d, dict):
        return []
    return [str(k) for k in d if re.match(r"^[A-Za-z_][A-Za-z_]{0,30}$", str(k))][:cap]


# ================================================================================================ masking
def mask_text(text: str, concrete: dict[str, str] | None = None, keep: frozenset[str] = frozenset(),
              names: bool = False) -> str:
    """``text`` with e-mails, URLs, dates, quoted strings, identifier-shaped tokens and numbers replaced by typed
    markers; ``concrete`` (value -> slot type) values are replaced too. ``names=True`` also masks capitalised words
    that are not in ``keep`` (lower case) and not common sentence starters."""
    s = " ".join(str(text or "").split())
    s = _EMAIL.sub("<email>", s)
    s = _URL.sub("<url>", s)
    s = _DATETIME.sub("<date>", s)
    s = _DATE.sub("<date>", s)
    s = _QUOTED.sub("<text>", s)
    for v, typ in sorted((concrete or {}).items(), key=lambda kv: -len(kv[0])):
        if len(v) >= 3 and v in s:
            s = re.sub(r"(?<![\w<])" + re.escape(v) + r"(?![\w>])", f"<{typ}>", s)
    s = _IDISH.sub("<id>", s)
    for tok, _what in identifier_tokens(s):
        s = s.replace(tok, "<id>")
    s = _NUM.sub("<number>", s)
    if names:
        def cap(m: re.Match[str]) -> str:
            w = m.group(0)
            return w if (w.lower() in keep or w.lower() in _STARTERS) else "<name>"
        s = _CAPWORD.sub(cap, s)
    s = re.sub(r"(<[a-z]+>)(?:[\s,/&-]*\1)+", r"\1", s)
    return s.strip()


def abstract_goal(instruction: str, concrete: dict[str, str], keep: frozenset[str], limit: int = 240) -> str:
    g = mask_text(str(instruction or "")[:1200], concrete, keep, names=True)
    if len(g) > limit:
        g = g[:limit].rsplit(" ", 1)[0] + " ..."
    return g


# ================================================================================================ slots
class Slotter:
    """Assigns typed slots to concrete argument values of one episode (see the module docstring)."""

    def __init__(self, instruction: str, steps: list[dict[str, Any]]) -> None:
        self.instruction = str(instruction or "")
        self.steps = steps
        self.values: list[dict[str, str] | None] = [None] * len(steps)
        self.by_value: dict[str, str] = {}  # concrete value -> slot name
        self.defs: dict[str, dict[str, Any]] = {}  # slot name -> {"type", "from", "mentions"}
        self.concrete: dict[str, str] = {}  # slot name -> concrete value (never leaves this object)
        self.n: Counter[str] = Counter()

    def _vals(self, i: int) -> dict[str, str]:
        if self.values[i] is None:
            st = self.steps[i]
            self.values[i] = obs_values(st["obs"]) if st["ok"] and st["key"] not in DOC_KEYS else {}
        return self.values[i]  # type: ignore[return-value]

    def _in_instruction(self, s: str, numeric: bool) -> bool:
        if len(s) < (4 if numeric else 3):
            return False
        return bool(re.search(r"(?<![\w])" + re.escape(s) + r"(?![\w])", self.instruction, flags=0 if numeric else re.I))

    def _source(self, s: str, at: int, numeric: bool) -> Any:
        if self._in_instruction(s, numeric):
            return "instruction"
        if len(s) >= (4 if numeric else 3):
            for i in range(at):
                vals = self._vals(i)
                if s in vals:
                    return {"step": i, "field": vals[s]}
        return "agent"

    def _seen_before(self, s: str, at: int) -> bool:
        if len(s) < 3:  # too short to tell instance data from a constant ("me", "en")
            return False
        if self._in_instruction(s, False):
            return True
        return any(s in self._vals(i) for i in range(at))

    def _type(self, v: Any, at: int, in_path: bool) -> str | None:
        """Slot type, or None when the value stays a constant."""
        if isinstance(v, (int, float)):
            return "id" if in_path else "number"
        s = v.strip()
        if not s:
            return None
        if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", s):
            return "id" if in_path else "number"
        if _EMAIL.fullmatch(s):
            return "email"
        if _URL.match(s):
            return "url"
        if _DATETIME.fullmatch(s):
            return "datetime"
        if _DATE.fullmatch(s):
            return "date"
        if _QUERY.match(s):
            return "query"
        if re.search(r"\s", s) or len(s) > 48:
            return "name" if (_NAME.match(s) and len(s) <= 48) else "text"
        if _CONST.match(s) and len(s) <= 32 and not identifier_tokens(s):
            if not self._seen_before(s, at):
                return None
            return "name" if s[:1].isupper() and not s.isupper() else "value"
        return "id" if (in_path or re.search(r"[\d_@:/#-]", s) or identifier_tokens(s)) else "value"

    def leaf(self, v: Any, at: int, in_path: bool = False) -> Any:
        if v is None or isinstance(v, bool):
            return v
        if not isinstance(v, (int, float, str)):
            v = json.dumps(v, sort_keys=True, default=str)
        if isinstance(v, (int, float)) and not in_path and abs(v) < 1000:
            return "<number>"  # small numbers (page sizes, counts, flags): typed, but no identity and no flow
        key = _numstr(v) if isinstance(v, (int, float)) else v
        if key in self.by_value:
            return f"<{self.by_value[key]}>"
        typ = self._type(v, at, in_path)
        if typ is None:
            return v
        self.n[typ] += 1
        name = f"{typ}_{self.n[typ]}"
        d: dict[str, Any] = {"type": typ, "from": self._source(key, at, isinstance(v, (int, float)))}
        if typ in ("text", "query", "url", "name"):
            ment = [n for n, c in self.concrete.items() if len(c) >= 4 and c in key]
            if ment:
                d["mentions"] = ment[:8]
        self.by_value[key] = name
        self.defs[name] = d
        self.concrete[name] = key
        return f"<{name}>"

    def param(self, v: Any, at: int, in_path: bool = False) -> Any:
        if isinstance(v, dict):
            out = {}
            for k, x in v.items():
                ks = str(k)
                if _EMAIL.fullmatch(ks) or identifier_tokens(ks) or re.search(r"\d{3,}", ks):
                    ks = str(self.leaf(ks, at, True))
                out[ks] = self.param(x, at, in_path)
            return out
        if isinstance(v, list):
            items, seen = [], set()
            for x in v:
                p = self.param(x, at, in_path)
                sg = json.dumps(shape(p))
                if sg not in seen:
                    seen.add(sg)
                    items.append(p)
            return items[:3]
        return self.leaf(v, at, in_path)

    def args(self, step: dict[str, Any], at: int) -> dict[str, Any]:
        a = step.get("args") or {}
        out: dict[str, Any] = {}
        for k, v in (a.items() if isinstance(a, dict) else []):
            if k in ("service", "method"):  # carried by the action key
                continue
            out[str(k)] = self.param(v, at, in_path=(k == "path"))
        return out


def shape(p: Any, path: str = "") -> list[list[str]]:
    """Sorted [path, "S" | "C:<json>"] of a parameterized value (slot numbering and types dropped)."""
    out: list[list[str]] = []
    if isinstance(p, dict):
        for k, v in p.items():
            kk = "<key>" if is_slot(k) else str(k)
            out += shape(v, f"{path}.{kk}" if path else kk)
    elif isinstance(p, list):
        for v in p:
            out += shape(v, path + "[]")
    else:
        out.append([path, "S" if is_slot(p) else "C:" + json.dumps(p, sort_keys=True, default=str)])
    return sorted(out)


def slots_in(p: Any) -> list[str]:
    out: list[str] = []
    if isinstance(p, dict):
        for k, v in p.items():
            if is_slot(k):
                out.append(k[1:-1])
            out += slots_in(v)
    elif isinstance(p, list):
        for v in p:
            out += slots_in(v)
    elif is_slot(p):
        out.append(p[1:-1])
    return list(dict.fromkeys(out))


def collapse_blocks(seq: list[Any], max_len: int = 3) -> list[Any]:
    """Drop immediately repeated blocks of up to ``max_len`` items (A A A -> A; A B A B -> A B)."""
    changed = True
    while changed:
        changed = False
        for n in range(1, max_len + 1):
            out, i = [], 0
            while i < len(seq):
                if i + 2 * n <= len(seq) and seq[i:i + n] == seq[i + n:i + 2 * n]:
                    i += n
                    changed = True
                else:
                    out.append(seq[i])
                    i += 1
            seq = out
    return seq


# ================================================================================================ routes, errors
def key_parts(key: str) -> tuple[str, str, list[str]]:
    """(method, service, route segments) of an action key; ('', '', [key]) for keys that are not method_service/route."""
    method, sep, rest = str(key).partition("_")
    if not sep or "/" not in rest:
        return "", "", [str(key)]
    service, _, route = rest.partition("/")
    return method, service, [s for s in route.split("/") if s]


def service_of(key: str) -> str:
    return key_parts(key)[1]


def route_tail(key: str, n: int = 2) -> str:
    method, service, segs = key_parts(key)
    if not service:
        return str(key)
    static = [s for s in segs if not _VERSION.match(s)]
    return f"{method.upper()} {service} {'/'.join(static[-n:]) or '/'}"


def entity_of(key: str) -> str:
    _, service, segs = key_parts(key)
    if not service:
        return ""
    for s in reversed(segs):
        s = s.split(":")[0]
        if s and "{" not in s and not _VERSION.match(s) and re.match(r"^[A-Za-z][A-Za-z_.-]*$", s):
            return s
    return ""


def error_of(obs: str, concrete: dict[str, str]) -> dict[str, Any]:
    code, msg = None, str(obs or "")[:400]
    try:
        d = json.loads(str(obs or ""))
    except ValueError:
        d = None
    if isinstance(d, dict):
        e = d.get("error", d.get("errors", d.get("message")))
        if isinstance(e, list) and e:
            e = e[0]
        if isinstance(e, dict):
            c = e.get("code", e.get("status", e.get("errorCode")))
            code = c if isinstance(c, (int, str)) and not isinstance(c, bool) else None
            msg = str(e.get("message") or e.get("error") or json.dumps(e, sort_keys=True))[:400]
        elif e is not None:
            msg = str(e)[:400]
        if code is None and isinstance(d.get("code", d.get("status")), (int, str)):
            code = d.get("code", d.get("status"))
    else:
        m = re.search(r"\b([45]\d\d)\b", msg[:80])
        code = int(m.group(1)) if m else None
    m = re.match(r"\s*([A-Z][A-Z_]{3,})\b", msg)
    cls = m.group(1) if m else ""
    if isinstance(code, str) and (len(code) > 40 or identifier_tokens(code)):
        code = None
    masked = mask_text(msg, concrete, _ERR_KEEP, names=True)[:160]
    return {"code": code, "class": cls, "message": masked}


def _static(segs: list[str]) -> list[str]:
    return [s for s in segs if "{" not in s and not _VERSION.match(s)]


def is_variant(a: str, b: str) -> str:
    """'' or how action key ``b`` is a corrected variant of ``a``."""
    if a == b:
        return "args_changed"
    ma, sa, ra = key_parts(a)
    mb, sb, rb = key_parts(b)
    if not sa or ma != mb or sa != sb:
        return ""
    x, y = set(_static(ra)), set(_static(rb))
    if x and y and len(x & y) / max(len(x), len(y)) >= 0.5:
        return "route_changed"
    return ""


# ================================================================================================ extraction
def normalise_steps(raw: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for i, t in enumerate(raw.get("transitions") or []):
        key = str(t.get("key") or t.get("action") or "")
        out.append({"i": i, "id": str(t.get("id") or f"{raw.get('episode_id')}:{t.get('step', i)}"), "key": key,
                    "args": t.get("kargs") if isinstance(t.get("kargs"), dict) else (t.get("args") or {}),
                    "ok": bool(t.get("ok")), "obs": str(t.get("observation") or ""), "read": bool(t.get("read"))})
    return out


def _source(raw: dict[str, Any], transition_ids: list[str], role: str = "origin") -> dict[str, Any]:
    fb = raw.get("feedback") or {}
    return {"episode": raw["episode_id"], "feedback": fb.get("id") or f"{raw['episode_id']}:feedback",
            "ref": raw.get("ref"), "t": raw.get("t"), "score": fb.get("score"), "role": role,
            "transitions": transition_ids[:60]}


def _collapse_steps(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for s in steps:
        if out and out[-1]["key"] == s["key"] and out[-1]["_shape"] == s["_shape"]:
            out[-1]["repeat"] += 1
            out[-1]["_ids"].append(s["_ids"][0])
            out[-1]["_src"].append(s["_src"][0])
            for y in s["yields"]:
                if y not in out[-1]["yields"]:
                    out[-1]["yields"].append(y)
        else:
            out.append(s)
    return out


def extract(raw: dict[str, Any], *, full_score: float = FULL_SCORE) -> dict[str, Any]:
    """-> {"experiences": [payload, ...], "skip_reason": str | None, "polarity": ..., "stats": {...}}.
    Pure function of the raw record; payloads carry one source (this episode) and ``support`` 1."""
    steps = normalise_steps(raw)
    fb = raw.get("feedback") or {}
    score = float(fb.get("score") or 0.0)
    positive = score >= full_score - 1e-9
    sl = Slotter(raw.get("instruction") or "", steps)
    params = [sl.args(s, s["i"]) for s in steps]  # in order: slot sources only look backwards
    stats = {"steps": len(steps), "ok": sum(s["ok"] for s in steps), "errors": sum(not s["ok"] for s in steps),
             "writes": sum(s["ok"] and not s["read"] for s in steps), "score": score}
    pitfalls, terminal = _pitfalls(raw, steps, params, sl)
    base = {"format": PAYLOAD_TYPE, "extraction_version": VERSION, "env": raw.get("env") or "",
            "scope": raw.get("scope") or ""}
    if positive:
        if not any(s["ok"] for s in steps):
            return {"experiences": [], "skip_reason": SKIP_NO_ACTIONS, "polarity": "positive", "stats": stats}
        return {"experiences": [_positive(raw, base, steps, params, sl, pitfalls, stats)], "skip_reason": None,
                "polarity": "positive", "stats": stats}
    if not any(not s["ok"] for s in steps):
        return {"experiences": [], "skip_reason": SKIP_FAILED_NO_ERRORS, "polarity": "negative", "stats": stats}
    exps = [_negative(raw, base, p, sl, stats) for p in pitfalls if p["fix"] is not None][:MAX_NEGATIVES]
    if terminal is not None:
        exps.append(_negative(raw, base, terminal, sl, stats))
    if not exps:
        return {"experiences": [], "skip_reason": SKIP_FAILED_NO_CAUSE, "polarity": "negative", "stats": stats}
    return {"experiences": exps, "skip_reason": None, "polarity": "negative", "stats": stats}


def _pitfalls(raw: dict[str, Any], steps: list[dict[str, Any]], params: list[dict[str, Any]],
              sl: Slotter) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """(error records with their fix or None, deduplicated by signature; the identifiable terminal failure)."""
    concrete = {v: sl.defs[n]["type"] for v, n in sl.by_value.items()}
    out: dict[str, dict[str, Any]] = {}
    last_unfixed: dict[str, Any] | None = None
    for s in steps:
        if s["ok"]:
            continue
        i = s["i"]
        err = error_of(s["obs"], concrete)
        fix = None
        for t in steps[i + 1:]:
            kind = is_variant(s["key"], t["key"]) if t["ok"] else ""
            if not kind:
                continue
            a, b = shape(params[i]), shape(params[t["i"]])
            pa, pb = {x[0] for x in a}, {x[0] for x in b}
            da, db = dict(map(tuple, a)), dict(map(tuple, b))
            fix = {"kind": kind, "key": t["key"], "args": params[t["i"]], "added": sorted(pb - pa),
                   "removed": sorted(pa - pb),
                   "changed": sorted(p for p in pa & pb if da[p] != db[p]),
                   "same_shape": a == b, "_id": t["id"]}
            break
        sig = sha(raw.get("env"), "pitfall", s["key"], err["code"], err["class"],
                  fix and [fix["kind"], fix["key"], fix["added"], fix["removed"], fix["changed"]])
        rec = {"key": s["key"], "read": s["read"], "args": params[i], "error": err, "fix": fix, "signature": sig,
               "_id": s["id"], "_i": i}
        if fix is None:
            last_unfixed = rec
        out.setdefault(sig, rec)
    terminal = None
    if last_unfixed is not None and (not last_unfixed["read"] or last_unfixed["_i"] == len(steps) - 1):
        terminal = dict(last_unfixed)
        terminal["terminal"] = True
        terminal["signature"] = sha(raw.get("env"), "terminal", terminal["key"], terminal["error"]["code"],
                                    terminal["error"]["class"], shape(terminal["args"]))
    return list(out.values()), terminal


def _public_pitfall(p: dict[str, Any]) -> dict[str, Any]:
    fix = None
    if p["fix"] is not None:
        fix = {k: v for k, v in p["fix"].items() if not k.startswith("_")}
    return {"key": p["key"], "args": p["args"], "error": p["error"], "fix": fix, "signature": p["signature"],
            **({"terminal": True} if p.get("terminal") else {})}


def _slot_table(sl: Slotter, names: list[str], index_of: dict[int, int]) -> dict[str, Any]:
    out = {}
    for n in names:
        d = dict(sl.defs[n])
        src = d["from"]
        if isinstance(src, dict):
            d["from"] = {"step": index_of[src["step"]], "field": src["field"]} if src["step"] in index_of else "earlier"
        if "mentions" in d:
            d["mentions"] = [m for m in d["mentions"] if m in names] or None
            if d["mentions"] is None:
                del d["mentions"]
        out[n] = d
    return out


def _closure_names(sl: Slotter, names: list[str]) -> list[str]:
    out = list(names)
    for n in out:
        for m in sl.defs[n].get("mentions", []):
            if m not in out:
                out.append(m)
    return out


def _positive(raw: dict[str, Any], base: dict[str, Any], steps: list[dict[str, Any]], params: list[dict[str, Any]],
              sl: Slotter, pitfalls: list[dict[str, Any]], stats: dict[str, Any]) -> dict[str, Any]:
    writes = [s["i"] for s in steps if s["ok"] and not s["read"]]
    read_only = not writes
    needed = set(writes) if writes else {s["i"] for s in steps if s["ok"] and s["key"] not in DOC_KEYS}
    if not needed:
        needed = {s["i"] for s in steps if s["ok"]}
    frontier = list(needed)
    while frontier:  # backward value-flow closure
        i = frontier.pop()
        for n in _closure_names(sl, slots_in(params[i])):
            src = sl.defs[n]["from"]
            if isinstance(src, dict) and src["step"] not in needed:
                needed.add(src["step"])
                frontier.append(src["step"])
    yields: dict[int, list[str]] = {}
    for n, d in sl.defs.items():
        if isinstance(d["from"], dict):
            yields.setdefault(d["from"]["step"], []).append(n)
    used = set()
    for i in needed:
        used.update(_closure_names(sl, slots_in(params[i])))
    pat = []
    for i in sorted(needed):
        s = steps[i]
        pat.append({"key": s["key"], "role": "read" if s["read"] else "write", "args": params[i], "repeat": 1,
                    "returns": top_keys(s["obs"]), "yields": [n for n in yields.get(i, []) if n in used],
                    "_shape": shape(params[i]), "_ids": [s["id"]], "_src": [i]})
    pat = _collapse_steps(pat)
    truncated = max(0, len(pat) - MAX_PATTERN_STEPS)
    pat = pat[:MAX_PATTERN_STEPS]
    index_of = {src: n for n, p in enumerate(pat) for src in p["_src"]}
    names = [n for n in sl.defs if n in {x for p in pat for x in _closure_names(sl, slots_in(p["args"]))}]
    sig_seq = collapse_blocks([[p["key"], p["_shape"]] for p in pat if p["role"] == "write"] if not read_only
                              else list(dict.fromkeys(p["key"] for p in pat)))
    signature = sha(base["env"], "positive", "read_only" if read_only else "writes", sig_seq)
    noise = Counter(s["key"] for s in steps if s["i"] not in needed and s["ok"])
    services = list(dict.fromkeys(x for x in (service_of(p["key"]) for p in pat) if x))
    entities = list(dict.fromkeys(x for x in (entity_of(p["key"]) for p in pat) if x))
    concrete = {v: sl.defs[n]["type"] for v, n in sl.by_value.items()}
    keep = frozenset(x.lower() for x in services + entities)
    tids = [x for p in pat for x in p["_ids"]]
    return {**base, "polarity": "positive", "signature": signature, "read_only": read_only,
            "goal": abstract_goal(raw.get("instruction") or "", concrete, keep),
            "services": services, "entities": entities,
            "pattern": [{k: v for k, v in p.items() if not k.startswith("_")} for p in pat],
            "pattern_truncated": truncated,
            "slots": _slot_table(sl, names, index_of),
            "exploration": {"steps": sum(noise.values()), "keys": dict(sorted(noise.items())),
                            "failed_steps": stats["errors"]},
            "consequences": {"score": stats["score"], "success": bool((raw.get("feedback") or {}).get("success")),
                             "stopped": raw.get("stopped"), "writes": len(writes), "actions": stats["steps"]},
            "pitfalls": [_public_pitfall(p) for p in pitfalls][:8],
            "sources": [_source(raw, tids)], "support": 1}


def _negative(raw: dict[str, Any], base: dict[str, Any], p: dict[str, Any], sl: Slotter,
              stats: dict[str, Any]) -> dict[str, Any]:
    pub = _public_pitfall(p)
    pat = [{"key": p["key"], "role": "fails", "args": p["args"], "repeat": 1, "returns": [], "yields": []}]
    tids = [p["_id"]]
    if p["fix"] is not None:
        pat.append({"key": p["fix"]["key"], "role": "works", "args": p["fix"]["args"], "repeat": 1, "returns": [],
                    "yields": []})
        tids.append(p["fix"]["_id"])
    names = [n for n in sl.defs if n in {x for q in pat for x in _closure_names(sl, slots_in(q["args"]))}]
    services = list(dict.fromkeys(x for x in (service_of(q["key"]) for q in pat) if x))
    entities = list(dict.fromkeys(x for x in (entity_of(q["key"]) for q in pat) if x))
    concrete = {v: sl.defs[n]["type"] for v, n in sl.by_value.items()}
    return {**base, "polarity": "negative", "signature": p["signature"],
            "cause": "terminal_failure" if p.get("terminal") else "error_fix", "read_only": False,
            "goal": abstract_goal(raw.get("instruction") or "", concrete,
                                  frozenset(x.lower() for x in services + entities)),
            "services": services, "entities": entities, "pattern": pat, "pattern_truncated": 0,
            "slots": _slot_table(sl, names, {}),
            "exploration": {"steps": 0, "keys": {}, "failed_steps": stats["errors"]},
            "consequences": {"score": stats["score"], "success": False, "stopped": raw.get("stopped"),
                             "writes": stats["writes"], "actions": stats["steps"]},
            "pitfalls": [pub], "sources": [_source(raw, tids)], "support": 1}


def reusable_part(payload: dict[str, Any]) -> dict[str, Any]:
    """The payload without provenance: everything a later task may be shown (identifier-leak checks cover it)."""
    return {k: v for k, v in payload.items() if k not in ("sources", "enrichment_source")}
