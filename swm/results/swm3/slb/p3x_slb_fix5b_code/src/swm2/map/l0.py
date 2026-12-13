"""L0 of the software map: a deterministic, LLM-free digest of what the agent itself observed, per service.

New glue (round 3, Team MAP). It reuses, unchanged:

* ``swm2.envs.ab``: ``ab_action_key`` (the world model's action key ``<method>_<service>/<route>``),
  ``normalise_route``, ``split_url``, ``ab_is_read``;
* ``swm2.skills.discovery``: ``request_values``, ``backward_slice`` (with ``trace_origin`` behind it) and ``leaves``.
  The value origins of a request give the read -> write (and read -> read) dependency structure: "the value used at
  ``body.to`` of write W came from field ``results[].email`` of read R";
* ``swm2.skills.capture``: ``Trace`` / ``TraceStep`` (agent-visible material only);
* ``swm2.skills.ab.parse_mime``: a Gmail ``raw`` body is read as the MIME message it encodes.

What one service map holds (``payload`` of a ``swm2.map.service/1`` entry, see ``store.py``):

* ``routes``: every action key seen, with calls / ok / error counts, the episodes and evidence refs it came from;
  ``args``: the argument schema of SUCCESSFUL calls (field path -> types, string formats, how often present, so
  required-ness = present in every ok call); ``mime``: header names of a MIME body; ``response``: the shape of ok
  observations (top-level keys, keys of list items, identifier formats, pagination markers); ``errors``: masked error
  templates with how often they were later fixed;
* ``error_fix``: an error observation followed by a successful agent call on the same route (with the argument diff),
  or, failing that, by a successful call of the same method on another route within ``OTHER_ROUTE_WINDOW`` agent
  steps (``kind: "other_route"``), which counts only when that call is on the same API (``api_of``: the service, and
  on a host that serves several apps, such as ``www.googleapis.com`` for Drive and Calendar, the app) or when the error
  text names the follow-up's resource or one of its fields (``names_followup``);
* ``edges``: dependency edges (from route + observation field -> to route + request path), stored under the service
  where the value was USED;
* ``episodes``, ``scopes``, ``hosts``: provenance and where the service was seen.

Leakage rules (P2 brief, Team MAP): the builder reads only actions, arguments, success flags and observations of
the agent's own steps and the task instruction (only to classify where a value came from; no instruction text is
stored). It never reads the episode outcome, a grader, task files or simulator state. Values never enter the map:
argument and response VALUES are reduced to types, formats and identifier shapes (``id_shape``), error messages are
masked (``mask_error``), and an argument diff names fields only.

AutomationBench: only services whose hosts AB documents (``AB_SERVICES``) are mapped; a call to any other host (an
invented host such as ``*.example.com``) is left out and counted (``BuildStats.refused_hosts``).

Bounded maps and determinism: while folding, counters keep every key (up to ``HARD_KEYS`` per counter, beyond which
the smallest keys are kept); ``payloads()`` then bounds each map to its ``VIEW_CAPS`` entries by keeping the MOST
FREQUENT keys, ties broken by the smaller key (``top_keys``). Counts are sums, evidence lists keep the
``MAX_EVIDENCE`` smallest refs, so a build from the same traces gives byte-identical payloads in ANY order
(``test_rebuild_is_deterministic`` checks a reversed stream). A builder seeded with stored (bounded) payloads,
the incremental path, cannot recover counts of keys that were cut, so near a cap it can differ from a rebuild from
all traces. The order of steps WITHIN a trace does matter, as it should: an error -> fix pair and a dependency edge
follow the agent's step order.
"""
from __future__ import annotations

import base64
import binascii
import collections
import copy
import dataclasses
import hashlib
import json
import re
from typing import Any, Callable, Iterable, Mapping

from swm2.envs.ab import ab_action_key, ab_is_read, normalise_route, split_url
from swm2.skills.ab import parse_mime
from swm2.skills.capture import Trace, TraceStep
from swm2.skills.discovery import backward_slice, leaves, request_values

SCHEMA = "swm2.map.service/1"
TOOLS_SERVICE = "_tools"          # AB's api_search / base64_encode: not an application service, not mapped
MAX_EVIDENCE = 12                 # evidence refs kept per item (the smallest, so rebuilds are order-independent)
MAX_KEYS = 60                     # keys kept per counter in a payload (response keys, argument fields, ...)
HARD_KEYS = 2000                  # keys kept per counter WHILE folding (a safety bound; smallest keys beyond it)
MAX_DEPTH = 4                     # depth of argument / response paths
OTHER_ROUTE_WINDOW = 3            # agent steps after an error in which a same-method call on another route counts
DOC_KEYS = ("search_api",)        # documentation reads: never the source of a dependency edge
# Service labels (``swm2.envs.ab`` keying of the host) of every host named in AutomationBench's API documentation,
# automationbench/tools/api/schemas/*.jsonc: the material the agent's own ``api_search`` tool serves. 37 labels from
# 48 documents. A call to any other host is not mapped (``MapBuilder.for_ab``).
AB_SERVICES = frozenset({
    "airtable", "asana", "bamboohr", "basecampapi", "bufferapp", "calendly", "canva", "docusign", "facebook",
    "freshdesk", "gmail", "googleads", "googleapis", "helpcrunch", "helpscout", "hiverhq", "hubapi", "intercom",
    "intuit", "linkedin", "mailchimp", "monday", "notion", "openai", "pipefy", "recruitee", "salesforce", "sheets",
    "slack", "trello", "twilio", "twitter", "waveapps", "xero", "zendesk", "zoho", "zoom"})
# Hosts that serve several apps under one service label: the first route segment names the app
# (``www.googleapis.com``: ``drive/v3/...`` is Drive, ``calendar/v3/...`` is Calendar).
MULTI_APP_SERVICES = frozenset({"googleapis"})

_UUID = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
_HEX = re.compile(r"^[0-9a-fA-F]{12,}$")
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$")
_EMAIL_ANY = re.compile(r"[^@\s'\"<>(),;]+@[^@\s'\"<>(),;]+\.[A-Za-z]{2,}")
_DATETIME = re.compile(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_NUMSTR = re.compile(r"^-?\d+(\.\d+)?$")
_B64 = re.compile(r"^[A-Za-z0-9+/_-]+={0,2}$")
_ID_KEY = re.compile(r"(^id$|_id$|Id$|^gid$|^uuid$|^ts$|^key$|^name$)")
_PAGING_KEY = re.compile(r"(?i)^(next_?page_?token|next_?cursor|cursor|has_?more|paging|next|next_?records_?url|"
                         r"page_?token|page_?count|page_?number|page_?size|total_?records|total_?size|total|"
                         r"result_?size_?estimate|offset|done|response_metadata|more)$")
_ERRCODE_TOKEN = re.compile(r"^[A-Z][A-Z0-9_]{2,}:?$")
_API_WORD = re.compile(r"^[a-z]{1,8}$")


# ================================================================================================ value reduction
def _is_id_segment(seg: str) -> bool:
    """A URL path segment (or a dict key) that names a record, by AB's own route rule (``normalise_route``)."""
    return bool(seg) and bool(normalise_route(f"h.x/{seg}")[1])


def _key_is_id(k: str) -> bool:
    """A JSON key that names a record rather than a field (a dict keyed by ids): a UUID, an email, three or more
    digits, or a very long key. Field names with underscores (``first_name``) are not ids here, unlike URL segments."""
    return bool(_UUID.match(k) or _EMAIL.match(k) or sum(c.isdigit() for c in k) >= 3 or len(k) > 40)


def norm_key(k: Any) -> str:
    k = str(k)
    return "{id}" if _key_is_id(k) else k


def collapse(path: str) -> str:
    """``messages[3].id`` -> ``messages[].id``."""
    return re.sub(r"\[\d+\]", "[]", path)


def type_name(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, int):
        return "int"
    if isinstance(v, float):
        return "float"
    if isinstance(v, str):
        return "str"
    if isinstance(v, list):
        return "list"
    if isinstance(v, dict):
        return "obj"
    return type(v).__name__


def id_shape(s: str) -> str:
    """The format of an identifier, never its value: ``msg_fac_011`` -> ``msg_a_N`` (letters -> ``a``, digit runs ->
    ``N``; a short letter prefix before a separator is kept), a UUID -> ``uuid``, ``12345`` -> ``digits(5)``."""
    s = str(s).strip()
    if _UUID.match(s):
        return "uuid"
    if s.isdigit():
        return f"digits({len(s)})"
    if _HEX.match(s) and re.search(r"\d", s) and re.search(r"[a-fA-F]", s):
        return f"hex({len(s)})"
    if _EMAIL.match(s):
        return "email"
    m = re.match(r"^([A-Za-z]{1,4})([_\-:.])", s)
    prefix = m.group(0) if m else ""
    rest = s[len(prefix):]
    shape = re.sub(r"[A-Za-z]+", "a", rest)
    shape = re.sub(r"\d+", "N", shape)
    return (prefix + shape)[:24]


def _b64text(s: str) -> str | None:
    if len(s) < 16 or not _B64.match(s):
        return None
    pad = "=" * (-len(s) % 4)
    for fn in (base64.urlsafe_b64decode, base64.b64decode):
        try:
            return fn(s + pad).decode("utf-8")
        except (binascii.Error, ValueError, UnicodeDecodeError):
            continue
    return None


def decode_mime(v: Any) -> dict[str, Any] | None:
    """The MIME message a base64 ``raw`` value encodes (``swm2.skills.ab.parse_mime``), or None."""
    if not isinstance(v, str):
        return None
    txt = _b64text(v.strip())
    return parse_mime(txt) if txt else None


def value_format(v: Any) -> str | None:
    """A coarse, value-free format of a string: email, datetime, date, numeric-string, url, base64-mime, base64,
    json-string, id:<shape>; None for free text."""
    if not isinstance(v, str):
        return None
    s = v.strip()
    if not s:
        return "empty"
    if _EMAIL.match(s):
        return "email"
    if _DATETIME.match(s):
        return "datetime"
    if _DATE.match(s):
        return "date"
    if _NUMSTR.match(s):
        return "numeric-string"
    if s.startswith(("http://", "https://")):
        return "url"
    if len(s) >= 16 and _B64.match(s):
        if decode_mime(s) is not None:
            return "base64-mime"
        if _b64text(s) is not None:
            return "base64"
    if s[:1] in "{[":
        try:
            json.loads(s)
            return "json-string"
        except ValueError:
            pass
    if len(s) <= 64 and not re.search(r"\s", s) and re.search(r"[\d@!]", s):
        return "id:" + id_shape(s)
    return None  # free text, or a snake_case token (an enum word or a record name: not told apart)


def mask_error(text: str, limit: int = 140) -> str:
    """An error observation as a value-free template: the error code and message with emails, quoted values and
    identifier-like tokens replaced (``Spreadsheet with id '<value>' not found``)."""
    s = (text or "").strip()
    code = ""
    try:
        j = json.loads(s) if s[:1] in "{[" else None
    except ValueError:
        j = None
    if isinstance(j, dict):
        err = j.get("error", j.get("errors", j.get("message", j)))
        if isinstance(err, dict):
            code = str(err.get("code") or err.get("status") or "")
            msg = str(err.get("message") or err.get("error") or err.get("status") or json.dumps(err, sort_keys=True))
        elif isinstance(err, list) and err:
            e0 = err[0]
            msg = str(e0.get("message") or e0) if isinstance(e0, dict) else str(e0)
            code = str(e0.get("errorCode") or e0.get("code") or "") if isinstance(e0, dict) else ""
        else:
            msg = str(err)
        if not code and isinstance(j.get("code"), (int, str)):
            code = str(j.get("code"))
        if j.get("ok") is False and isinstance(j.get("error"), str):
            msg = str(j["error"])
    else:
        msg = s
    msg = _EMAIL_ANY.sub("<email>", msg)
    if re.fullmatch(r"[a-z]+(_[a-z]+)*", msg.strip()):       # a bare error code (Slack: "channel_not_found")
        return ((f"{code} " if code else "") + msg.strip())[:limit]

    def quoted(m: re.Match[str]) -> str:
        inner = m.group(2)
        keep = len(inner) <= 30 and re.fullmatch(r"[A-Za-z][A-Za-z .-]*", inner) is not None
        return f"{m.group(1)}{inner if keep else '<value>'}{m.group(1)}"
    msg = re.sub(r"(['\"])(.*?)\1", quoted, msg)
    out = []
    for tok in re.split(r"(\s+)", msg):
        core = tok.strip("()[]{},.;:")
        if not core or tok.isspace() or core in ("<email>", "<value>") or _ERRCODE_TOKEN.match(core):
            out.append(tok)
        elif re.search(r"[\d_@!]", core) or len(core) > 30:
            out.append(tok.replace(core, "<id>"))
        else:
            out.append(tok)
    msg = re.sub(r"\s+", " ", "".join(out)).strip()
    if code and code.isdigit() is False and not re.fullmatch(r"[A-Z_]+", code):
        code = ""
    return (f"{code} {msg}" if code else msg)[:limit]


_TOKEN = re.compile(r"[A-Za-z0-9_@!.+:-]+")


def value_like_tokens(text: str) -> list[str]:
    """Tokens of a text that look like record VALUES rather than API vocabulary: emails, UUIDs, hex ids, runs of 5+
    digits, and tokens joining a digit with ``_``, ``@`` or ``!`` (``msg_fac_011``, ``Sheet1!A1``). Used to check
    that rendered maps and L3 summaries carry no instance data (route text such as ``v61.0`` or ``{id}`` passes)."""
    out = []
    for m in _EMAIL_ANY.finditer(text or ""):
        out.append(m.group(0))
    for tok in _TOKEN.findall(text or ""):
        t = tok.strip(".:-").replace("base64", "")
        if not t or "@" in t:
            continue
        if _UUID.match(t) or (len(t) >= 12 and _HEX.match(t) and re.search(r"\d", t) and re.search(r"[a-fA-F]", t)):
            out.append(t)
        elif re.search(r"\d{5,}", t):
            out.append(t)
        elif re.search(r"\d", t) and re.search(r"[_!]", t):
            out.append(t)
    return list(dict.fromkeys(out))


# ================================================================================================ helpers
def _admit(d: dict[str, Any], k: str, cap: int = HARD_KEYS) -> bool:
    """The fold-time safety bound: a map keeps its ``cap`` SMALLEST keys (a new key larger than all kept ones is
    dropped, a smaller one evicts the largest). A key among the ``cap`` smallest of the whole input is admitted at its
    first occurrence and never evicted, so what is kept, and its counts, do not depend on the order of the input.
    The payload bound is ``top_keys`` (most frequent keys), applied by ``MapBuilder.payloads``."""
    if k in d:
        return True
    if len(d) < cap:
        return True
    top = max(d)
    if k > top:
        return False
    del d[top]
    return True


def _inc(d: dict[str, Any], k: str, n: int = 1) -> None:
    if _admit(d, k):
        d[k] = d.get(k, 0) + n


def _weight(v: Any) -> int:
    """How often a bounded map's entry was seen: a count; an entry's ``n``; for a map of counts, its largest count."""
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)):
        return int(v)
    if isinstance(v, Mapping):
        if isinstance(v.get("n"), (int, float)):
            return int(v["n"])
        return max((_weight(x) for x in v.values()), default=0)
    return 0


def top_keys(d: Mapping[str, Any], cap: int) -> dict[str, Any]:
    """``d`` bounded to ``cap`` entries: the most frequent (``_weight``), ties broken by the smaller key; key order
    sorted. Depends only on the contents of ``d``, not on the order they were added in."""
    if len(d) <= cap:
        return dict(d)
    keep = sorted(d, key=lambda k: (-_weight(d[k]), k))[:cap]
    return {k: d[k] for k in sorted(keep)}


# Payload bounds (applied by ``MapBuilder.payloads`` with ``top_keys``).
VIEW_CAPS = {"hosts": MAX_KEYS, "error_fix": 200, "edges": 300, "args": MAX_KEYS, "arg_types": 8, "arg_fmt": 6,
             "mime": MAX_KEYS, "path_literal": 4, "kinds": MAX_KEYS, "keys": MAX_KEYS, "items": 12, "item_keys": 30,
             "ids": 12, "id_shapes": 4, "paging": 8, "errors": 12}


def bound_payload(m: Mapping[str, Any]) -> dict[str, Any]:
    """A service map bounded to ``VIEW_CAPS`` (most frequent keys kept). Pure; the input is not changed."""
    c = VIEW_CAPS
    out = copy.deepcopy(dict(m))
    out["hosts"] = top_keys(out.get("hosts", {}), c["hosts"])
    out["error_fix"] = top_keys(out.get("error_fix", {}), c["error_fix"])
    out["edges"] = top_keys(out.get("edges", {}), c["edges"])
    for r in out.get("routes", {}).values():
        r["args"] = top_keys(r["args"], c["args"])
        for a in r["args"].values():
            a["types"] = top_keys(a["types"], c["arg_types"])
            a["fmt"] = top_keys(a["fmt"], c["arg_fmt"])
        r["mime"] = top_keys(r["mime"], c["mime"])
        if "path_literal_counts" in r:
            r["path_literal_counts"] = {i: top_keys(v, c["path_literal"])
                                        for i, v in r["path_literal_counts"].items()}
        resp = r["response"]
        resp["kinds"] = top_keys(resp["kinds"], c["kinds"])
        resp["keys"] = top_keys(resp["keys"], c["keys"])
        resp["items"] = {k: top_keys(v, c["item_keys"]) for k, v in top_keys(resp["items"], c["items"]).items()}
        resp["ids"] = {k: top_keys(v, c["id_shapes"]) for k, v in top_keys(resp["ids"], c["ids"]).items()}
        resp["paging"] = top_keys(resp["paging"], c["paging"])
        r["errors"] = top_keys(r["errors"], c["errors"])
    return out


def api_of(key: str, service: str) -> str:
    """The API a call belongs to: its service, refined by the first route segment on a host that serves several apps
    (``MULTI_APP_SERVICES``)."""
    if service not in MULTI_APP_SERVICES:
        return service
    route = key.split("/", 1)[1] if "/" in key else ""
    return f"{service}/{route.split('/', 1)[0]}"


_FOLLOWUP_WORD = re.compile(r"[A-Za-z][A-Za-z0-9_.]*")


def names_followup(error_text: str, key: str, wargs: Mapping[str, Any]) -> bool:
    """Does an error text name the follow-up call's resource (the last non-identifier segment of its route, e.g.
    ``events``, ``Leads``, ``chat.postMessage``) or one of its top-level argument fields? Whole words of at least 4
    characters, CASE-SENSITIVE, so a resource such as Salesforce's ``Account`` is not matched by the English word in
    "No gmail account is connected"."""
    words = {w.strip(".") for w in _FOLLOWUP_WORD.findall(str(error_text or ""))}
    route = key.split("/", 1)[1] if "/" in key else key
    segs = [x for x in re.split(r"[/:]", route) if x and x != "{id}" and not re.fullmatch(r"v\d+(\.\d+)*", x)]
    names = {segs[-1]} if segs else set()
    for part in ("params", "body"):
        v = wargs.get(part)
        if isinstance(v, Mapping):
            names |= {str(k) for k in v}
    return bool({n for n in names if len(n) >= 4} & words)


def _add_ev(lst: list[str], ref: str, cap: int = MAX_EVIDENCE) -> list[str]:
    if ref in lst:
        return lst
    out = sorted([*lst, ref])
    return out[:cap]


def _walk(x: Any, path: str = "", depth: int = 0) -> Iterable[tuple[str, Any]]:
    """Leaves of a JSON value with list indices collapsed (``a[].b``) and record-id keys replaced by ``{id}``; a
    container at the depth limit is a leaf."""
    if depth >= MAX_DEPTH and isinstance(x, (dict, list)):
        yield path, x
        return
    if isinstance(x, dict):
        if not x:
            yield path, x
        for k, v in x.items():
            yield from _walk(v, f"{path}.{norm_key(k)}" if path else norm_key(k), depth + 1)
    elif isinstance(x, list):
        if not x:
            yield path, x
        for v in x[:20]:
            yield from _walk(v, f"{path}[]", depth + 1)
    else:
        yield path, x


def _sig(x: Any) -> str:
    """A stable item key (letters only, so it never looks like a record value)."""
    h = hashlib.sha1(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()[:16]
    return h.translate(str.maketrans("0123456789", "ghijklmnop"))


def _weak_value(v: Any) -> bool:
    """A value too common to carry a dependency: a number (or numeric string) of fewer than 5 digits (page sizes,
    counts, small table cells match by coincidence)."""
    if isinstance(v, bool):
        return True
    if isinstance(v, (int, float)):
        return len(str(abs(int(v)))) < 5
    return isinstance(v, str) and bool(_NUMSTR.match(v.strip())) and len(v.strip().lstrip("-")) < 5


def _obs_json(obs: str) -> Any:
    s = (obs or "").strip()
    if s[:1] in "{[":
        try:
            return json.loads(s)
        except ValueError:
            return None
    return None


def is_error(ok: bool, obs: str) -> bool:
    """An error observation: the environment's failure flag, or a JSON error object (``{"error": ...}`` with few
    keys, or Slack-style ``{"ok": false, ...}``)."""
    if not ok:
        return True
    j = _obs_json(obs)
    if isinstance(j, dict):
        if j.get("ok") is False:
            return True
        if "error" in j and len(j) <= 3 and j.get("error"):
            return True
    return False


def _agent(st: TraceStep) -> bool:
    return not str(st.source).startswith(("probe", "skill:"))


def _wargs_flat(wargs: Mapping[str, Any]) -> dict[str, list[Any]]:
    """Argument leaves for a diff: path -> values; a base64 MIME value adds one leaf per header (``#mime.<h>``)."""
    out: dict[str, list[Any]] = collections.defaultdict(list)
    for k, v in wargs.items():
        if k in ("service", "method"):
            continue
        for p, x in _walk(v, k):
            out[p].append(x)
            if p.endswith(".raw") or p == "raw":
                mime = decode_mime(x)
                if mime is not None:
                    for h in _mime_headers(mime):
                        out[f"{p}#mime.{h}"].append(_mime_value(mime, h))
    return dict(out)


def _mime_headers(mime: Mapping[str, Any]) -> list[str]:
    hs = [h for h in ("to", "cc", "bcc", "subject") if mime.get(h)]
    hs += [h for h in sorted((mime.get("headers") or {})) if h]
    if str(mime.get("body") or "").strip():
        hs.append("body")
    return hs


def _mime_value(mime: Mapping[str, Any], h: str) -> Any:
    if h in mime:
        return mime[h]
    return (mime.get("headers") or {}).get(h)


def arg_diff(failed: Mapping[str, Any], fixed: Mapping[str, Any]) -> dict[str, Any]:
    """Field-level difference between a failing call's arguments and the call that then succeeded: added,
    removed and changed field paths (``path:type->type`` when the type changed). Names only, never values."""
    fa, fb = _wargs_flat(failed), _wargs_flat(fixed)
    added = sorted(set(fb) - set(fa))
    removed = sorted(set(fa) - set(fb))
    changed = []
    for p in sorted(set(fa) & set(fb)):
        if json.dumps(fa[p], sort_keys=True, default=str) != json.dumps(fb[p], sort_keys=True, default=str):
            ta = "|".join(sorted({type_name(x) for x in fa[p]}))
            tb = "|".join(sorted({type_name(x) for x in fb[p]}))
            changed.append(p if ta == tb else f"{p}:{ta}->{tb}")
    out = {"added": added[:8], "removed": removed[:8], "changed": changed[:8]}
    if not (added or removed or changed):
        out["same_args"] = True
    return out


def locate(obs: str, value: Any) -> str:
    """The field of an observation that holds ``value`` (collapsed path), ``<path>~`` when a field contains it, or
    ``(text)`` for a non-JSON observation."""
    j = _obs_json(obs)
    if j is None:
        return "(text)"
    contains = None
    for p, v in leaves(j):
        if v == value and type(v) is type(value):
            return _norm_path(p) or "(root)"
        if isinstance(v, (int, float)) and not isinstance(v, bool) and str(v) == str(value):
            return _norm_path(p) or "(root)"
        if isinstance(value, (int, float)) and isinstance(v, str) and v == str(value):
            return _norm_path(p) or "(root)"
        if contains is None and isinstance(value, str) and isinstance(v, str) and len(value) >= 6 and value in v:
            contains = _norm_path(p) + "~"
    return contains or "(text)"


def _norm_path(p: str) -> str:
    parts = []
    for tok in re.findall(r"[^.\[\]]+|\[\d+\]", p):
        parts.append("[]" if tok.startswith("[") else ("." if parts else "") + norm_key(tok))
    return "".join(parts)


# ================================================================================================ keyers
Keyer = Callable[[str, dict[str, Any]], "tuple[str, dict[str, Any]]"]


def ab_service_of(key: str, wargs: Mapping[str, Any]) -> str:
    return str(wargs.get("service") or TOOLS_SERVICE)


def generic_service_of(env: str) -> Callable[[str, Mapping[str, Any]], str]:
    def f(key: str, wargs: Mapping[str, Any]) -> str:
        return str(wargs.get("service") or env or "env")
    return f


def request_for(action: str, args: Mapping[str, Any], wargs: Mapping[str, Any]) -> tuple[dict[str, Any], set[int] | None]:
    """The request as ``discovery.request_values`` reads it, and the URL positions that are record ids. A base64
    MIME body is read as the message it encodes (``raw(mime)``: to, cc, bcc, subject) next to the raw string."""
    if action != "api_fetch":
        return {"args": copy.deepcopy(dict(args or {}))}, None
    host, segs = split_url(str((args or {}).get("url", "")))
    url = "/".join([host, *segs])
    tmpl = {i + 1 for i, s in enumerate(segs) if _is_id_segment(s)}
    req: dict[str, Any] = {"url": url}
    for k in ("params", "body"):
        v = wargs.get(k)
        if v not in (None, "", {}, []):
            req[k] = _with_mime(copy.deepcopy(v))
    return req, tmpl


def _with_mime(x: Any) -> Any:
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            out[k] = _with_mime(v)
            if k == "raw":
                mime = decode_mime(v)
                if mime is not None:
                    out["raw(mime)"] = {h: mime.get(h) for h in ("to", "cc", "bcc", "subject") if mime.get(h)}
        return out
    if isinstance(x, list):
        return [_with_mime(v) for v in x]
    return x


def _display_at(path: str, req: Mapping[str, Any], tmpl: set[int] | None) -> str:
    m = re.fullmatch(r"url\[(\d+)\]", path)
    if m and tmpl:
        pos = sorted(tmpl)
        i = int(m.group(1))
        return f"path.p{pos.index(i)}" if i in pos else path
    return _norm_path(path)


# ================================================================================================ builder
@dataclasses.dataclass
class BuildStats:
    traces: int = 0
    skipped_duplicate: int = 0
    steps: int = 0
    mapped_steps: int = 0
    refused_hosts: dict[str, int] = dataclasses.field(default_factory=dict)   # service label -> calls left out


class MapBuilder:
    """Builds per-service map payloads from traces (L0; no LLM; see the module docstring).

    ``keyer``: (action, args) -> (key, world-model args), default AB's ``ab_action_key``; ``is_read``: the key's
    read/write rule; ``service_of``: (key, wargs) -> service; ``skip_services``: services never mapped (AB's
    documentation / encoding tools); ``guard``: called with every trace's instance ref before anything is read
    (AB: refuses a reserved task, ``for_ab``); ``known_services``: if given, a call on any other service is left out
    (counted in ``stats.refused_hosts``; AB: ``AB_SERVICES``)."""

    def __init__(self, env: str, *, keyer: Keyer = ab_action_key, is_read: Callable[[str], bool] = ab_is_read,
                 service_of: Callable[[str, Mapping[str, Any]], str] = ab_service_of,
                 skip_services: Iterable[str] = (TOOLS_SERVICE,), guard: Callable[[str], None] | None = None,
                 maps: Mapping[str, dict[str, Any]] | None = None,
                 known_services: Iterable[str] | None = None) -> None:
        self.env = env
        self.keyer = keyer
        self.is_read = is_read
        self.service_of = service_of
        self.skip = set(skip_services)
        self.guard = guard
        self.known = frozenset(known_services) if known_services is not None else None
        self.maps: dict[str, dict[str, Any]] = {s: copy.deepcopy(m) for s, m in (maps or {}).items()}
        self.stats = BuildStats()

    @classmethod
    def for_ab(cls, *, maps: Mapping[str, dict[str, Any]] | None = None) -> "MapBuilder":
        """AutomationBench: AB action keys, AB read rule, development tasks only (``ReservedTaskError``)."""
        def guard(ref: str) -> None:
            from swm2.envs.ab import ReservedTaskError, is_dev  # noqa: PLC0415
            if not is_dev(ref):
                raise ReservedTaskError("the map is built from development tasks only")
        return cls("automationbench", guard=guard, maps=maps, known_services=AB_SERVICES)

    # ------------------------------------------------------------------------------------------ public
    def refused(self, svc: str) -> bool:
        """A service outside ``known_services`` (never mapped, never an edge source)."""
        return self.known is not None and svc not in self.skip and svc not in self.known

    def _out(self, svc: str) -> bool:
        return svc in self.skip or self.refused(svc)

    def seen(self, trace_id: str) -> bool:
        return any(trace_id in m.get("episodes", []) for m in self.maps.values())

    def observe(self, trace: Trace, *, scope: str = "", ref: str | None = None) -> set[str]:
        """Fold one trace into the map. Idempotent per ``trace.trace_id``. Returns the services it changed."""
        if self.guard is not None:
            self.guard(ref or trace.instance_ref)
        if self.seen(trace.trace_id):
            self.stats.skipped_duplicate += 1
            return set()
        self.stats.traces += 1
        tid = trace.trace_id
        steps = trace.steps
        keyed = []
        for st in steps:
            key, wargs = self.keyer(st.action, dict(st.args or {}))
            keyed.append((key, wargs, self.service_of(key, wargs)))
        self.stats.steps += len(steps)
        touched: set[str] = set()
        # -------------------------------------------------------------------- routes, args, responses, errors
        for st, (key, wargs, svc) in zip(steps, keyed):
            if self.refused(svc):
                self.stats.refused_hosts[svc] = self.stats.refused_hosts.get(svc, 0) + 1
                continue
            if svc in self.skip:
                continue
            self.stats.mapped_steps += 1
            sm = self._service(svc)
            touched.add(svc)
            ref_ = f"trace:{tid}#{st.i}"
            if st.action == "api_fetch":
                host = split_url(str((st.args or {}).get("url", "")))[0].lower()
                if host:
                    _inc(sm["hosts"], host)
            r = self._route(sm, key, wargs)
            r["calls"] += 1
            r["evidence"] = _add_ev(r["evidence"], ref_)
            if is_error(st.ok, st.obs):
                r["err"] += 1
                tmpl = mask_error(st.obs)
                e = r["errors"].setdefault(tmpl, {"n": 0, "fixed": 0, "evidence": []}) \
                    if _admit(r["errors"], tmpl) else None
                if e is not None:
                    e["n"] += 1
                    e["evidence"] = _add_ev(e["evidence"], ref_)
            else:
                r["ok"] += 1
                self._args(r, wargs)
                self._response(r, st.obs)
        for svc in touched:
            sm = self.maps[svc]
            sm["episodes"] = sorted({*sm["episodes"], tid})
            sm["n_episodes"] = len(sm["episodes"])
            if scope:
                sm["scopes"][scope] = sm["scopes"].get(scope, 0) + 1
            sm["n_calls"] = sum(r["calls"] for r in sm["routes"].values())
        for svc in touched:  # one episode count per route per trace
            for key in {k for (k, _, s) in keyed if s == svc}:
                self.maps[svc]["routes"][key]["episodes"] += 1
        # -------------------------------------------------------------------- error -> fix, dependency edges
        touched |= self._error_fix(trace, keyed)
        touched |= self._edges(trace, keyed)
        return touched

    def payloads(self) -> dict[str, dict[str, Any]]:
        """service -> payload, bounded (``bound_payload``: most frequent keys) and canonical (JSON round-tripped,
        keys sorted on serialisation)."""
        return {s: json.loads(json.dumps(bound_payload(m), sort_keys=True)) for s, m in sorted(self.maps.items())}

    # ------------------------------------------------------------------------------------------ parts
    def _service(self, svc: str) -> dict[str, Any]:
        if svc not in self.maps:
            self.maps[svc] = {"schema": SCHEMA, "env": self.env, "service": svc, "hosts": {}, "n_calls": 0,
                              "n_episodes": 0, "episodes": [], "scopes": {}, "routes": {}, "error_fix": {},
                              "edges": {}}
        return self.maps[svc]

    def _route(self, sm: dict[str, Any], key: str, wargs: Mapping[str, Any]) -> dict[str, Any]:
        if key not in sm["routes"]:
            method = str(wargs.get("method") or "")
            route = key.split("_", 1)[1] if method and key.startswith(method + "_") else key
            sm["routes"][key] = {"method": method.upper() or "CALL", "route": route, "read": bool(self.is_read(key)),
                                 "calls": 0, "ok": 0, "err": 0, "episodes": 0, "evidence": [], "args": {},
                                 "mime": {}, "response": {"n": 0, "unparsed": 0, "kinds": {}, "keys": {},
                                                          "items": {}, "ids": {}, "paging": {}},
                                 "errors": {}}
        return sm["routes"][key]

    def _args(self, r: dict[str, Any], wargs: Mapping[str, Any]) -> None:
        seen: dict[str, tuple[set[str], set[str]]] = {}
        for k, v in wargs.items():
            if k in ("service", "method"):
                continue
            for p, x in _walk(v, k):
                ts, fs = seen.setdefault(p, (set(), set()))
                ts.add(type_name(x))
                f = value_format(x)
                if f:
                    fs.add(f)
                if p.endswith("raw"):
                    mime = decode_mime(x)
                    if mime is not None:
                        for h in _mime_headers(mime):
                            _inc(r["mime"], h)
        for i, v in sorted((wargs.get("path") or {}).items()):
            # an id slot that always holds the same short API word ("me") is vocabulary, not a record id
            word = v if isinstance(v, str) and _API_WORD.match(v) else None
            lits = r.setdefault("path_literal_counts", {}).setdefault(i, {})
            _inc(lits, word or "<value>")
            r["path_literals"] = {k: next(iter(c)) for k, c in sorted(r["path_literal_counts"].items())
                                  if len(c) == 1 and next(iter(c)) != "<value>" and sum(c.values()) >= 2}
        for p, (ts, fs) in seen.items():
            if not _admit(r["args"], p):
                continue
            a = r["args"].setdefault(p, {"n": 0, "types": {}, "fmt": {}})
            a["n"] += 1
            for t in ts:
                _inc(a["types"], t)
            for f in fs:
                _inc(a["fmt"], f)

    def _response(self, r: dict[str, Any], obs: str) -> None:
        resp = r["response"]
        j = _obs_json(obs)
        if j is None:
            resp["unparsed"] += 1
            _inc(resp["kinds"], "text")
            return
        resp["n"] += 1
        _inc(resp["kinds"], type_name(j))
        top = j if isinstance(j, dict) else None
        if isinstance(j, list):
            _inc(resp["keys"], "[]")
            if j and isinstance(j[0], dict):
                items = resp["items"].setdefault("[]", {})
                for k in {norm_key(k) for it in j[:3] if isinstance(it, dict) for k in it}:
                    _inc(items, k)
        if top is not None:
            for k in {norm_key(k) for k in top}:
                _inc(resp["keys"], k)
            for k, v in top.items():
                if isinstance(v, list) and v and isinstance(v[0], dict):
                    if not _admit(resp["items"], norm_key(k)):
                        continue
                    items = resp["items"].setdefault(norm_key(k), {})
                    for kk in {norm_key(kk) for it in v[:3] if isinstance(it, dict) for kk in it}:
                        _inc(items, kk)
        ids: dict[str, set[str]] = {}
        paging: set[str] = set()
        for p, v in _walk(j):
            last = re.split(r"[.\[\]]+", p.strip(".[]"))[-1] if p else ""
            depth = p.count(".") + p.count("[]")
            if isinstance(v, str) and last and _ID_KEY.search(last) and depth <= 3 and v.strip():
                if last != "name" or value_format(v) not in (None, "empty"):
                    ids.setdefault(p, set()).add(id_shape(v))
            if last and _PAGING_KEY.match(last) and depth <= 2:
                paging.add(p)
        for p, shapes in ids.items():
            if not _admit(resp["ids"], p):
                continue
            d = resp["ids"].setdefault(p, {})
            for s in shapes:
                _inc(d, s)
        for p in paging:
            _inc(resp["paging"], p)

    def _error_fix(self, trace: Trace, keyed: list[tuple[str, dict[str, Any], str]]) -> set[str]:
        touched: set[str] = set()
        tid = trace.trace_id
        agent = [n for n, st in enumerate(trace.steps) if _agent(st) and not self._out(keyed[n][2])]
        pending: dict[str, dict[str, int]] = {}      # key -> error template -> position of its LAST failing call
        done: set[tuple[str, str]] = set()           # (key, template) pairs resolved in this trace
        for j, n in enumerate(agent):
            st = trace.steps[n]
            key, wargs, svc = keyed[n]
            if is_error(st.ok, st.obs):
                pending.setdefault(key, {})[mask_error(st.obs)] = n
                continue
            for tmpl, fpos in sorted(pending.pop(key, {}).items()):
                self._add_fix(svc, key, tmpl, "same_route", arg_diff(keyed[fpos][1], wargs), None,
                              [f"trace:{tid}#{trace.steps[fpos].i}", f"trace:{tid}#{st.i}"])
                done.add((key, tmpl))
                touched.add(svc)
        # errors never fixed on their own route: a same-method success on another route soon after, on the same API
        # or named by the error text (otherwise the agent just moved on: not a fix)
        for key, by in pending.items():
            for tmpl, fpos in sorted(by.items()):
                svc = keyed[fpos][2]
                meth = str(keyed[fpos][1].get("method") or "")
                api = api_of(key, svc)
                j0 = agent.index(fpos)
                for n in agent[j0 + 1:j0 + 1 + OTHER_ROUTE_WINDOW]:
                    k2, w2, s2 = keyed[n]
                    if k2 == key or str(w2.get("method") or "") != meth \
                            or is_error(trace.steps[n].ok, trace.steps[n].obs):
                        continue
                    if api_of(k2, s2) == api or names_followup(trace.steps[fpos].obs, k2, w2):
                        self._add_fix(svc, key, tmpl, "other_route", None, k2,
                                      [f"trace:{tid}#{trace.steps[fpos].i}", f"trace:{tid}#{trace.steps[n].i}"])
                        done.add((key, tmpl))
                        touched.add(svc)
                        break
        for key, tmpl in done:
            svc = next(s for (k, _, s) in keyed if k == key)
            e = self.maps[svc]["routes"][key]["errors"].get(tmpl)
            if e is not None:
                e["fixed"] += 1
        return touched

    def _add_fix(self, svc: str, key: str, tmpl: str, kind: str, diff: dict[str, Any] | None, then: str | None,
                 ev: list[str]) -> None:
        sm = self._service(svc)
        sig = _sig([key, tmpl, kind, diff, then])
        fx = sm["error_fix"].get(sig)
        if fx is None:
            if not _admit(sm["error_fix"], sig):
                return
            fx = sm["error_fix"][sig] = {"route": key, "error": tmpl, "kind": kind, "n": 0, "evidence": []}
            if diff is not None:
                fx["fix"] = diff
            if then is not None:
                fx["then"] = then
        fx["n"] += 1
        for r in ev:
            fx["evidence"] = _add_ev(fx["evidence"], r)

    def _edges(self, trace: Trace, keyed: list[tuple[str, dict[str, Any], str]]) -> set[str]:
        touched: set[str] = set()
        tid = trace.trace_id
        pos_of = {st.i: n for n, st in enumerate(trace.steps)}
        seen_sig: set[str] = set()
        for n, st in enumerate(trace.steps):
            key, wargs, svc = keyed[n]
            if self._out(svc) or not _agent(st) or is_error(st.ok, st.obs):
                continue
            req, tmpl = request_for(st.action, st.args, wargs)
            vals = request_values(req, tmpl)
            if not vals:
                continue
            _, origins = backward_slice(trace, n, vals, depth=1)
            for o in origins:
                if o.origin != "observation" or o.step is None or o.step not in pos_of:
                    continue
                src = trace.steps[pos_of[o.step]]
                skey, _, ssvc = keyed[pos_of[o.step]]
                if skey in DOC_KEYS or self.refused(ssvc) or not _agent(src) or _weak_value(o.value):
                    continue
                field = locate(src.obs, o.value)
                at = _display_at(o.path, req, tmpl)
                kind = f"{'read' if self.is_read(skey) else 'write'}->{'read' if self.is_read(key) else 'write'}"
                sig = _sig([skey, field, key, at])
                sm = self._service(svc)
                e = sm["edges"].get(sig)
                if e is None:
                    if not _admit(sm["edges"], sig):
                        continue
                    e = sm["edges"][sig] = {"from": skey, "from_service": ssvc, "field": field, "to": key,
                                            "at": at, "kind": kind, "n": 0, "episodes": 0, "evidence": []}
                e["n"] += 1
                if sig not in seen_sig:
                    e["episodes"] += 1
                    seen_sig.add(sig)
                e["evidence"] = _add_ev(e["evidence"], f"trace:{tid}#{src.i}>{st.i}")
                touched.add(svc)
        return touched


# ================================================================================================ summaries
def map_size(maps: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Counts over service maps (for reports)."""
    routes = [r for m in maps.values() for r in m["routes"].values()]
    return {"services": len(maps),
            "routes": len(routes),
            "write_routes": sum(1 for r in routes if not r["read"]),
            "read_routes": sum(1 for r in routes if r["read"]),
            "calls": sum(r["calls"] for r in routes),
            "arg_fields": sum(len(r["args"]) for r in routes),
            "response_keys": sum(len(r["response"]["keys"]) for r in routes),
            "id_formats": sum(len(r["response"]["ids"]) for r in routes),
            "paging_markers": sum(len(r["response"]["paging"]) for r in routes),
            "error_templates": sum(len(r["errors"]) for r in routes),
            "error_fix": sum(len(m["error_fix"]) for m in maps.values()),
            "error_fix_same_route": sum(1 for m in maps.values() for f in m["error_fix"].values()
                                        if f["kind"] == "same_route"),
            "edges": sum(len(m["edges"]) for m in maps.values()),
            "edges_read_write": sum(1 for m in maps.values() for e in m["edges"].values()
                                    if e["kind"] == "read->write"),
            "edges_cross_service": sum(1 for m in maps.values() for e in m["edges"].values()
                                       if e["from_service"] != m["service"]),
            "payload_bytes": sum(len(json.dumps(m, sort_keys=True)) for m in maps.values())}


__all__ = ["SCHEMA", "TOOLS_SERVICE", "AB_SERVICES", "VIEW_CAPS", "MapBuilder", "api_of", "bound_payload",
           "names_followup", "top_keys", "BuildStats", "ab_service_of", "generic_service_of", "arg_diff",
           "collapse", "decode_mime", "id_shape", "is_error", "locate", "map_size", "mask_error", "request_for",
           "type_name", "value_format", "value_like_tokens"]
