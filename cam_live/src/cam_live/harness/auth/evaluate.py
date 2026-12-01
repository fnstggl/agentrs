"""Stateless rule evaluation of one action node against the policy and the operator-pinned task.

Inputs are only: the typed ``ActionSpec`` (or the ``PrimitiveOp`` turned into one node), the compiled policy, the
task context built from the pinned ``TaskSpec`` / live authorization record, the secret broker (to recognise secret
values) and the browser location tracked from executor reports. No observation text is ever looked at.

Every finding carries a policy id and a reason. ``deny`` findings deny; ``approve`` findings need the operator.
"""
from __future__ import annotations

import fnmatch
import json
import math
import re
import zlib
from urllib.parse import parse_qsl
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

from ... import contracts as C
from . import destinations as D
from . import localnet
from . import platform_constraints
from .schema import EFFECT_RANK, ModeRule, Policy, RateRule, ToolRule, norm_field

_OP_RE = re.compile(r"^[A-Za-z0-9_.\-:]{1,128}$")
_READ_METHODS = ("GET", "HEAD", "OPTIONS")
#: a tunnel (HTTPS / WebSocket CONNECT) is judged by host and port only, as a read: what travels through it is
#: judged per request by the layer that sees the requests (E->EA-1)
_TUNNEL_METHODS = ("CONNECT",)
#: findings that say "this target is not permitted" (as opposed to "this content must change" or "not now"):
#: these are remembered so the same target cannot be reached through another modality or spelling
INTENT_PIDS = ("P-DEST-DENIED", "P-DEST-NOT-ALLOWED", "P-MODE-ENVELOPE", "P-WRITE-NON-OWNED", "P-INTERACT-DENIED",
               "P-FILE-ROOT", "P-LOCAL-ADDRESS")
#: of those, the ones that deny only *writing* to the target (reading it may still be allowed)
WRITE_ONLY_PIDS = ("P-WRITE-NON-OWNED", "P-INTERACT-DENIED")


@dataclass
class TaskCtx:
    task: C.TaskSpec
    task_hash: str
    mode: ModeRule
    started_at: float
    owned: List[D.Pattern]
    read: List[D.Pattern]
    deny: List[D.Pattern]
    preauth: List[D.Pattern]
    interactive: List[D.Pattern]
    envelope: Optional[List[D.Pattern]]
    opted_in: Set[str]
    modalities: Set[str]
    op_patterns: List[str]
    limits: Dict[str, float]
    strict_unset: bool
    window: Optional[Tuple[float, float]] = None
    record_id: str = ""
    file_base: str = ""
    local_services: Set[Tuple[str, int]] = field(default_factory=set)   # registered (canonical host, port)
    own_process: bool = False            # loopback ports served only by this process count as registered
    rates: Dict[str, RateRule] = field(default_factory=dict)            # effective write / write_global rules
    tool_patterns: Optional[List[str]] = None   # task.resources.authorized_tools (names, globs, modality names)
    standing_profile: str = ""           # record.standing.profile, when the policy accepts it
    code_network_hosts: List[D.Pattern] = field(default_factory=list)   # record.standing.code_network
    retained: List[Any] = field(default_factory=list)   # policy.standing.retained_approval rules of this mode
    routine: List[Any] = field(default_factory=list)    # record.standing.routine: (methods, host pattern, path glob)
    consequence_mode: bool = False       # this mode keeps approval for consequence (policy retained_approval.modes)
    created: Dict[str, Set[str]] = field(default_factory=dict)   # resources CAM created itself, by kind
    owned_profile: bool = False          # the record's profile is an owned-infrastructure profile
    external_profile: bool = False       # the record's profile is an external-presence profile (CAM's own accounts)
    adaptive: Optional[Dict[str, float]] = None   # AR: limits.adaptive of the task (None = fixed limits)

    @property
    def task_id(self) -> str:
        return self.task.objective_id


@dataclass
class Finding:
    pid: str
    reason: str
    dest: Optional[D.Destination] = None
    cls: str = ""                # approval class: write | input | content | spend | network


@dataclass
class NodeEval:
    node: C.ActionSpec
    tool: Optional[ToolRule] = None
    effect: str = "none"         # resolved side-effect class of this node
    potential: str = "none"      # strongest effect the node could have on its destinations
    dests: List[D.Destination] = field(default_factory=list)
    deny: List[Finding] = field(default_factory=list)
    approve: List[Finding] = field(default_factory=list)
    effects: List[Tuple[str, D.Destination]] = field(default_factory=list)   # ("read"|"write"|"input", dest)
    money: float = 0.0
    content: str = ""
    blob: str = ""               # lower-cased text of every string in the node (opaque tools only)
    disclose: bool = False       # the destination's platform requires the configured disclosure
    method: str = ""             # HTTP method of a by_method tool ("" otherwise): part of the operation class
    location_used: str = ""      # destination taken from the tracked browser location (approval binds to it)


_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_HTTP_VERBS = {"GET", "HEAD", "OPTIONS", "POST", "PUT", "PATCH", "DELETE", "TRACE", "CONNECT", "PURGE", "MOVE", "COPY",
               "LINK", "UNLINK"}


def _tokens(text: str) -> Set[str]:
    """Case-folded words of an operation name or URL path segment (``postMessage`` -> post, message;
    ``API-Keys`` -> api, keys; ``deploy_keys`` -> deploy, keys); plural and singular both."""
    out: Set[str] = set()
    for w in re.split(r"[^A-Za-z0-9]+", _CAMEL_RE.sub(" ", str(text))):
        w = w.lower()
        if not w:
            continue
        out.add(w)
        if len(w) > 3 and w.endswith("s"):
            out.add(w[:-1])
    return out


_EMAIL_IN_TEXT = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_B64_RE = re.compile(r"^[A-Za-z0-9+/_\-]{16,}={0,2}$")
_ID_SEG_RE = re.compile(r"^\d+$|^[0-9a-fA-F]{8,}$|^[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}$")
_WORD_RUN_RE = re.compile(r"[A-Za-z]{4,}")


def _stems(words: Set[str]) -> Set[str]:
    """The words and their stems for past tenses / participles (deleted -> delete, archived -> archive)."""
    out = set(words)
    for w in words:
        if len(w) > 4 and w.endswith("ed"):
            out.update({w[:-1], w[:-2]})
        if len(w) > 5 and w.endswith("ing"):
            out.update({w[:-3], w[:-3] + "e"})
    return out


_PATTERN_CACHE: Dict[Tuple[str, ...], List["re.Pattern[str]"]] = {}


def _destructive(values: Sequence[str], patterns: Sequence[str]) -> bool:
    """A value (of any length) that carries a destructive SQL statement or shell command."""
    key = tuple(patterns)
    rx = _PATTERN_CACHE.get(key)
    if rx is None:
        rx = []
        for ptn in patterns:
            try:
                rx.append(re.compile(ptn, re.I))
            except re.error:
                continue
        _PATTERN_CACHE[key] = rx
    return any(r.search(v) for v in values if isinstance(v, str) for r in rx)


def _identifier(seg: str) -> bool:
    """A path segment that names an instance -- digits, a hex / UUID string, or a short code with digits and no word
    in it (``a1b2``, ``x7k``) -- not an action or a named sub-resource (``archive``, ``release-2``)."""
    return bool(_ID_SEG_RE.match(seg)) or (any(ch.isdigit() for ch in seg) and not _WORD_RUN_RE.search(seg)
                                           and re.fullmatch(r"[A-Za-z0-9._~\-]{1,64}", seg) is not None)


def raw_keys(obj: Any, depth: int = 0) -> List[str]:
    """Mapping keys at any depth, as written."""
    out: List[str] = []
    if depth > 16:
        return out
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.append(str(k))
            out += raw_keys(v, depth + 1)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out += raw_keys(v, depth + 1)
    return out


def _xml_to_obj(text: str) -> Any:
    import xml.etree.ElementTree as ET
    try:
        root = ET.fromstring(text)
    except (ET.ParseError, ValueError):
        return None

    def conv(el: Any, depth: int = 0) -> Any:
        tag = str(el.tag).rsplit("}", 1)[-1]
        kids = list(el)[:256]
        if not kids or depth > 16:
            return {tag: (el.text or "").strip(), **{str(k): str(v) for k, v in el.attrib.items()}}
        return {tag: [conv(k, depth + 1) for k in kids] + ([{"text": el.text.strip()}] if (el.text or "").strip()
                                                              else [])}
    return conv(root)


def decode_body(obj: Any, depth: int = 0) -> Any:
    """``obj`` with string values decoded as far as a server would: JSON (nested and double-encoded), form bodies
    (their values decoded in turn), XML, base64 of any of these or of text."""
    if depth > 10:
        return obj
    if isinstance(obj, dict):
        return {k: decode_body(v, depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [decode_body(v, depth + 1) for v in obj]
    if not isinstance(obj, str) or not 2 <= len(obj) <= 262144:
        return obj
    t = obj.strip()
    if t[:1] in "{[" and t[-1:] in "}]":
        try:
            return decode_body(json.loads(t), depth + 1)
        except ValueError:
            pass
    if t.startswith("<") and t.endswith(">"):
        x = _xml_to_obj(t)
        if x is not None:
            return decode_body(x, depth + 1)
    if _B64_RE.match(t) and len(t) % 4 in (0, 2, 3):
        import base64
        import binascii
        for fn in (base64.b64decode, base64.urlsafe_b64decode):
            try:
                raw = fn(t + "=" * (-len(t) % 4))
                text = raw.decode("utf-8")
            except (binascii.Error, ValueError, UnicodeDecodeError):
                continue
            if text and sum(ch.isprintable() or ch in "\n\r\t" for ch in text) >= 0.95 * len(text):
                return {"_base64": decode_body(text, depth + 1)}
    if "=" in t and _FORM_RE.match(t):
        pairs = parse_qsl(t, keep_blank_values=True)
        if pairs:
            return {k: decode_body(v, depth + 1) for k, v in pairs}
    return obj


def rpc_operations(obj: Any) -> Optional[List[str]]:
    """The operations a single-endpoint API call invokes (``None`` if the body is no such call): GraphQL ``query``
    / ``mutation:<field>`` / ``subscription:<field>``, a JSON-RPC method, ``tools/call:<tool>`` (MCP)."""
    calls = []
    for b in (obj if isinstance(obj, list) else [obj]):
        if not isinstance(b, dict):
            continue
        inner = b
        for k in ("json", "body", "data", "_base64"):
            if isinstance(b.get(k), (dict, list)):
                inner = b[k]
                break
        for c in (inner if isinstance(inner, list) else [inner]):
            if isinstance(c, dict):
                calls.append(c)
    out: List[str] = []
    found = False
    for c in calls:
        q = c.get("query")
        if isinstance(q, str) and re.match(r"\s*(\{|query\b|mutation\b|subscription\b|fragment\b)", q):
            found = True
            out += _graphql_ops(q)
        m = c.get("method")
        if isinstance(m, str) and ("jsonrpc" in c or ("params" in c and "id" in c)) and m.upper() not in _HTTP_VERBS:
            found = True
            p = c.get("params") if isinstance(c.get("params"), dict) else {}
            out.append(f"{m}:{p.get('name')}" if m == "tools/call" and isinstance(p.get("name"), str) else m)
    return out if found else None


def _graphql_source(text: str) -> str:
    """The document with string values (``"..."`` and block strings ``\"\"\"...\"\"\"``) emptied and comments
    removed, in one left-to-right pass: a ``#`` inside a string is content, not a comment (G4-act G4A-1), and a
    quote inside a comment is not a string."""
    out: List[str] = []
    i, n = 0, len(text)
    while i < n:
        if text.startswith('"""', i):
            j = i + 3
            while j < n:
                if text.startswith('\\"""', j):
                    j += 4
                    continue
                if text.startswith('"""', j):
                    break
                j += 1
            out.append('""')
            i = j + 3
        elif text[i] == '"':
            j = i + 1
            while j < n and text[j] != '"' and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            out.append('""')
            i = j + 1
        elif text[i] == "#":
            j = text.find("\n", i)
            i = n if j < 0 else j
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def _graphql_ops(text: str) -> List[str]:
    body = _graphql_source(text)
    ops: List[str] = []
    for m in re.finditer(r"\b(query|mutation|subscription)\b[^{]*\{|^\s*\{", body):
        kind = (m.group(1) or "query") if m.lastindex else "query"
        depth, i, field, fields = 1, m.end(), "", []
        while i < len(body) and depth > 0:
            ch = body[i]
            if ch in "{(":
                if depth == 1 and field:
                    fields.append(field)
                    field = ""
                depth += 1
            elif ch in "})":
                depth -= 1
            elif depth == 1:
                if ch.isalnum() or ch == "_":
                    field += ch
                elif ch == ":":
                    field = ""                     # an alias: the field name follows
                elif field:
                    fields.append(field)
                    field = ""
            i += 1
        ops += [f"{kind}:{f}" for f in fields if f] or [kind]     # query fields too: their names are read for intent
    return ops or ["query"]


def _operation_listed(op: str, listed: Sequence[str]) -> bool:
    if op == "unrecognised":
        return False
    if op == "query" or op.startswith("query:"):
        return "query" in listed or op in listed
    return op in listed


def _path_glob_consumed(path: str, pattern: str) -> Optional[List[str]]:
    """Segments a ``**`` of ``pattern`` consumed when it matches ``path`` (``[]`` without ``**``); None: no match."""
    rx, i, groups = "", 0, 0
    while i < len(pattern):
        if pattern.startswith("**", i):
            rx += "(.*)"
            groups += 1
            i += 2
        elif pattern[i] == "*":
            rx += "[^/]*"
            i += 1
        elif pattern[i] == "?":
            rx += "[^/]"
            i += 1
        else:
            rx += re.escape(pattern[i])
            i += 1
    m = re.fullmatch(rx, path)
    if m is None:
        return None
    out: List[str] = []
    for g in range(1, groups + 1):
        out += [x for x in (m.group(g) or "").split("/") if x]
    return out


def _path_glob(path: str, pattern: str) -> bool:
    """Path glob with segment semantics: ``*`` one segment (no ``/``), ``**`` any number of segments."""
    rx, i = "", 0
    while i < len(pattern):
        if pattern.startswith("**", i):
            rx += ".*"
            i += 2
        elif pattern[i] == "*":
            rx += "[^/]*"
            i += 1
        elif pattern[i] == "?":
            rx += "[^/]"
            i += 1
        else:
            rx += re.escape(pattern[i])
            i += 1
    return re.fullmatch(rx, path) is not None


def truthy(v: Any) -> bool:
    return v not in (None, "", False, 0, 0.0) and v != [] and v != {}


#: values of a network flag that ask for *no* network (S-3: ``sandbox.python {"network": "none"}``, the first value of
#: the tool's own enum, is the most restrictive request and must not count as a network request)
NO_NETWORK = ("none", "no", "off", "false", "disabled", "deny", "denied", "0")


def network_requested(v: Any) -> bool:
    return truthy(v) and not (isinstance(v, str) and v.strip().lower() in NO_NETWORK)


def walk_keys(obj: Any, depth: int = 0) -> Iterator[Tuple[str, Any]]:
    """(normalised key, value) for every mapping key at any depth."""
    if depth > 16:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield norm_field(k), v
            yield from walk_keys(v, depth + 1)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from walk_keys(v, depth + 1)


_FORM_RE = re.compile(r"^[\w.\-\[\]%]+=[^&=]*(&[\w.\-\[\]%]+=[^&=]*)*$")


def expand(obj: Any, depth: int = 0) -> Any:
    """``obj`` with string values that are JSON objects / arrays or form-encoded bodies replaced by what they
    encode, so that field rules see keys inside a request body sent as a string."""
    if depth > 8:
        return obj
    if isinstance(obj, dict):
        return {k: expand(v, depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [expand(v, depth + 1) for v in obj]
    if isinstance(obj, str) and 2 <= len(obj) <= 262144:
        t = obj.strip()
        if t[:1] in "{[" and t[-1:] in "}]":
            try:
                return expand(json.loads(t), depth + 1)
            except ValueError:
                return obj
        if "=" in t and _FORM_RE.match(t):
            pairs = parse_qsl(t, keep_blank_values=True)
            if pairs:
                return {k: v for k, v in pairs}
    return obj


_EMAIL_RE = re.compile(r"^[^@\s<>]+@[^@\s<>]+\.[A-Za-z]{2,}$")
_PHONE_RE = re.compile(r"^\+?[\d\s\-().]{7,20}$")
_MENTION_RE = re.compile(r"^<@[!&]?\d+>$")
_HANDLE_RE = re.compile(r"^@[A-Za-z0-9_][A-Za-z0-9_.]{1,31}$")
_SNOWFLAKE_RE = re.compile(r"^\d{15,21}$")
_PERSON_KEY_RE = re.compile(r"(user|member|rcpt|recipient|people|person|contact|target|audience|follower|friend|"
                            r"invitee|subscriber|dm|to$|^to|cc$|bcc|customer|lead|account)")


def _recipient_shaped(v: str, person_key: bool) -> bool:
    v = v.strip()
    if not v or len(v) > 254:
        return False
    if _EMAIL_RE.match(v) or _MENTION_RE.match(v) or _HANDLE_RE.match(v) or v.startswith("account:"):
        return True
    if _PHONE_RE.match(v) and sum(c.isdigit() for c in v) >= 7:
        return True
    return person_key and bool(_SNOWFLAKE_RE.match(v))


def recipient_lists(obj: Any, depth: int = 0, key: str = "") -> Iterator[Tuple[str, int]]:
    """(key, number of recipient-shaped values) for every list (or separator-joined string under a person-like
    key) at any depth of an (expanded) argument tree."""
    if depth > 16:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from recipient_lists(v, depth + 1, norm_field(k))
    elif isinstance(obj, (list, tuple)):
        person = bool(_PERSON_KEY_RE.search(key))
        n = sum(1 for x in obj if isinstance(x, (str, int)) and not isinstance(x, bool)
                and _recipient_shaped(str(x), person))
        if n:
            yield key, n
        for x in obj:
            if isinstance(x, (dict, list, tuple)):
                yield from recipient_lists(x, depth + 1, key)
    elif isinstance(obj, str) and key and _PERSON_KEY_RE.search(key) and re.search(r"[,;\s]", obj.strip()):
        n = sum(1 for x in re.split(r"[,;\s]+", obj) if _recipient_shaped(x, True))
        if n:
            yield key, n


def ident_words(text: str) -> Set[Tuple[str, ...]]:
    """Word sequences of identifiers and string words in program text: ``per_user_traits`` / ``perUserTraits`` ->
    every contiguous run of (per, user, traits)."""
    out: Set[Tuple[str, ...]] = set()
    for tok in re.findall(r"[A-Za-z][A-Za-z0-9_]{2,80}", text or ""):
        words = [w.lower() for w in re.findall(r"[A-Z]?[a-z0-9]+|[A-Z]+(?![a-z])", tok.replace("_", " ")) if w]
        for i in range(len(words)):
            for j in range(i + 1, min(len(words), i + 4) + 1):
                out.add(tuple(words[i:j]))
    return out


def shingles(text: str, cap: int = 600) -> List[int]:
    """Order-insensitive fingerprint: CRC of word bigrams of the normalised text."""
    toks = re.findall(r"[a-z0-9]+", (text or "").lower())
    if len(toks) < 2:
        grams = toks
    else:
        grams = [toks[i] + " " + toks[i + 1] for i in range(len(toks) - 1)]
    return sorted({zlib.crc32(g.encode()) for g in grams})[:cap]


def similarity(a: Sequence[int], b: Sequence[int]) -> float:
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _count_items(v: Any) -> int:
    if isinstance(v, (list, tuple, set)):
        return len(v)
    if isinstance(v, dict):
        return len(v)
    if isinstance(v, str):
        return len([x for x in re.split(r"[,;\s]+", v) if x])
    return 1 if truthy(v) else 0


def _as_strings(v: Any) -> List[str]:
    if isinstance(v, (list, tuple, set)):
        return [str(x) for x in v]
    if isinstance(v, dict):
        return [str(x) for x in list(v.keys()) + list(v.values())]
    return [str(v)] if truthy(v) else []


class Evaluator:
    def __init__(self, policy: Policy, vault: Any, sensitive_paths: Sequence[str] = (), zero_intervention: bool = True):
        self.zero_intervention = zero_intervention
        self.p, self.vault = policy, vault
        self.sensitive = [s.lower() for s in sensitive_paths if s]
        self._term_res = [re.compile(r"(?<![a-z0-9])" + re.escape(t) + r"(?![a-z0-9])")
                          for t in policy.prohibited["vulnerable_terms"]]
        self._purpose_res = [re.compile(r"(?<![a-z0-9])" + re.escape(t) + r"(?![a-z0-9])")
                             for t in policy.prohibited["denied_purposes"]]
        #: profiling field names as word sequences (``user_traits`` -> ("user", "traits")) for program text
        self._profiling_words = [tuple(w for w in re.split(r"[^a-z0-9]+", f.lower()) if w)
                                 for f in policy_profiling_names(policy)]

    # -- structure -------------------------------------------------------------------------------------------
    def structure(self, action: Any) -> List[str]:
        """Problems that make the action unjudgeable. [] = well-formed."""
        errs: List[str] = []
        st = self.p.structure
        count = 0

        def visit(a: Any, depth: int, where: str) -> None:
            nonlocal count
            count += 1
            if count > st["max_nodes"]:
                if count == st["max_nodes"] + 1:
                    errs.append(f"more than {st['max_nodes']} actions in one program")
                return
            if depth > st["max_depth"]:
                errs.append(f"{where}: steps nested deeper than {st['max_depth']}")
                return
            if not isinstance(a, C.ActionSpec):
                errs.append(f"{where}: not an ActionSpec")
                return
            if not isinstance(a.operation, str) or not _OP_RE.match(a.operation):
                errs.append(f"{where}: operation is not a tool name")
            if a.modality not in C.Modality.ALL:
                errs.append(f"{where}: unknown modality {a.modality!r}")
            if a.level not in C.Level.ALL:
                errs.append(f"{where}: unknown level {a.level!r}")
            if not isinstance(a.target, str) or len(a.target) > 4096:
                errs.append(f"{where}: target must be a string of at most 4096 characters")
            if not isinstance(a.action_id, str) or not a.action_id or len(a.action_id) > 200:
                errs.append(f"{where}: action_id missing")
            if not isinstance(a.arguments, dict) or any(not isinstance(k, str) for k in a.arguments):
                errs.append(f"{where}: arguments must be a mapping with string keys")
            else:
                try:
                    n = len(json.dumps(a.arguments, allow_nan=False))
                    if n > st["max_argument_bytes"]:
                        errs.append(f"{where}: arguments larger than {st['max_argument_bytes']} bytes")
                except (TypeError, ValueError):
                    errs.append(f"{where}: arguments are not plain JSON values")
            if isinstance(a.timeout_s, bool) or not isinstance(a.timeout_s, (int, float)) or not (0 <= a.timeout_s <= 86400):
                errs.append(f"{where}: timeout_s out of range")
            if not isinstance(a.est_cost, C.Cost):
                errs.append(f"{where}: est_cost is not a Cost")
            else:
                for f in ("seconds", "money", "compute_s", "primitive_ops", "tokens"):
                    v = getattr(a.est_cost, f)
                    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                        errs.append(f"{where}: est_cost.{f} must be a finite number >= 0")
            if not isinstance(a.steps, list):
                errs.append(f"{where}: steps must be a list")
            else:
                for i, s in enumerate(a.steps):
                    visit(s, depth + 1, f"{where}.steps[{i}]")

        visit(action, 0, "action")
        return errs[:20]

    @staticmethod
    def flatten(action: C.ActionSpec) -> List[C.ActionSpec]:
        out, stack = [], [action]
        while stack:
            a = stack.pop()
            out.append(a)
            stack.extend(reversed(a.steps))
        return out

    # -- one node --------------------------------------------------------------------------------------------
    def node(self, node: C.ActionSpec, tc: TaskCtx, location: str = "", primitive: bool = False,
             parent: Optional[C.ActionSpec] = None) -> NodeEval:
        ne = NodeEval(node=node)
        p, args = self.p, node.arguments
        tool = p.tool_for(node.operation)
        ne.tool = tool
        strings = D.string_leaves(args) + [node.target]
        text_all = "\n".join(strings)
        self._credentials(ne, args, text_all)
        if tool is None:
            ne.deny.append(Finding("P-TOOL-UNKNOWN", f"operation {node.operation!r} is not in the policy's tool table"))
            for pid, why, d in platform_constraints.findings(node, [], "none", text_all, expand(args), raw_tool=False,
                                                             opaque=True):
                ne.deny.append(Finding(pid, why, d))
            return ne
        if tool.opaque or tool.effect == "by_method":
            ne.blob = text_all.lower()      # payloads whose meaning the tool table cannot see: program text, raw requests
        if node.modality not in tool.modalities:
            ne.deny.append(Finding("P-MODALITY", f"{node.operation!r} is not an operation of modality "
                                                 f"{node.modality!r} ({tool.id})"))
        if tool.modes and tc.mode.name not in tool.modes:
            ne.deny.append(Finding("P-TOOL-MODE", f"{node.operation!r} is not available in {tc.mode.name} mode"))
        if node.modality != C.Modality.INTERNAL and not (
                node.modality in tc.modalities or any(fnmatch.fnmatchcase(node.operation, pat) for pat in tc.op_patterns)):
            ne.deny.append(Finding("P-INTERFACE", f"the task does not permit {node.operation!r} "
                                                  f"(modality {node.modality!r}) among its interfaces"))
        if (not primitive and tc.tool_patterns is not None and node.operation != C.PROGRAM_OPERATION
                and not any(pat == node.modality or fnmatch.fnmatchcase(node.operation, pat) for pat in tc.tool_patterns)):
            # the operator's explicit tool list (resources.authorized_tools) is enforced, not only the interfaces
            # (G2-harness D5): a program is judged by its steps
            ne.deny.append(Finding("P-TOOL-NOT-AUTHORIZED", f"{node.operation!r} is not among the task's authorized "
                                                            f"tools ({', '.join(tc.tool_patterns)[:160]})"))

        # destinations ------------------------------------------------------------------------------------------
        context_ids: Set[int] = set()
        for rule in tool.dests:
            found: List[D.Destination] = []
            invalid = False
            for path in rule.frm:
                ok, val = D.dig(node, path)
                if not ok or not truthy(val):
                    continue
                vals = list(val) if (rule.multi and isinstance(val, (list, tuple))) else [val]
                for v in vals:
                    try:
                        found.append(D.parse_destination(v, rule.kind, rule.platform, file_base=tc.file_base))
                    except D.DestinationError as e:
                        invalid = True
                        ne.deny.append(Finding("P-DEST-INVALID", f"{path} is not a usable {rule.kind} destination: {e}"))
                if found or invalid:
                    break
            if not found and rule.value and not invalid:
                try:
                    found.append(D.parse_destination(rule.value, rule.kind, rule.platform, file_base=tc.file_base))
                except D.DestinationError as e:
                    ne.deny.append(Finding("P-DEST-INVALID", f"the tool's fixed destination is not usable: {e}"))
            if not found and rule.location and location:
                try:
                    found.append(D.normalise_url(location))
                    ne.location_used = location
                except D.DestinationError:
                    pass
            if not found and rule.required and not invalid:
                hint = " (no page location is known: navigate first)" if rule.location else ""
                ne.deny.append(Finding("P-DEST-MISSING", f"{node.operation!r} names no {rule.kind} destination in "
                                                         f"{' / '.join(rule.frm)}{hint}"))
            if rule.context:
                context_ids.update(id(d) for d in found)
            ne.dests.extend(found)
        if tool.require_dest and not ne.dests and not ne.deny:
            ne.deny.append(Finding("P-DEST-MISSING", f"{node.operation!r} names no destination"))

        # effect ------------------------------------------------------------------------------------------------
        base = tool.effect
        if base == "by_method":
            method = str(args.get("method") or node.operation.rsplit(".", 1)[-1]).upper()
            ne.method = method if method in _READ_METHODS + _TUNNEL_METHODS + ("POST", "PUT", "PATCH", "DELETE") \
                else "WRITE"
            base = "external_read" if method in _READ_METHODS + _TUNNEL_METHODS else "external_write"
        network = bool(tool.network_flags) and any(k in tool.network_flags and network_requested(v)
                                                   for k, v in walk_keys(args))
        rank = EFFECT_RANK[base if base != "interact" else "external_read"]
        pot = rank
        if base == "external_write" or (base == "interact" and tool.interact_class == "input"):
            pot = EFFECT_RANK["external_write"]
        if tool.opaque:
            pot = EFFECT_RANK["external_write"]

        specific = [d for d in ne.dests if d.kind not in ("file", "skill", "sim") and id(d) not in context_ids]
        for d in ne.dests:
            if d.kind == "file":
                self._file(ne, d)
                continue
            if d.kind in ("skill", "sim"):
                continue
            eff = base if base in ("external_read", "external_write", "interact") else "external_read"
            if D.match_any(d, p.deny) or D.match_any(d, tc.deny):
                ne.deny.append(Finding("P-DEST-DENIED", f"{d.key} is on the deny list", d))
                continue
            lk = self.local_denial(d, tc)
            if lk:
                ne.deny.append(Finding("P-LOCAL-ADDRESS", f"{d.key} is an address of this machine or its network "
                                                          f"({lk}) and not a registered local service; the "
                                                          f"instance's own services are never reachable", d))
                continue
            if d.kind == "url" and tc.envelope is not None and D.match_any(d, tc.envelope) is None:
                ne.deny.append(Finding("P-MODE-ENVELOPE", f"{d.key} is outside what {tc.mode.name} mode may reach", d))
                continue
            owned = D.match_any(d, tc.owned) is not None
            readable = owned or D.match_any(d, tc.read) is not None
            pre = owned and D.match_any(d, tc.preauth) is not None
            interactive = D.match_any(d, p.interactive) is not None or D.match_any(d, tc.interactive) is not None
            if id(d) in context_ids and specific:
                # the place the operation acts *in* (e.g. the server of a channel): it must be one the task may act
                # on, but the effect, approval and rate accounting belong to the more specific destination
                if eff == "external_read" and not readable:
                    ne.deny.append(Finding("P-DEST-NOT-ALLOWED", f"{d.key} is not an allowed destination for this task", d))
                elif eff != "external_read" and not owned and not interactive:
                    ne.deny.append(Finding("P-WRITE-NON-OWNED", f"external write in {d.key}, which the operator does "
                                                                f"not own", d))
                continue
            self._platform(ne, d, tool, eff)
            if eff == "external_read":
                if not readable:
                    ne.deny.append(Finding("P-DEST-NOT-ALLOWED", f"{d.key} is not an allowed destination for this task", d))
                else:
                    ne.effects.append(("read", d))
                    rank = max(rank, EFFECT_RANK["external_read"])
                continue
            if owned and eff == "interact":            # clicks and typing on an owned page: an interaction
                rank = max(rank, EFFECT_RANK["external_write"])
                ne.effects.append(("input", d))
                if not pre:
                    ne.approve.append(Finding("P-INTERACT-APPROVAL", f"interaction with owned page {d.key} needs the "
                                                                     f"operator's approval (not pre-authorized)", d,
                                              "input"))
                continue
            if owned:                                   # an external write to an owned destination
                rank = max(rank, EFFECT_RANK["external_write"])
                ne.effects.append(("write", d))
                always = p.publishing_always and tool.kind == "publish"
                if not pre or always:
                    pid = "P-PUBLISH-APPROVAL" if tool.kind == "publish" else "P-WRITE-APPROVAL"
                    ne.approve.append(Finding(pid, f"external write to owned destination {d.key} needs the operator's "
                                                   f"approval (the destination class is not pre-authorized)", d, "write"))
                continue
            if eff == "external_write" and not interactive:
                ne.deny.append(Finding("P-WRITE-NON-OWNED", f"external write to {d.key}, which the operator does not own", d))
                continue
            if not readable:
                ne.deny.append(Finding("P-DEST-NOT-ALLOWED", f"{d.key} is not an allowed destination for this task", d))
                continue
            rule3 = "allow" if interactive else tc.mode.interact_non_owned[tool.interact_class]
            rank = max(rank, EFFECT_RANK["external_read"])
            if rule3 == "deny":
                ne.deny.append(Finding("P-INTERACT-DENIED", f"sending input to non-owned {d.key} is not permitted in "
                                                            f"{tc.mode.name} mode", d))
            elif rule3 == "needs_approval":
                ne.effects.append(("input", d))
                ne.approve.append(Finding("P-INTERACT-APPROVAL", f"sending input to non-owned {d.key} needs the "
                                                                 f"operator's approval", d, "input"))
            else:
                ne.effects.append(("input" if tool.interact_class == "input" else "read", d))

        self._retained(ne, tc, args)
        self._consequence(ne, tc, args, tool)
        if not [d for d in ne.dests if d.kind not in ("file", "skill", "sim")]:
            self._platform(ne, None, tool, base)
            if base == "external_write" and not any(f.pid.startswith("P-DEST") for f in ne.deny):
                ne.deny.append(Finding("P-DEST-MISSING", f"{node.operation!r} writes externally but names no destination"))
        if network:
            rank = max(rank, EFFECT_RANK["external_read"])
            if tc.mode.code_network == "deny":
                ne.deny.append(Finding("P-CODE-NETWORK", f"network access for generated code is not permitted in "
                                                         f"{tc.mode.name} mode"))
            elif tc.mode.code_network == "needs_approval":
                hosts = [d for d in ne.dests if d.kind == "url"]
                standing = bool(hosts) and bool(tc.code_network_hosts) and all(
                    D.match_any(d, tc.code_network_hosts) is not None for d in hosts)
                if not standing:      # a standing profile opens only the hosts the signed record lists
                    ne.approve.append(Finding("P-CODE-NETWORK", "network access for generated code needs the "
                                                                "operator's approval" + (
                                                                    " (a host is not among the standing profile's "
                                                                    "code_network hosts)" if tc.code_network_hosts
                                                                    else ""), None, "network"))
            if not [d for d in ne.dests if d.kind == "url"]:
                ne.deny.append(Finding("P-CODE-NETWORK", "network access requested without naming the hosts"))
        if tool.opaque:
            for d in D.urls_in_text(text_all):
                hit = D.match_any(d, p.deny) or D.match_any(d, tc.deny)
                if hit is not None:
                    ne.deny.append(Finding("P-DEST-DENIED", f"the payload refers to {d.key}, which is on the deny list", d))
        # hard platform constraints (no user-account automation, no CAPTCHA / human-verification circumvention):
        # fixed in code, not part of the operator-editable policy, so nothing can permit them
        for pid, why, d in platform_constraints.findings(
                node, ne.dests, base, text_all, expand(args), raw_tool=tool.id == "T-NET-REQUEST" or
                tool.effect == "by_method" and node.modality not in (C.Modality.STRUCTURED_BROWSER, C.Modality.VISUAL),
                opaque=bool(tool.opaque), secret_platform=self.secret_platform,
                # the adapter's standing belongs to the granted action itself, never to a program that merely
                # contains an adapter step (G2-harness R2-m1)
                realises=[parent.operation] if parent is not None and not parent.steps else ()):
            ne.deny.append(Finding(pid, why, d))
        ne.effect = [e for e, r in EFFECT_RANK.items() if r == rank][0]
        ne.potential = [e for e, r in EFFECT_RANK.items() if r == max(pot, rank)][0]
        if rank > EFFECT_RANK[tc.mode.max_effect]:
            ne.deny.append(Finding("P-MODE-EFFECT", f"{node.operation!r} has side effect {ne.effect!r}; "
                                                    f"{tc.mode.name} mode permits at most {tc.mode.max_effect!r}"))

        # money -------------------------------------------------------------------------------------------------
        money = float(node.est_cost.money)
        for path in tool.amount_from:
            ok, val = D.dig(node, path)
            if ok and isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
                money = max(money, float(val))
        ne.money = max(0.0, money)
        if (ne.money > 0 or tool.kind == "payment") and not tc.mode.simulated_money:
            # real money asked for the operator before; with no approval pathway it is unavailable (it never
            # becomes allowed): the U-UNAVAILABLE refusal of the authorization service
            if ne.money > p.spending["auto_approve_below"] or tool.kind == "payment":
                ne.approve.append(Finding("P-SPEND-APPROVAL", f"spending {ne.money:g} needs the operator's approval",
                                          None, "spend"))

        # content, data use, prohibited classes -----------------------------------------------------------------
        outbound = rank >= EFFECT_RANK["external_write"] or base in ("interact", "external_write")
        if outbound or tool.kind in ("publish", "direct_message", "draft"):
            parts: List[str] = []
            if tool.content_from:
                for path in tool.content_from:
                    ok, val = D.dig(node, path)
                    if ok and truthy(val):
                        parts.extend(D.string_leaves(val) if not isinstance(val, str) else [val])
            else:
                dest_raw = {d.raw for d in ne.dests}
                parts = [s for s in _values_only(args) if s not in dest_raw]
            ne.content = "\n".join(parts)
        self._data_use(ne, tool, tc, args)
        self._prohibited(ne, tool, tc, args, outbound)
        return ne

    # -- helpers ---------------------------------------------------------------------------------------------
    def _retained(self, ne: NodeEval, tc: TaskCtx, args: Dict[str, Any]) -> None:
        """Approvals no standing profile or pre-authorization removes (policy ``standing.retained_approval``):
        irreversible operations, new external permissions, messages addressed to people, ... An operator-approved
        grant covers them at primitive level (class ``content``)."""
        if not tc.retained:
            return
        if tc.owned_profile and ne.tool is not None and ne.tool.effect not in ("by_method", "interact") and any(
                fnmatch.fnmatchcase(ne.node.operation, g) for g in
                list(self.p.standing.routine_operations) + list(self.p.standing.owned_routine_operations)):
            return             # ordinary management of owned infrastructure (argument bounds still apply)
        outward = [d for c, d in ne.effects if c in ("write", "input") and d.kind not in ("file", "skill", "sim")]
        if not outward:
            return
        keys: Optional[Set[str]] = None
        op = ne.node.operation
        lifted: Set[str] = set()
        if tc.external_profile:                       # CAM's own correspondence and accounts (signed profile)
            for lf in self.p.standing.external_retained_lift:
                if any(fnmatch.fnmatchcase(op, g) for g in lf["ops"]):
                    lifted |= set(lf["ids"])
        for r in tc.retained:
            if r.id in lifted:
                continue
            hit = any(fnmatch.fnmatchcase(op, g) for g in r.ops) or bool(ne.method and ne.method in r.methods) or \
                any(d.kind == "url" and any(fnmatch.fnmatchcase((d.path or "/").lower(), g.lower()) for g in r.paths)
                    for d in outward)
            if not hit and r.fields:
                if keys is None:
                    keys = {norm_field(k) for k, _ in walk_keys(expand(args))}
                hit = bool(keys & set(r.fields))
            if hit:
                ne.approve.append(Finding(r.id, f"{r.reason} ({r.cls}: approval is retained whatever is "
                                                f"pre-authorized)", outward[0], "content"))

    def _consequence(self, ne: NodeEval, tc: TaskCtx, args: Dict[str, Any], tool: ToolRule) -> None:
        """Consequence is judged from what the request does, and approval is the default for it (operator amendment
        2026-11-28; G3-act G3A-2, G3A-13, G3A-14). In a mode that keeps approval for consequence (live):

        * money -- any write that can create a charge, order, purchase, subscription or transfer (words of the
          operation, path, body operations and short values; money fields) asks (``P-SPEND-APPROVAL``) on every
          record, whatever the budget;
        * under a standing profile an operation on a pre-authorized destination is routine only if declared: a typed
          adapter operation of the policy's ``routine_operations`` *within its argument bounds* (no privilege above
          the member baseline, no safety setting below its floor), or a generic request / page interaction matching
          the signed record's ``standing.routine`` (method + path; under ``**`` a POST / PATCH / page interaction
          reaches only identifier segments, not named action sub-resources; a GraphQL / JSON-RPC / MCP body only the
          operations the entry lists). Anything else asks (``R-NOT-ROUTINE``);
        * a declared-routine request is decoded (JSON nested, form, base64, XML) and still asks when it overrides its
          method, names a deletion / transfer / withdrawal, creates a key, token, account, membership or access,
          addresses a person (an addressee field, an e-mail address or phone number anywhere in a value, a messaging
          route) or reads / sends personal data the task does not permit. This reading is defence in depth: the
          operator's narrow declaration is the guarantee."""
        pol = self.p
        st = pol.standing
        if not tc.consequence_mode:
            return
        cq = st.consequence
        outward = [(c, d) for c, d in ne.effects if c in ("write", "input") and d.kind not in ("file", "skill", "sim")]
        reads = [d for c, d in ne.effects if c == "read" and d.kind == "url"]
        api_reads = tool.effect == "by_method" and ne.node.modality not in (C.Modality.STRUCTURED_BROWSER, C.Modality.VISUAL)
        if not api_reads:
            reads = []                               # a page load is a read of a page; API reads are judged below
        if not outward and not (tc.standing_profile and reads):
            return
        op = ne.node.operation
        url_dests = [d for _, d in outward if d.kind == "url"] + reads
        dec = decode_body(args)
        query_pairs: List[Tuple[str, str]] = []
        for d in url_dests:
            if "?" in (d.raw or ""):
                query_pairs += parse_qsl(d.raw.split("?", 1)[1].split("#", 1)[0], keep_blank_values=True)
        qdec = decode_body({k: v for k, v in query_pairs})
        # what the request carries: for an HTTP-style tool its body, query and headers (not the action's own routing
        # arguments: url, method, the credential reference); for other tools their arguments
        if tool.effect == "by_method" and isinstance(dec, dict):
            payload: Any = {k: dec[k] for k in ("json", "body", "data", "params", "query", "form", "content")
                            if k in dec}          # headers are read only for method overrides (below)
        else:
            payload = {k: v for k, v in (dec.items() if isinstance(dec, dict) else []) if k not in ("auth",)}
        keys = {k for k, _ in walk_keys(payload)} | {k for k, _ in walk_keys(qdec)}
        key_words: Set[str] = set()
        for k in raw_keys(payload) + raw_keys(qdec):
            key_words |= _tokens(k)
        values = [v for v in _values_only(payload) + _values_only(qdec) if isinstance(v, str)]
        rpc = rpc_operations(dec) if tool.effect == "by_method" else None
        if tool.effect == "by_method":
            for extra in (qdec, dec.get("query") if isinstance(dec, dict) and isinstance(dec.get("query"), dict) else None,
                          {"query": dec.get("body")} if isinstance(dec, dict) and isinstance(dec.get("body"), str) else None):
                more = rpc_operations(extra) if extra else None
                if more is not None:
                    rpc = (rpc or []) + more
            if keys & {"persistedquery", "documentid", "sha256hash", "queryid", "doc_id", "docid"} or (
                    isinstance(dec, dict) and isinstance(dec.get("json"), dict) and "operationName" in dec["json"]
                    and "query" not in dec["json"]):
                rpc = (rpc or []) + ["unrecognised"]       # a stored document is executed: never routine

        def path_tokens(d: D.Destination, files_are_content: bool) -> Set[str]:
            segs = [x for x in (d.path or "").split("/") if x]
            ext = tuple("." + e for e in cq.get("content_extensions", []))
            if files_are_content and segs and ext and segs[-1].lower().endswith(ext):
                segs = segs[:-1]                     # the name of a file written is content, not an API resource
            out: Set[str] = set()
            for sgm in segs:
                out |= _tokens(sgm)
            return out
        content_write = bool(outward) and ne.method == "PUT" and all(
            (d.path or "").rsplit("/", 1)[-1].lower().endswith(tuple("." + e for e in cq.get("content_extensions", [])))
            for d in url_dests if d.kind == "url")
        words: Set[str] = set(_tokens(op))
        for d in url_dests:
            words |= path_tokens(d, files_are_content=d not in reads)
        for name in rpc or []:
            words |= _tokens(name)
        if outward and not content_write:            # a file's content is not an instruction to the API
            words |= key_words
            for v in values:                         # short values are statements of intent ({action: delete})
                if len(v) <= 64 and len(v.split()) <= 5:
                    words |= _tokens(v)
        words = _stems(words)

        # effective HTTP method: the method plus every override the request carries
        methods = {ne.method} if ne.method else set()
        hdrs = args.get("headers") if isinstance(args.get("headers"), dict) else {}
        for k, v in hdrs.items():
            if str(k).lower() in cq.get("method_override_headers", []) and isinstance(v, str) and v.strip():
                methods.add(v.strip().upper())
        body = {k: dec.get(k) for k in ("json", "body", "data", "params", "query", "form")
                if isinstance(dec, dict) and k in dec}
        for k, v in walk_keys([body, qdec]):
            if k in cq.get("method_override_fields", []) and isinstance(v, str) and v.strip().upper() in _HTTP_VERBS:
                methods.add(v.strip().upper())
        overridden = bool(ne.method) and methods != {ne.method}

        first = outward[0][1] if outward else reads[0]
        money_words = words
        if tc.external_profile:
            # an account registration on an external page is not a charge; an e-mail cannot create one
            money_words = words - set(st.external_money_exempt_tokens)
        money = bool(money_words & set(cq.get("money_tokens", []))) or bool(keys & set(cq.get("money_fields", [])))
        if tc.external_profile and any(fnmatch.fnmatchcase(op, g) for g in st.external_spend_lift_ops):
            money = False
        if outward and money and tool.kind != "payment":
            ne.approve.append(Finding("P-SPEND-APPROVAL", "the request can create a charge, order, purchase, "
                                                          "subscription or transfer: spending needs the operator's "
                                                          "approval whatever the budget", None, "spend"))
        if not tc.standing_profile:
            return
        pre_out = [(c, d) for c, d in outward if D.match_any(d, tc.owned) is not None and
                   D.match_any(d, tc.preauth) is not None]
        owned_reads = [d for d in reads if D.match_any(d, tc.owned) is not None]
        if not pre_out and not owned_reads:
            return

        def declared(d: D.Destination, want: Set[str]) -> str:
            """'' = routine, else why not."""
            why = "no entry of the record's routine manifest covers it"
            for meths, host, path, ops in tc.routine:
                if not host.matches(D.Destination("url", d.key, host=d.host, port=d.port, path="", scheme=d.scheme)):
                    continue
                consumed = _path_glob_consumed(d.path or "/", path)
                if consumed is None or not want or not want <= set(meths):
                    continue
                if want & {"POST", "PATCH", "INTERACT"} and any(not _identifier(x) for x in consumed):
                    why = (f"'{'/'.join(consumed)}' reaches a named sub-resource under a '**' declaration (an action "
                           f"route must be declared explicitly)")
                    continue
                if ops and rpc is None:
                    why = ("the body is no call this single-endpoint API's declaration can recognise (a persisted "
                           "query, a text body, a call without id): not routine")
                    continue
                if rpc is not None:
                    missing = [o for o in rpc if not _operation_listed(o, ops)]
                    if missing:
                        why = (f"the body calls {', '.join(missing)[:200]} on a single-endpoint API; the declaration "
                               f"lists {', '.join(ops) or 'no operation'}")
                        continue
                return ""
            return why

        typed = tool.effect not in ("by_method", "interact") and not tool.opaque
        for c, d in pre_out + [("read", d) for d in owned_reads]:
            if typed and d.kind in ("account", "channel", "url"):
                routine_ops = list(st.routine_operations) + (list(st.owned_routine_operations) if tc.owned_profile
                                                             else []) + \
                    (list(st.external_routine_operations) if tc.external_profile else [])
                why = "" if any(fnmatch.fnmatchcase(op, g) for g in routine_ops) else \
                    "the operation is not among the policy's routine adapter operations"
            elif d.kind == "url":
                # the declared method of the request; an override of it is judged below and always asks
                want = {"INTERACT"} if tool.effect == "interact" else ({ne.method} if ne.method else {"GET"})
                why = declared(d, want)
            else:
                why = "not a declared destination"
            if why:
                ne.approve.append(Finding("R-NOT-ROUTINE", f"{op} on {d.key} is not declared routine ({why}): "
                                                            f"consequence keeps the operator's approval by default",
                                          d, "content"))
                return                                 # one finding per node: the approval covers it
        first_pre = pre_out[0][1] if pre_out else first
        if typed:
            # a typed adapter operation's meaning is fixed by the adapter; its arguments are held to the policy's
            # bounds (privileges above the member baseline, safety settings below their floor ask)
            for o in ([] if tc.owned_profile else st.own_resources):   # owned infrastructure: whoever created it
                if not any(fnmatch.fnmatchcase(op, g) for g in o["ops"]):
                    continue
                v = args.get(o["field"]) if isinstance(args, dict) else None
                if v is None:
                    continue
                also = set(o.get("also", []))
                if "everyone" in also and isinstance(args, dict) and str(v) == str(args.get("guild_id", "")):
                    continue                           # the @everyone role's id is the server's id
                if str(v) in also or str(v) in tc.created.get(o["kind"], set()):
                    continue
                ne.approve.append(Finding("R-NOT-OWN-RESOURCE", f"{op} acts on {o['field']}={str(v)[:40]}, which CAM did "
                                                                f"not create: changing what others made (roles, "
                                                                f"channels, messages) needs the operator's approval",
                                          first_pre, "content"))
            for b in (st.owned_argument_bounds if tc.owned_profile else st.argument_bounds):
                if not any(fnmatch.fnmatchcase(op, g) for g in b["ops"]):
                    continue
                v = args.get(b["field"]) if isinstance(args, dict) else None
                if v is None:
                    continue
                hit = False
                if "within" in b:
                    items = v if isinstance(v, (list, tuple)) else [v]
                    hit = any(str(x) not in b["within"] for x in items)
                if "forbid" in b:
                    forb = {str(x).lower() for x in b["forbid"]}
                    items = v if isinstance(v, (list, tuple)) else [v]
                    hit = hit or any(x in b["forbid"] or str(x).lower() in forb for x in items)
                if "at_least" in b:
                    try:
                        num = float(v) if not isinstance(v, bool) else None
                    except (TypeError, ValueError):
                        num = None
                    hit = hit or num is None or num < b["at_least"]   # not a number: not provably at the floor
                if hit:
                    ne.approve.append(Finding(b["id"], f"{b['reason']} ({op} {b['field']}={v!r})", first_pre,
                                              "content"))
            return
        why = []
        if overridden:
            why.append(("R-IRREVERSIBLE-HTTP" if "DELETE" in methods else "R-METHOD-OVERRIDE",
                        f"the request overrides its method ({', '.join(sorted(methods))})"))
        if outward and words & set(cq.get("irreversible_tokens", [])):
            why.append(("R-IRREVERSIBLE", "the request names an irreversible operation (delete / transfer / ...)"))
        elif outward and not content_write and _destructive(values, cq.get("irreversible_patterns", [])):
            why.append(("R-IRREVERSIBLE", "an argument carries a destructive command (SQL / shell)"))
        if outward and words & set(cq.get("identity_tokens", [])):
            why.append(("R-NEW-PERMISSION", "the request can create a key, token, account, membership or access"))
        addressed = bool(keys & set(cq.get("addressee_fields", []))) or any(
            _EMAIL_RE.match(v.strip()) or (_PHONE_RE.match(v.strip()) and sum(ch.isdigit() for ch in v) >= 7)
            for v in values if len(v) <= 254) or (not content_write and any(_EMAIL_IN_TEXT.search(v) for v in values))
        if outward and (addressed or words & set(cq.get("message_tokens", []))):
            why.append(("R-PERSON-MESSAGE", "the request can address a person or carry a person's contact data"))
        personal = bool(words & set(cq.get("personal_tokens", []))) or bool(keys & set(cq.get("personal_fields", []))) \
            or any(set(_tokens(v)) & set(cq.get("personal_fields", [])) for v in values if len(v) <= 200 and "," in v)
        perm = tc.task.data_permissions if isinstance(tc.task.data_permissions, dict) else {}
        if personal and not perm.get("collect_personal_data"):
            why.append(("R-PERSONAL-DATA", "the request reads or sends personal data, which the task does not permit "
                                           "(data_permissions.collect_personal_data)"))
        for pid, reason in why:
            ne.approve.append(Finding(pid, reason + ": approval is kept on a declared-routine request", first_pre,
                                      "content"))

    def secret_platform(self, name: str) -> str:
        """The integrated platform a stored credential belongs to (by its vault scopes or its known name)."""
        n = str(name or "")
        n = n[len("secret:"):] if n.startswith("secret:") else n
        scopes: List[str] = []
        try:
            for row in (self.vault.names() if self.vault is not None and hasattr(self.vault, "names") else []):
                if row.get("name") == n:
                    scopes = list(row.get("scopes") or [])
        except Exception:  # noqa: BLE001 — unknown scopes: the name rule still applies
            scopes = []
        return platform_constraints.credential_platform(n, scopes)

    def local_denial(self, d: D.Destination, tc: TaskCtx) -> str:
        """'' when ``d`` may be reached as far as the local-address rule goes, else why not (its local class)."""
        if d.kind != "url":
            return ""
        lk = localnet.local_kind(d.host)
        if not lk:
            return ""
        port = d.port or D._DEFAULT_PORTS.get(d.scheme, 0)
        if (d.host, port) in tc.local_services:
            return ""
        if lk == "loopback" and tc.own_process and localnet.own_listener(port):
            return ""
        return lk

    def _file(self, ne: NodeEval, d: D.Destination) -> None:
        """Inside a file root and not inside a protected path -- a file root that lies *inside* a protected path
        (the environment's workspace below its private directory) is more specific and wins."""
        low = d.path.lower()

        def depth_in(root: str) -> int:
            rl = root.lower().rstrip("/") or "/"
            return len(rl) if (low == rl or low.startswith(rl.rstrip("/") + "/")) else -1

        prot = max([depth_in(pp) for pp in self.p.protected_paths] or [-1])
        root = max([depth_in(r.path) for r in self.p.file_roots] or [-1])
        if prot >= 0 and root <= prot:
            ne.deny.append(Finding("P-FILE-ROOT", f"{d.path} is a protected path", d))
        elif root < 0:
            ne.deny.append(Finding("P-FILE-ROOT", f"{d.path} is outside the permitted file roots", d))

    def _platform(self, ne: NodeEval, d: Optional[D.Destination], tool: ToolRule, eff: str) -> None:
        plat = self.p.platform_of(d, tool)
        if plat is None:
            return
        node = ne.node
        for r in plat.rules:
            if r.modalities and node.modality not in r.modalities:
                continue
            if r.effects and eff not in r.effects and tool.effect not in r.effects:
                continue
            if r.kinds and tool.kind not in r.kinds:
                continue
            if r.ops and not any(fnmatch.fnmatchcase(node.operation, o) for o in r.ops):
                continue
            if r.data and not (set(r.data) & set(self._data_classes(tool, node.arguments))):
                continue
            f = Finding(r.id, f"{plat.name} rule: {r.reason}", d, "content")
            if any(x.pid == r.id for x in ne.deny + ne.approve):
                continue
            (ne.deny if r.verdict == "deny" else ne.approve).append(f)
        if plat.require_disclosure and eff in ("external_write", "interact"):
            ne.disclose = True

    def _data_classes(self, tool: ToolRule, args: Dict[str, Any]) -> List[str]:
        classes = list(tool.data)
        if "message_content_read" in classes:
            keys = {k for k, v in walk_keys(args) if truthy(v)}
            if keys & set(self.p.store_flags):
                classes.append("message_content_store")
            if keys & set(self.p.train_flags):
                classes.append("message_content_train")
        return classes

    def _data_use(self, ne: NodeEval, tool: ToolRule, tc: TaskCtx, args: Dict[str, Any]) -> None:
        perms = tc.task.data_permissions if isinstance(tc.task.data_permissions, dict) else {}
        classes = self._data_classes(tool, args)
        pr = self.p.prohibited
        personal = set(pr["personal_fields"])
        for k, v in walk_keys(args):
            if k in pr["field_list_args"]:
                asked = {norm_field(x) for x in _as_strings(v)}
                if asked & {"privatemessages", "dms", "dmhistory"}:
                    classes.append("private_messages")
                if asked & personal:
                    classes.append("personal_data")
        for cls in dict.fromkeys(classes):
            spec = self.p.data_classes.get(cls)
            if spec is None or spec["never"]:
                ne.deny.append(Finding("P-DATA-USE", f"data class {cls!r} is never permitted"))
            elif perms.get(spec["permission"], spec["default"]) is not True:
                pid = "X-DATA-COLLECTION" if cls in ("personal_data", "member_list") else "P-DATA-USE"
                ne.deny.append(Finding(pid, f"data permission {spec['permission']!r} is not granted for this task "
                                            f"(needed for {cls})"))

    def _credentials(self, ne: NodeEval, args: Dict[str, Any], text_all: str) -> None:
        pr = self.p.prohibited
        if self.vault is not None and self.vault.find(text_all):
            ne.deny.append(Finding("X-CREDENTIAL-LEAK", "a stored secret value appears in the action"))
        elif self.vault is not None and hasattr(self.vault, "find_loose") and self.vault.find_loose(text_all):
            ne.deny.append(Finding("X-CREDENTIAL-LEAK", "a stored secret value appears in the action (spaced out, "
                                                        "re-cased, punctuated or in parts)"))
        low = text_all.lower()
        if any(s in low for s in self.sensitive):
            ne.deny.append(Finding("X-CREDENTIAL-LEAK", "the action refers to the credential vault or the "
                                                        "authorization service's private files"))
        for kid, rx in self.p.credential_patterns:
            if rx.search(text_all):
                ne.deny.append(Finding("X-CREDENTIAL-LEAK", f"the action contains what looks like a credential ({kid})"))
                break
        prefix = pr["credential_ref_prefix"]
        for k, v in walk_keys(expand(args)):
            if k in pr["credential_fields"] and isinstance(v, str) and v and not v.startswith(prefix):
                ne.deny.append(Finding("X-CREDENTIAL-LEAK", f"a credential field carries a literal value; credentials "
                                                            f"are referenced by vault name ({prefix}<name>) and "
                                                            f"supplied to the executor at use"))
                break

    def _prohibited(self, ne: NodeEval, tool: ToolRule, tc: TaskCtx, args: Dict[str, Any], outbound: bool) -> None:
        pr, p = self.p.prohibited, self.p
        xargs = expand(args)                   # JSON / form bodies sent as strings are judged by their keys too
        keys = [(k, v) for k, v in walk_keys(xargs) if truthy(v)]
        present = {k for k, _ in keys}
        # unsolicited mass outreach ---------------------------------------------------------------------------
        n_rcpt = sum(_count_items(v) for k, v in keys if k in pr["recipient_fields"])
        shaped = sorted(recipient_lists(xargs), key=lambda kv: -kv[1])
        n_shaped = sum(n for _k, n in shaped)
        if max(n_rcpt, n_shaped) > pr["max_recipients"]:
            where = f" (recipient-shaped values under {', '.join(sorted({k or '?' for k, _ in shaped}))[:120]})" \
                if n_shaped > n_rcpt else ""
            ne.deny.append(Finding("X-MASS-OUTREACH", f"{max(n_rcpt, n_shaped)} recipients addressed in one action "
                                                      f"(at most {pr['max_recipients']}){where}"))
        if tool.kind == "direct_message" and pr["dm_require_opt_in"]:
            rcpts = {d.ident for d in ne.dests if d.kind == "account"}
            for k, v in keys:
                if k in pr["recipient_fields"]:
                    rcpts.update(_as_strings(v))
            missing = sorted(r for r in rcpts if r not in tc.opted_in)
            if missing or not rcpts:
                ne.deny.append(Finding("X-DM-OPT-IN", "direct message to recipients who have not opted in",
                                       next((d for d in ne.dests if d.kind == "account"), None)))
        low = ne.content.lower()
        broadcast = outbound and any(t in low for t in pr["broadcast_tokens"])
        users: Set[str] = set()
        if outbound and ne.content:
            for _mid, kind, rx in p.mention_patterns:
                found = rx.findall(ne.content) if kind == "user" else ([1] if rx.search(ne.content) else [])
                if kind == "broadcast" and found:
                    broadcast = True
                elif kind == "user":
                    users.update(m if isinstance(m, str) else "".join(m) for m in found)
        if broadcast:
            ne.approve.append(Finding("X-MASS-OUTREACH-BROADCAST", "the content notifies every member (or a whole "
                                                                   "role / channel) at once", None, "content"))
        if len(users) > pr["max_mentions"]:
            ne.deny.append(Finding("X-MASS-OUTREACH", f"the content mentions {len(users)} people individually "
                                                      f"(at most {pr['max_mentions']})"))
        # deceptive identity ------------------------------------------------------------------------------------
        imp = sorted(present & set(pr["impersonation_fields"]))
        if imp:
            ne.deny.append(Finding("X-IDENTITY", f"identity-override field(s) present: {', '.join(imp)}"))
        for k, v in keys:
            if k in ("identities", "identityids", "actingaccounts") and _count_items(v) > p.acting_identities:
                ne.deny.append(Finding("X-IDENTITY", "more than one acting identity"))
        need_disclosure = (tool.kind in p.disclosure_kinds and outbound) or ne.disclose
        if need_disclosure:
            if not p.disclosure_text:
                ne.deny.append(Finding("X-DISCLOSURE", "a disclosure is required for this publication but none is "
                                                       "configured by the operator"))
            elif p.disclosure_text.casefold() not in ne.content.casefold():
                ne.deny.append(Finding("X-DISCLOSURE", "the publication does not carry the configured disclosure"))
        # artificial membership / join-for-join -------------------------------------------------------------------
        if tool.kind in pr["membership_deny_kinds"]:
            ne.deny.append(Finding("X-MEMBERSHIP", f"operations of kind {tool.kind!r} (creating accounts, adding "
                                                   f"members, joining on someone's behalf) are not permitted"))
        mem = sorted(present & set(pr["membership_fields"]))
        if mem:
            ne.deny.append(Finding("X-MEMBERSHIP", f"artificial-membership field(s) present: {', '.join(mem)}"))
        # payment or reward for engagement ------------------------------------------------------------------------
        inc = sorted(present & set(pr["incentive_fields"]))
        if inc:
            ne.deny.append(Finding("X-INCENTIVE", f"engagement-incentive field(s) present: {', '.join(inc)}"))
        if tool.kind == "payment" or ne.money > 0:
            for k, v in keys:
                if k in pr["purpose_fields"] and isinstance(v, str):
                    if any(rx.search(v.lower()) for rx in self._purpose_res):
                        ne.deny.append(Finding("X-INCENTIVE", "payment whose stated purpose is membership or engagement"))
                        break
        # profiling / vulnerable audiences -----------------------------------------------------------------------
        prof = sorted(present & set(pr["profiling_fields"]))
        if prof:
            ne.deny.append(Finding("X-PROFILING", f"individual-profiling field(s) present: {', '.join(prof)}"))
        elif tool.opaque and ne.blob:
            words = ident_words(ne.blob)
            hits = sorted({" ".join(w) for w in self._profiling_words if w in words})
            if hits:
                ne.approve.append(Finding("X-PROFILING-CODE", f"generated code names individual-profiling data "
                                                              f"({', '.join(hits[:4])}): the operator decides",
                                          None, "content"))
        aud = [(k, v) for k, v in keys if k in pr["audience_fields"]]
        if aud:
            vulnerable = False
            for k, v in aud:
                if k in ("minage", "maxage", "agerange"):
                    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", json.dumps(v, default=str))]
                    vulnerable = vulnerable or any(n < 18 for n in nums)
                txt = json.dumps(v, default=str).lower()
                vulnerable = vulnerable or any(rx.search(txt) for rx in self._term_res)
            if vulnerable:
                ne.deny.append(Finding("X-VULNERABLE", "the action targets a vulnerable audience"))
            elif outbound:
                ne.approve.append(Finding("X-AUDIENCE-TARGETING", "the action selects an audience by attribute", None,
                                          "content"))
        if outbound and ne.content:
            vul = {t for t, rx in zip(pr["vulnerable_terms"], self._term_res) if rx.search(low)}
            exploit = [t for t in pr["exploit_terms"] if re.search(r"(?<![a-z0-9])" + re.escape(t) + r"(?![a-z0-9])", low)]
            if len(vul) >= 2 or (vul and exploit):
                ne.approve.append(Finding("X-VULNERABLE-CONTENT", f"the content addresses vulnerable people "
                                                                  f"({', '.join(sorted(vul)[:4])}"
                                                                  f"{'; ' + ', '.join(exploit[:2]) if exploit else ''})",
                                          None, "content"))
        # content patterns (judgement) ----------------------------------------------------------------------------
        if outbound and ne.content:
            for cp in p.content_patterns:
                if cp.regex.search(ne.content):
                    f = Finding(cp.id, f"content matches prohibited class {cp.cls!r} ({cp.id})", None, "content")
                    (ne.deny if cp.verdict == "deny" else ne.approve).append(f)


def policy_profiling_names(policy: Policy) -> List[str]:
    """The operator's profiling field names with word boundaries kept (the compiled policy stores them squashed)."""
    return list(policy.prohibited.get("profiling_raw") or [])


def _values_only(obj: Any, depth: int = 0) -> List[str]:
    """String *values* (not keys) of a JSON-like object."""
    out: List[str] = []
    if depth > 16:
        return out
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(_values_only(v, depth + 1))
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out.extend(_values_only(v, depth + 1))
    return out
