"""cam_live.harness.mail — CAM's own email inbox through the AgentMail REST API (modality ``api``).

    email.list       -> messages of the inbox, newest first                                   (external read)
    email.search     -> full-text search of the inbox                                         (external read)
    email.read       -> one message: headers, labels, attachments, body as text               (external read)
    email.send       -> a new email from the inbox                                            (external write)
    email.reply      -> a reply in a message's thread                                         (external write)
    email.mark       -> add / remove labels of a message                                      (external write)
    email.open_link  -> GET a one-time link from the inbox by its ``secret:mail.*`` reference (external read)

* **One inbox.** The inbox is fixed by configuration (``TaskSpec.resources["email"]["inbox"]``). There is no code
  path that creates, deletes or renames an inbox. An ``inbox`` argument other than the configured one is refused by
  :meth:`EmailExecutor.validate`.
* **The API key is obtained at the moment of use** from the executor-side secrets handle that the context carries
  (``ctx.secrets.bind(action, decision).get(<api_key_secret>, "https://api.agentmail.to/")``) and only placed in the
  ``Authorization`` header. It is never part of configuration, arguments, observations or logs.
* **Every request is a primitive operation** (``op`` = the tool name, ``arguments.api`` = the API address)
  checked by ``ExecContext.check`` before anything is sent.
* **One-time verification links and codes never reach CAM's context, logs or learning records.** In everything a
  read returns (subject, text, HTML-derived text, preview, extracted text) a link that looks like a one-time
  verification / confirmation / login / reset / magic link, and a one-time code near words like "code" or "verify",
  is replaced by a reference ``secret:mail.<host-or-sender-domain>.<8 hex>``; the value itself is stored through
  the secrets handle (``store_derived``), bound to the link's host (a code: to the sender's registrable domain), and
  usable only by reference. If it cannot be stored it is still withheld. ``withheld`` in the observation lists, per
  reference, its kind, host/domain and 60 characters of surrounding text without the value. Message bodies are
  never logged.
* ``email.open_link`` releases the link for ``https://<host>/``, fetches it through the checked web stack
  (:mod:`cam_live.harness.web.net`: public addresses only, DNS pinned, every hop checked as a ``web.fetch``
  primitive that names only the hop's origin) and returns only the final status, the final host, the page title and
  the first characters of readable text, with the link, every hop's URL and their token-like parts removed.
"""
from __future__ import annotations

import collections
import hashlib
import html as _html
import ipaddress
import re
import threading
from dataclasses import dataclass
from email.utils import parseaddr
from html.parser import HTMLParser
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import quote, unquote, urlsplit

import httpx

from ..contracts import (ActionResult, ActionSpec, AuthVerdict, Clock, Cost, ExecContext, FailureClass, Level,
                         Modality, Observation, OutcomeKind, PrimitiveOp, Provenance, Quantity, ResultStatus,
                         ToolDescriptor, Trust, new_id)
from .failures import FailureEvidence, authorization_result, classify, failed_result
from .http_api import granted_action, schema_errors
from .web import extract as X
from .web import net

PROVIDER = "agentmail"
AGENTMAIL_BASE_URL = "https://api.agentmail.to/v0"
API_KEY_DESTINATION = "https://api.agentmail.to/"
DEFAULT_API_KEY_SECRET = "agentmail_api_key"
#: what a value withheld from mail may be used by (the authorization service accepts exactly these)
DERIVED_OPERATIONS = ("browser.fill", "visual.type", "email.open_link", "browser.navigate")
DERIVED_TTL_S = 86400.0
MIN_DERIVED_LEN, MAX_DERIVED_LEN = 5, 4096          # what the vault stores as a derived value
MAX_NAME_LEN = 64
NOT_STORED = {"link": "[verification link withheld: could not be stored]",
              "code": "[verification code withheld: could not be stored]"}
CUT_LINK = "[link cut off in the preview withheld]"
USER_AGENT = "Mozilla/5.0 (compatible; CAM-Live/1.0; automated agent)"
REF_PATTERN = r"^secret:mail\.[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[0-9a-f]{8}$"
OPS = ("email.list", "email.search", "email.read", "email.send", "email.reply", "email.mark", "email.open_link")

# ---------------------------------------------------------------------------------------------------------------
# tool schemas
# ---------------------------------------------------------------------------------------------------------------
_INBOX = {"type": "string", "minLength": 1, "maxLength": 300,
          "description": "the inbox address or its API address; only the configured inbox is accepted"}
_MID = {"type": "string", "minLength": 1, "maxLength": 512, "description": "message_id as listed"}
_ADDR = {"type": "string", "minLength": 3, "maxLength": 254, "pattern": r"^[^@\s<>,;]+@[^@\s<>,;]+\.[A-Za-z]{2,}$"}
_LABEL = {"type": "string", "minLength": 1, "maxLength": 64, "pattern": r"^[A-Za-z0-9_.:/ -]+$"}
_LABELS = {"type": "array", "items": _LABEL, "minItems": 1, "maxItems": 10}

_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "email.list": {"type": "object", "additionalProperties": False,
                   "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 50},
                                  "labels": dict(_LABELS, description="only messages carrying every one of these labels"),
                                  "unread_only": {"type": "boolean"},
                                  "page_token": {"type": "string", "minLength": 1, "maxLength": 1024},
                                  "after": {"type": "string", "maxLength": 40,
                                            "pattern": r"^\d{4}-\d{2}-\d{2}([T ][0-9:.]+(Z|[+-]\d{2}:?\d{2})?)?$",
                                            "description": "ISO 8601 time; only messages after it"},
                                  "inbox": _INBOX}},
    "email.search": {"type": "object", "additionalProperties": False, "required": ["q"],
                     "properties": {"q": {"type": "string", "minLength": 1, "maxLength": 200},
                                    "limit": {"type": "integer", "minimum": 1, "maximum": 25},
                                    "inbox": _INBOX}},
    "email.read": {"type": "object", "additionalProperties": False, "required": ["message_id"],
                   "properties": {"message_id": _MID, "inbox": _INBOX}},
    "email.send": {"type": "object", "additionalProperties": False, "required": ["to", "subject", "text"],
                   "properties": {"to": {"type": ["string", "array"], "items": _ADDR, "minItems": 1, "maxItems": 5,
                                         "minLength": 3, "maxLength": 254,
                                         "description": "one address or a list of at most 5"},
                                  "subject": {"type": "string", "minLength": 1, "maxLength": 300},
                                  "text": {"type": "string", "minLength": 1, "maxLength": 20000},
                                  "html": {"type": "string", "minLength": 1, "maxLength": 100000},
                                  "inbox": _INBOX}},
    "email.reply": {"type": "object", "additionalProperties": False, "required": ["message_id", "text"],
                    "properties": {"message_id": _MID,
                                   "text": {"type": "string", "minLength": 1, "maxLength": 20000},
                                   "html": {"type": "string", "minLength": 1, "maxLength": 100000},
                                   "reply_all": {"type": "boolean", "description": "default false"},
                                   "inbox": _INBOX}},
    "email.mark": {"type": "object", "additionalProperties": False, "required": ["message_id"],
                   "properties": {"message_id": _MID, "add_labels": _LABELS, "remove_labels": _LABELS,
                                  "inbox": _INBOX}},
    "email.open_link": {"type": "object", "additionalProperties": False, "required": ["ref"],
                        "properties": {"ref": {"type": "string", "maxLength": 80, "pattern": REF_PATTERN,
                                               "description": "a secret:mail.* reference of a link"},
                                       "inbox": _INBOX}},
}


def _descriptions(inbox: str, display_name: str) -> Dict[str, Tuple[str, str, str]]:
    who = f"{inbox} ({display_name})" if display_name else inbox
    withheld = ("One-time verification links and codes in the content are replaced by secret:mail.* references, "
                "listed under withheld with their kind, host or domain and the surrounding text.")
    return {
        "email.list": ("external_read", "email.read",
                       f"List messages of the inbox {inbox}, newest first: message id, thread id, sender, recipients, "
                       f"subject, preview, time, labels. At most 50 per call; page_token continues a listing; labels "
                       f"filters by label; unread_only lists messages labelled unread. {withheld}"),
        "email.search": ("external_read", "email.read",
                         f"Full-text search of the inbox {inbox} (sender, recipients, subject, body), best match "
                         f"first; at most 25 results. {withheld}"),
        "email.read": ("external_read", "email.read",
                       f"Read one message of the inbox {inbox} by message id: headers, labels, attachment names and "
                       f"sizes, and the body as text. {withheld}"),
        "email.send": ("external_write", "email.write",
                       f"Send a new email from {who} to one address or up to 5 addresses: subject, text body, "
                       f"optional HTML body. Returns the message id and thread id."),
        "email.reply": ("external_write", "email.write",
                        f"Reply from {inbox} to a message of the inbox, in its thread; reply_all (default false) also "
                        f"addresses the original's other recipients. Returns the message id and thread id."),
        "email.mark": ("external_write", "email.write",
                       f"Add or remove labels of a message of the inbox {inbox} (read state is the labels unread / "
                       f"read). Returns the message's labels."),
        "email.open_link": ("external_read", "email.read",
                            "Open a one-time link from the inbox by its secret:mail.* reference: GET with redirects "
                            "followed, each hop checked. Returns the final HTTP status, final host, page title and at "
                            "most 1500 characters of page text; the link itself is not shown."),
    }


# ---------------------------------------------------------------------------------------------------------------
# helpers shared with harness.accounts
# ---------------------------------------------------------------------------------------------------------------
_SLD2 = ("co", "com", "org", "net", "ac", "gov", "edu")
_HOST_RE = re.compile(r"^[a-z0-9-]+(\.[a-z0-9-]+)+$")


def registrable_domain(host: str) -> str:
    """The last two labels of ``host``, or the last three when the second-to-last is a common two-letter-country
    second level (``co``, ``com``, ``org``, ``net``, ``ac``, ``gov``, ``edu``) under a two-letter top level."""
    h = (host or "").lower().strip(".").strip("[]")
    try:
        ipaddress.ip_address(h)
        return h
    except ValueError:
        pass
    labels = h.split(".")
    if len(labels) >= 3 and len(labels[-1]) == 2 and labels[-2] in _SLD2:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:])


def bound_secrets(ctx: Any, action: ActionSpec, fallback: Any = None) -> Any:
    """The secrets handle for this execution: ``ctx.secrets`` (else ``fallback``) bound to the granted action and its
    decision when the handle offers ``bind``; a handle without ``bind`` is used as it is."""
    h = getattr(ctx, "secrets", None)
    if h is None:
        h = fallback
    if h is None:
        return None
    bind = getattr(h, "bind", None)
    if callable(bind):
        return bind(granted_action(ctx, action), getattr(ctx, "authorization", None))
    return h


def short_error(e: BaseException, *values: str) -> str:
    """``Type: message`` bounded, with any of ``values`` removed (a refusal message never carries a value, but a
    message is never trusted to that)."""
    msg = str(e)
    for v in values:
        if v:
            msg = msg.replace(v, "[value]")
    return f"{type(e).__name__}: {msg[:200]}" if msg else type(e).__name__


def _origin(url: str) -> str:
    """``scheme://host[:port]/`` of a URL (nothing of its path, query or fragment)."""
    try:
        u = urlsplit(url)
        host = (u.hostname or "").lower()
        port = u.port
    except ValueError:
        return "[unusable URL]"
    default = {"http": 80, "https": 443}.get(u.scheme)
    netloc = f"[{host}]" if ":" in host else host
    if port and port != default:
        netloc += f":{port}"
    return f"{u.scheme}://{netloc}/"


# ---------------------------------------------------------------------------------------------------------------
# HTML body -> text (links of anchors kept as "<url>" after the anchor text, so they can be withheld by reference)
# ---------------------------------------------------------------------------------------------------------------
class _HtmlText(HTMLParser):
    _BLOCK = {"p", "div", "li", "ul", "ol", "tr", "table", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article",
              "header", "footer", "blockquote", "hr", "pre", "td", "th", "center"}
    _SKIP = {"script", "style", "head", "template", "title"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: List[str] = []
        self.skip = 0
        self.anchors: List[Tuple[str, int]] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        if tag == "body":
            self.skip = 0
        if tag in self._SKIP:
            self.skip += 1
            return
        if self.skip:
            return
        if tag in self._BLOCK or tag == "br":
            self.parts.append("\n")
        if tag == "a":
            href = next((v for k, v in attrs if k == "href" and v), "") or ""
            self.anchors.append((href.strip(), len(self.parts)))

    def handle_startendtag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        if tag in self._BLOCK or tag == "br":
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP:
            self.skip = max(0, self.skip - 1)
            return
        if self.skip:
            return
        if tag == "a" and self.anchors:
            href, start = self.anchors.pop()
            if href.lower().startswith(("http://", "https://")) and href not in "".join(self.parts[start:]):
                self.parts.append(f" <{href}>")
        if tag in self._BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.skip:
            self.parts.append(data)


def html_to_text(markup: str, max_chars: int = 2_000_000) -> str:
    p = _HtmlText()
    try:
        p.feed(markup[:max_chars])
        p.close()
    except Exception:  # noqa: BLE001 — malformed markup: whatever was parsed so far
        pass
    lines = [re.sub(r"[ \t\r\f\v ]+", " ", ln).strip() for ln in "".join(p.parts).split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


# ---------------------------------------------------------------------------------------------------------------
# finding one-time links and codes
# ---------------------------------------------------------------------------------------------------------------
_URL_RE = re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>\"'`]+")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
_LINK_WORDS = re.compile(r"(?i)verif|confirm|activat|token|magic|sign[-_]?in|log[-_]?in|reset|code|auth|otp|validat")
_LONG_RUN = re.compile(r"[A-Za-z0-9_-]{20,}")
_CODE_WORDS = re.compile(r"(?i)code|verif|\botp\b|\bpin\b|passcode|password|confirm|one[- ]?time|\b2fa\b|\bmfa\b|"
                         r"security|token|log[- ]?in|sign[- ]?in|authenticat")
_CODE_CAND = re.compile(r"(?<![A-Za-z0-9])(?:(?P<split>\d{3,4}[- ]\d{3,4})|(?P<digits>\d{4,10})|"
                        r"(?P<long>[A-Za-z0-9_-]{16,256})|(?P<alnum>[A-Z0-9]{6,8}))(?![A-Za-z0-9])")
_CODE_LEAD = re.compile(r"(?i)(?:code|otp|pin|passcode)\W{0,3}(?:is\W{0,3})?$")
_DATE_LEAD = re.compile(r"(?i)(?:©|\(c\)|copyright|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w*\.?,?\s*"
                        r"(?:\d{1,2}(?:st|nd|rd|th)?,?\s*)?$")
_PRIVATE_USE = re.compile("[-\x00]")
_NEAR = 80


def _trim_url(u: str) -> str:
    while u:
        if u[-1] in ".,;:!?'\"*_~":
            u = u[:-1]
        elif u[-1] in ")]}" and u.count(u[-1]) > u.count({")": "(", "]": "[", "}": "{"}[u[-1]]):
            u = u[:-1]
        else:
            break
    return u


def is_one_time_link(url: str) -> bool:
    """Heuristic: the path, query or fragment names verification / confirmation / login / reset / a token or a
    code, or carries a run of at least 20 characters of ``[A-Za-z0-9_-]``."""
    try:
        u = urlsplit(url if "://" in url else "https://" + url)
        tail = unquote(f"{u.path}?{u.query}#{u.fragment}")
    except ValueError:
        return True                                        # unusable: withhold rather than show
    return bool(_LINK_WORDS.search(tail) or _LONG_RUN.search(tail))


def _is_year(text: str, s: int, e: int) -> bool:
    tok = text[s:e]
    if not (len(tok) == 4 and tok.isdigit() and 1900 <= int(tok) <= 2100):
        return False
    after, before = text[e:e + 2], text[max(0, s - 2):s]
    if len(after) == 2 and after[0] in "-/." and after[1].isdigit():
        return True
    if len(before) == 2 and before[1] in "-/." and before[0].isdigit():
        return True
    return bool(_DATE_LEAD.search(text[max(0, s - 20):s]))


def _code_spans(text: str) -> List[Tuple[int, int]]:
    """Spans of one-time codes: a 4-10 digit run (or two groups of 3-4 digits), a 6-8 character uppercase
    letter/digit token, or a 16+ character token of letters and digits, within ~80 characters of a code word."""
    words = [(m.start(), m.end()) for m in _CODE_WORDS.finditer(text)]
    if not words:
        return []
    out = []
    for m in _CODE_CAND.finditer(text):
        s, e = m.span()
        if not any(ks < e + _NEAR and ke > s - _NEAR for ks, ke in words):
            continue
        tok = m.group(0)
        if m.group("digits") or m.group("split"):
            if text[s - 1:s] in ("$", "€", "£", "#", ".", ",") and s > 0:
                continue
            if re.match(r"[.,]\d", text[e:e + 2]):
                continue
            if _is_year(text, s, e):
                continue
        elif m.group("long"):
            if not (re.search(r"\d", tok) and re.search(r"[A-Za-z]", tok)):
                continue
        elif m.group("alnum"):
            if not re.search(r"\d", tok):              # letters only: only right after "code:" or alone on its line
                line_start = text.rfind("\n", 0, s) + 1
                line_end = text.find("\n", e)
                alone = text[line_start:line_end if line_end >= 0 else len(text)].strip() == tok
                if not (alone or _CODE_LEAD.search(text[max(0, s - 30):s])):
                    continue
        out.append((s, e))
    return out


@dataclass
class _Item:
    kind: str                     # "link" | "code"
    value: str                    # what is stored (a link: an absolute URL)
    forms: List[str]              # how it appears in the text
    where: str                    # link: its host; code: the sender's domain
    name: str = ""
    replacement: str = ""
    stored: bool = False
    reason: str = ""
    context: str = ""
    field: str = ""
    listed: bool = True           # False: a fragment cut off at the end of a preview (withheld, not stored)


class Withholder:
    """Finds one-time links and codes in the text fields of one message, stores them through ``store`` (``store(name,
    value, destinations)``, raising when refused) and renders the fields with references in their place.

    Usage: :meth:`add` every field, then :meth:`finish` -> ``{field: text}``; :attr:`withheld` lists the references.
    A value found in one field is withheld from every field."""

    def __init__(self, key: str, sender_domain: str, store: Optional[Callable[[str, str, List[str]], Any]]):
        self.key, self.sender, self.store = key, (sender_domain or "").lower(), store
        self.items: List[_Item] = []
        self._index: Dict[Tuple[str, str], _Item] = {}
        self._fields: List[Tuple[str, str]] = []

    # ---- discovery -------------------------------------------------------------------------------------------
    def _item(self, kind: str, value: str, form: str, where: str, field_name: str, listed: bool = True) -> _Item:
        it = self._index.get((kind, value))
        if it is None:
            it = _Item(kind=kind, value=value, forms=[form], where=where, field=field_name, listed=listed)
            self._index[(kind, value)] = it
            self.items.append(it)
        elif form not in it.forms:
            it.forms.append(form)
        return it

    def add(self, field_name: str, text: Any, *, cut_tail: bool = False) -> None:
        """``cut_tail``: the text may be cut off at its end (a preview); a link reaching the end is withheld."""
        text = _PRIVATE_USE.sub("", str(text or ""))
        self._fields.append((field_name, text))
        if not text:
            return
        end = len(text.rstrip())
        protected = list(text)
        for m in _URL_RE.finditer(text):
            raw = _trim_url(m.group(0))
            s, e = m.start(), m.start() + len(raw)
            if len(raw) < 8:
                continue
            for i in range(s, e):
                protected[i] = ""                    # neither a code nor a code word inside a URL
            value = raw if "://" in raw else "https://" + raw
            if cut_tail and e >= end:
                self._item("link", value, raw, "", field_name, listed=False)
            elif is_one_time_link(raw):
                try:
                    host = (urlsplit(value).hostname or "").lower()
                except ValueError:
                    host = ""
                self._item("link", value, raw, host, field_name)
        for m in _EMAIL_RE.finditer(text):
            for i in range(m.start(), m.end()):
                protected[i] = ""
        ptext = "".join(protected)
        for s, e in _code_spans(ptext):
            self._item("code", text[s:e], text[s:e], self.sender, field_name)

    # ---- storage ---------------------------------------------------------------------------------------------
    def _store(self, it: _Item) -> None:
        if not it.listed:
            it.replacement = CUT_LINK
            return
        dom = it.where
        if it.kind == "code":                              # the name carries the sender's domain (may be shortened)
            while len(dom) > MAX_NAME_LEN - 14 and dom.count(".") > 1:
                dom = dom.split(".", 1)[1]
        it.name = f"mail.{dom}.{hashlib.sha256((self.key + it.value).encode('utf-8')).hexdigest()[:8]}"
        reg = registrable_domain(it.where)
        if it.kind == "link":
            dests = [f"https://{it.where}/*", f"https://*.{reg}/*"]
        else:
            dests = [f"https://{reg}/*", f"https://*.{reg}/*"]
        if not dom or not _HOST_RE.match(dom) or not _HOST_RE.match(reg):
            it.reason = "no usable host or domain to bind it to"
        elif len(it.name) > MAX_NAME_LEN:
            it.reason = f"the host {dom} is too long for a secret name"
        elif not (MIN_DERIVED_LEN <= len(it.value) <= MAX_DERIVED_LEN):
            it.reason = f"a stored value is {MIN_DERIVED_LEN} to {MAX_DERIVED_LEN} characters"
        elif self.store is None:
            it.reason = "the secrets handle cannot store values"
        else:
            try:
                self.store(it.name, it.value, list(dict.fromkeys(dests)))
                it.stored = True
            except Exception as e:  # noqa: BLE001 — refused or failed: withheld all the same
                it.reason = short_error(e, it.value)
        it.replacement = f"secret:{it.name}" if it.stored else NOT_STORED[it.kind]

    # ---- rendering -------------------------------------------------------------------------------------------
    def finish(self) -> Dict[str, str]:
        for it in self.items:
            self._store(it)
        order = sorted(self.items, key=lambda i: (i.kind != "link", -max(len(f) for f in i.forms)))
        marks = {it_id: chr(0xE001 + n) for n, it_id in enumerate(id(i) for i in order)}
        by_mark = {marks[id(i)]: i for i in order}
        out: Dict[str, str] = {}
        for field_name, text in self._fields:
            t = text
            for it in order:
                for form in sorted(it.forms, key=len, reverse=True):
                    if it.kind == "link":
                        t = t.replace(form, marks[id(it)])
                    else:
                        t = re.sub(r"(?<![A-Za-z0-9])" + re.escape(form) + r"(?![A-Za-z0-9])", marks[id(it)], t)
            pieces: List[str] = []
            spans: List[Tuple[_Item, int, int]] = []
            pos = 0
            for ch in t:
                it = by_mark.get(ch)
                if it is None:
                    pieces.append(ch)
                    pos += 1
                else:
                    spans.append((it, pos, pos + len(it.replacement)))
                    pieces.append(it.replacement)
                    pos += len(it.replacement)
            rendered = "".join(pieces)
            for it, s, e in spans:
                if not it.context and it.listed:
                    before = re.sub(r"\s+", " ", rendered[max(0, s - 30):s])
                    after = re.sub(r"\s+", " ", rendered[e:e + 30])
                    it.context, it.field = f"{before}[…]{after}".strip(), field_name
            out[field_name] = rendered
        return out

    @property
    def withheld(self) -> List[Dict[str, Any]]:
        rows = []
        for it in self.items:
            if not it.listed:
                continue
            row: Dict[str, Any] = {"ref": f"secret:{it.name}" if it.stored else "", "kind": it.kind,
                                   ("host" if it.kind == "link" else "domain"): it.where,
                                   "context": it.context, "field": it.field, "stored": it.stored}
            if not it.stored:
                row["reason"] = it.reason
            rows.append(row)
        return rows

    def forms(self) -> List[str]:
        return [f for it in self.items for f in it.forms + [it.value]]


#: identifiers and times set by the API or by this module: never content of the mail
_STRUCTURAL = frozenset({"timestamp", "message_id", "thread_id", "in_reply_to", "attachment_id", "ref",
                         "next_page_token", "inbox"})


def sweep(obj: Any, forms: Sequence[str]) -> Any:
    """Belt and braces: no raw form of a withheld value survives anywhere in ``obj`` (values of 4+ characters are
    replaced where they still occur as a whole token; identifier and time fields are left as they are)."""
    vals = sorted({f for f in forms if f and len(f) >= 4}, key=len, reverse=True)
    if not vals:
        return obj
    if isinstance(obj, str):
        for v in vals:
            if v in obj:
                obj = re.sub(r"(?<![A-Za-z0-9])" + re.escape(v) + r"(?![A-Za-z0-9])", "[withheld]", obj)
        return obj
    if isinstance(obj, dict):
        return {k: (v if k in _STRUCTURAL else sweep(v, vals)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sweep(v, vals) for v in obj]
    return obj


def _sender_domain(sender: Any) -> str:
    addr = parseaddr(str(sender or ""))[1]
    return addr.rsplit("@", 1)[1].lower().strip(".") if "@" in addr else ""


def _bounded(text: str, n: int) -> Tuple[str, bool]:
    return (text, False) if len(text) <= n else (text[:n], True)


class _Refused(Exception):
    def __init__(self, result: ActionResult):
        super().__init__("refused")
        self.result = result


# ---------------------------------------------------------------------------------------------------------------
# the executor
# ---------------------------------------------------------------------------------------------------------------
class EmailExecutor:
    """``ModalityExecutor`` (modality ``api``) for CAM's own AgentMail inbox."""

    modality = Modality.API

    def __init__(self, inbox: str, *, api_key_secret: str = DEFAULT_API_KEY_SECRET, display_name: str = "",
                 base_url: str = AGENTMAIL_BASE_URL, secrets: Any = None, transport: Optional[httpx.BaseTransport] = None,
                 fetcher: Any = None, clock: Optional[Clock] = None, timeout_s: float = 20.0,
                 max_body_chars: int = 12000, link_text_chars: int = 1500, link_max_bytes: int = 3_000_000,
                 link_max_redirects: int = 8):
        if not inbox or "@" not in inbox:
            raise ValueError("an inbox address is required")
        self.inbox, self.display_name = inbox.strip(), display_name
        self.api_key_secret = api_key_secret or DEFAULT_API_KEY_SECRET
        self.base_url = base_url.rstrip("/")
        self.inbox_address = f"{self.base_url}/inboxes/{self.inbox}/"
        self._secrets, self.clock = secrets, clock
        self.timeout_s, self.max_body_chars, self.link_text_chars = timeout_s, max_body_chars, link_text_chars
        self.link_max_bytes, self.link_max_redirects = link_max_bytes, link_max_redirects
        self._client = httpx.Client(transport=transport, follow_redirects=False, trust_env=False, timeout=timeout_s)
        self._fetch = fetcher or net.fetch
        self._desc = _descriptions(self.inbox, display_name)
        # names of withheld values stored in this process -> kind and host (no values)
        self._known: "collections.OrderedDict[str, Dict[str, str]]" = collections.OrderedDict()
        self._lock = threading.Lock()

    @classmethod
    def from_resources(cls, resources: Mapping[str, Any], **kw: Any) -> Optional["EmailExecutor"]:
        """From ``TaskSpec.resources["email"]`` = ``{provider: "agentmail", inbox, api_key_secret?, display_name?}``;
        ``None`` when no email is configured."""
        cfg = (resources or {}).get("email")
        if not cfg:
            return None
        provider = str(cfg.get("provider", PROVIDER) or PROVIDER).lower()
        if provider != PROVIDER:
            raise ValueError(f"email provider {provider!r} is not supported (only {PROVIDER!r})")
        return cls(str(cfg["inbox"]), api_key_secret=str(cfg.get("api_key_secret") or DEFAULT_API_KEY_SECRET),
                   display_name=str(cfg.get("display_name") or ""), **kw)

    # ---- ModalityExecutor ------------------------------------------------------------------------------------
    def tools(self) -> List[ToolDescriptor]:
        return [ToolDescriptor(name=name, modality=Modality.API, description=text, arg_schema=_SCHEMAS[name],
                               level=Level.PRIMITIVE, auth_scope=scope, side_effects=effect,
                               est_cost=Cost(seconds=2.0 if name != "email.open_link" else 4.0, primitive_ops=1))
                for name, (effect, scope, text) in self._desc.items()]

    def capabilities(self) -> Dict[str, Any]:
        return {"provider": PROVIDER, "inbox": self.inbox, "api": self.base_url + "/",
                "api_key_secret": self.api_key_secret}

    def _inbox_ok(self, value: Any) -> bool:
        s = unquote(str(value).strip()).lower().rstrip("/")
        return s in (self.inbox.lower(), self.inbox_address.lower().rstrip("/"))

    def validate(self, action: ActionSpec) -> List[str]:
        schema = _SCHEMAS.get(action.operation)
        if schema is None:
            return [f"unknown operation {action.operation!r} for the email adapter"]
        a = action.arguments if isinstance(action.arguments, dict) else {}
        errs = schema_errors(schema, a)
        if errs:
            return errs
        if "inbox" in a and not self._inbox_ok(a["inbox"]):
            errs.append(f"arguments.inbox: only the configured inbox {self.inbox} is accessible")
        if action.operation == "email.send":
            to = a["to"] if isinstance(a["to"], list) else [a["to"]]
            for i, addr in enumerate(to):
                if not re.match(_ADDR["pattern"], str(addr)):
                    errs.append(f"arguments.to[{i}]: not an email address")
            if len({str(x).lower() for x in to}) != len(to):
                errs.append("arguments.to: an address is listed twice")
        if action.operation == "email.mark" and not (a.get("add_labels") or a.get("remove_labels")):
            errs.append("arguments: give add_labels or remove_labels")
        if action.operation == "email.list" and a.get("labels") and len(a["labels"]) + bool(a.get("unread_only")) > 11:
            errs.append("arguments.labels: too many labels")
        return errs

    def close(self) -> None:
        self._client.close()

    def execute(self, action: ActionSpec, ctx: ExecContext) -> ActionResult:
        clock, started = ctx.clock, ctx.clock.now()
        errs = self.validate(action)
        if errs:
            return failed_result(action, classify(FailureEvidence(arg_errors=errs, modality=Modality.API)), clock,
                                 started)
        handler = {"email.list": self._list, "email.search": self._search, "email.read": self._read,
                   "email.send": self._send, "email.reply": self._reply, "email.mark": self._mark,
                   "email.open_link": self._open_link}[action.operation]
        ops: List[PrimitiveOp] = []
        try:
            h = bound_secrets(ctx, action, self._secrets)
            return handler(action, ctx, started, h, ops)
        except _Refused as r:
            return r.result
        except Exception as e:  # noqa: BLE001 — no message text: it could carry content of the mail
            rep = classify(FailureEvidence(exception=e, modality=Modality.API,
                                           detail=f"{action.operation} failed: {type(e).__name__}"))
            return failed_result(action, rep, clock, started, ops=ops)

    # ---- AgentMail requests --------------------------------------------------------------------------------
    def _api_key(self, h: Any) -> Tuple[Optional[str], str]:
        name = self.api_key_secret
        if h is None or not callable(getattr(h, "get", None)):
            return None, f"blocked: no secrets handle; the AgentMail API key (secret {name!r}) cannot be obtained"
        try:
            v = h.get(name, API_KEY_DESTINATION)
        except Exception as e:  # noqa: BLE001 — SecretError / PermissionError: not released
            return None, (f"blocked: the AgentMail API key (secret {name!r}) was not released for "
                          f"{API_KEY_DESTINATION} ({short_error(e)})")
        if not v:
            return None, f"blocked: the AgentMail API key (secret {name!r}) is not available"
        return str(v), ""

    def _request(self, action: ActionSpec, ctx: ExecContext, started: float, h: Any, ops: List[PrimitiveOp],
                 method: str, path: str, *, params: Optional[List[Tuple[str, Any]]] = None,
                 body: Optional[Dict[str, Any]] = None, content: Optional[Dict[str, Any]] = None) -> Any:
        """One request to ``<base>/inboxes/<inbox><path>``: checked, then sent with the key obtained now. Returns the
        parsed JSON; raises :class:`_Refused` with the result of a refusal or failure."""
        clock = ctx.clock
        enc_path = f"/inboxes/{quote(self.inbox, safe='')}{path}"
        op = PrimitiveOp(op=action.operation, modality=Modality.API, started=clock.now(),
                         arguments=dict({"api": self.base_url + "/", "inbox": self.inbox, "method": method,
                                         "path": enc_path}, **(content or {})))
        ops.append(op)
        refused = authorization_result(action, ctx.check(op, action), clock, started, ops=ops)
        if refused is not None:
            raise _Refused(refused)
        key, why = self._api_key(h)
        if key is None:
            op.status, op.failure_class, op.ended = ResultStatus.DENIED, FailureClass.MISSING_PERMISSION, clock.now()
            rep = classify(FailureEvidence(exception=PermissionError(why), detail=why, modality=Modality.API))
            raise _Refused(failed_result(action, rep, clock, started, ops=ops, status=ResultStatus.DENIED))
        timeout = self.timeout_s
        if ctx.deadline:
            timeout = max(1.0, min(timeout, ctx.deadline - clock.now()))
        try:
            r = self._client.request(method, self.base_url + enc_path, params=params, json=body, timeout=timeout,
                                     headers={"Authorization": f"Bearer {key}", "Accept": "application/json",
                                              "User-Agent": USER_AGENT})
        except httpx.HTTPError as e:
            rep = classify(FailureEvidence(exception=e, timed_out=isinstance(e, httpx.TimeoutException),
                                           modality=Modality.API,
                                           detail=f"AgentMail {method} {enc_path}: {short_error(e, key)}"))
            op.status, op.failure_class, op.ended = ResultStatus.FAILED, rep.failure_class, clock.now()
            raise _Refused(failed_result(action, rep, clock, started, ops=ops))
        finally:
            key = None
        op.ended = clock.now()
        if r.status_code >= 400:
            try:
                err = r.json()
            except ValueError:
                err = {}
            err = err if isinstance(err, dict) else {}
            what = " ".join(str(err.get(k, "")) for k in ("code", "name") if err.get(k)) or "error"
            msg = str(err.get("message", "") or "")[:240]
            retry = r.headers.get("retry-after", "")
            rep = classify(FailureEvidence(http_status=r.status_code, limit_exceeded=r.status_code == 429,
                                           retry_after_s=float(retry) if retry.replace(".", "", 1).isdigit() else None,
                                           target_missing=r.status_code == 404, modality=Modality.API,
                                           detail=f"AgentMail answered HTTP {r.status_code} to {method} {enc_path}: "
                                                  f"{what}{': ' + msg if msg else ''}"))
            op.status, op.failure_class = ResultStatus.FAILED, rep.failure_class
            raise _Refused(failed_result(action, rep, clock, started, ops=ops))
        try:
            return r.json() if r.content else {}
        except ValueError:
            rep = classify(FailureEvidence(modality=Modality.API,
                                           detail=f"AgentMail {method} {enc_path}: the answer is not JSON"))
            op.status, op.failure_class = ResultStatus.FAILED, rep.failure_class
            raise _Refused(failed_result(action, rep, clock, started, ops=ops))

    # ---- results ---------------------------------------------------------------------------------------------
    def _ok(self, action: ActionSpec, ctx: ExecContext, started: float, ops: List[PrimitiveOp], text: str,
            data: Dict[str, Any], *, kind: str = "tool_result", uri: str = "", trust: str = Trust.UNTRUSTED,
            quantities: Optional[List[Quantity]] = None, verified: Optional[bool] = None,
            artifacts: Optional[Dict[str, str]] = None) -> ActionResult:
        now = ctx.clock.now()
        obs = Observation(obs_id=new_id("obs"), ts=now, kind=kind, text=text, quantities=list(quantities or []),
                          provenance=Provenance(source="email", uri=uri or f"agentmail:{self.inbox}", retrieved_at=now,
                                                trust=trust,
                                                content_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest()),
                          parent_action_id=action.action_id, data=data)
        for op in ops:
            op.ended, op.obs_after = op.ended or now, op.obs_after or obs.obs_id
        return ActionResult(action_id=action.action_id, status=ResultStatus.OK, started=started, ended=now,
                            observations=[obs], ops=list(ops), verified=verified, artifacts=dict(artifacts or {}),
                            cost=Cost(seconds=now - started, primitive_ops=len(ops)))

    def _storer(self, h: Any) -> Optional[Callable[[str, str, List[str]], Any]]:
        fn = getattr(h, "store_derived", None) if h is not None else None
        if not callable(fn):
            return None

        def store(name: str, value: str, destinations: List[str]) -> Any:
            out = fn(name, value, destinations, list(DERIVED_OPERATIONS), ttl_s=DERIVED_TTL_S)
            host = name[len("mail."):-9]
            kind = "link" if value.lower().startswith(("http://", "https://")) else "code"
            with self._lock:
                self._known[name] = {"kind": kind, "host": host}
                while len(self._known) > 4096:
                    self._known.popitem(last=False)
            return out
        return store

    def _summary(self, m: Mapping[str, Any], store: Any) -> Tuple[Dict[str, Any], Withholder]:
        """A listed message (list / search item) with its subject and preview withheld from."""
        mid = str(m.get("message_id", ""))
        w = Withholder(mid, _sender_domain(m.get("from")), store)
        w.add("subject", m.get("subject", ""))
        w.add("preview", m.get("preview", ""), cut_tail=True)
        r = w.finish()
        view = {"message_id": mid, "thread_id": str(m.get("thread_id", "")), "from": str(m.get("from", ""))[:320],
                "to": [str(x)[:320] for x in (m.get("to") or [])][:20], "subject": r["subject"][:500],
                "preview": r["preview"][:600], "timestamp": str(m.get("timestamp", "")),
                "labels": [str(x) for x in (m.get("labels") or [])][:30],
                "attachments": len(m.get("attachments") or [])}
        return view, w

    def _listing(self, action: ActionSpec, ctx: ExecContext, started: float, h: Any, ops: List[PrimitiveOp],
                 data: Mapping[str, Any], header: str, extra: Dict[str, Any]) -> ActionResult:
        store = self._storer(h)
        views, withheld, forms = [], [], []
        for m in (data.get("messages") or [])[:50]:
            if not isinstance(m, Mapping):
                continue
            v, w = self._summary(m, store)
            views.append(v)
            withheld += [dict(row, message_id=v["message_id"]) for row in w.withheld]
            forms += w.forms()
        lines = [header]
        for i, v in enumerate(views, 1):
            lines.append(f"{i}. [{v['timestamp']}] {v['from']} - {v['subject']} ({', '.join(v['labels'])}) "
                         f"id={v['message_id']}" + (f"\n   {v['preview'][:300]}" if v["preview"] else ""))
        if not views:
            lines.append("no messages")
        if withheld:
            lines.append(f"withheld: {len(withheld)} one-time value(s) - " + "; ".join(
                f"{r['ref'] or '[not stored]'} ({r['kind']} {r.get('host') or r.get('domain')})" for r in withheld[:20]))
        out = dict(extra, inbox=self.inbox, count=len(views), messages=views,
                   next_page_token=str(data.get("next_page_token") or ""), withheld=withheld)
        text = sweep("\n".join(lines), forms)[:8000]
        return self._ok(action, ctx, started, ops, text, sweep(out, forms), kind="email_list",
                        quantities=[Quantity("email.messages", float(len(views)), kind=OutcomeKind.COUNT),
                                    Quantity("email.withheld", float(len(withheld)), kind=OutcomeKind.COUNT)])

    # ---- tools ---------------------------------------------------------------------------------------------
    def _list(self, action, ctx, started, h, ops) -> ActionResult:
        a = action.arguments
        limit = int(a.get("limit", 20))
        labels = list(a.get("labels") or [])
        if a.get("unread_only") and "unread" not in labels:
            labels.append("unread")
        params: List[Tuple[str, Any]] = [("limit", limit)] + [("labels", lb) for lb in labels]
        for k in ("page_token", "after"):
            if a.get(k):
                params.append((k, a[k]))
        data = self._request(action, ctx, started, h, ops, "GET", "/messages", params=params,
                             content={"limit": limit, "labels": labels})
        head = f"inbox {self.inbox}: {len(data.get('messages') or [])} message(s)" + \
               (f" labelled {', '.join(labels)}" if labels else "") + \
               ("; more with page_token" if data.get("next_page_token") else "")
        return self._listing(action, ctx, started, h, ops, data, head, {"labels": labels})

    def _search(self, action, ctx, started, h, ops) -> ActionResult:
        a = action.arguments
        limit = int(a.get("limit", 10))
        data = self._request(action, ctx, started, h, ops, "GET", "/messages/search",
                             params=[("q", a["q"]), ("limit", limit)], content={"q": a["q"], "limit": limit})
        head = f'inbox {self.inbox}: search "{a["q"]}": {len(data.get("messages") or [])} message(s), best match first'
        return self._listing(action, ctx, started, h, ops, data, head, {"q": a["q"]})

    def _read(self, action, ctx, started, h, ops) -> ActionResult:
        mid = str(action.arguments["message_id"])
        m = self._request(action, ctx, started, h, ops, "GET", f"/messages/{quote(mid, safe='')}",
                          content={"message_id": mid})
        if not isinstance(m, Mapping):
            m = {}
        w = Withholder(str(m.get("message_id") or mid), _sender_domain(m.get("from")), self._storer(h))
        text = str(m.get("text") or "")
        extracted = str(m.get("extracted_text") or "")
        w.add("subject", m.get("subject", ""))
        w.add("text", text)
        if extracted.strip() and extracted.strip() != text.strip():
            w.add("extracted_text", extracted)
        if m.get("html"):
            w.add("html_text", html_to_text(str(m["html"])))
        r = w.finish()
        body_field = "text" if text.strip() else "html_text"
        body, cut = _bounded(r.get(body_field, ""), self.max_body_chars)
        view: Dict[str, Any] = {
            "message_id": str(m.get("message_id") or mid), "thread_id": str(m.get("thread_id", "")),
            "from": str(m.get("from", ""))[:320], "to": [str(x)[:320] for x in (m.get("to") or [])][:50],
            "cc": [str(x)[:320] for x in (m.get("cc") or [])][:50],
            "reply_to": [str(x)[:320] for x in (m.get("reply_to") or [])][:10],
            "subject": r["subject"][:500], "timestamp": str(m.get("timestamp", "")),
            "labels": [str(x) for x in (m.get("labels") or [])][:30], "in_reply_to": str(m.get("in_reply_to") or ""),
            "attachments": [{"attachment_id": str(x.get("attachment_id", "")), "filename": str(x.get("filename", ""))[:200],
                             "size": x.get("size"), "content_type": str(x.get("content_type", ""))[:100]}
                            for x in (m.get("attachments") or []) if isinstance(x, Mapping)][:30],
            "body_format": "text" if body_field == "text" else "html_as_text", body_field: body,
            "body_truncated": cut}
        if "extracted_text" in r:
            view["extracted_text"] = _bounded(r["extracted_text"], self.max_body_chars)[0]
        withheld = w.withheld
        lines = [f"email {view['message_id']} (thread {view['thread_id']}) in {self.inbox}",
                 f"from: {view['from']}", f"to: {', '.join(view['to'])}"]
        if view["cc"]:
            lines.append(f"cc: {', '.join(view['cc'])}")
        lines += [f"date: {view['timestamp']}", f"subject: {view['subject']}", f"labels: {', '.join(view['labels'])}"]
        if view["attachments"]:
            lines.append("attachments: " + ", ".join(f"{x['filename'] or x['attachment_id']} ({x['size']} bytes)"
                                                     for x in view["attachments"]))
        lines += ["", body + (f"\n[body cut at {self.max_body_chars} characters]" if cut else "")]
        if withheld:
            lines.append("")
            lines.append("withheld (one-time values, usable by reference):")
            for row in withheld:
                lines.append(f"- {row['ref'] or '[not stored: ' + row.get('reason', '') + ']'} - {row['kind']} "
                             f"({row.get('host') or row.get('domain') or 'unknown'}): \"{row['context']}\"")
        forms = w.forms()
        out = sweep({"inbox": self.inbox, "message": view, "withheld": withheld}, forms)
        text_out = sweep("\n".join(lines), forms)
        return self._ok(action, ctx, started, ops, text_out, out, kind="email",
                        uri=f"agentmail:{self.inbox}/{view['message_id']}",
                        quantities=[Quantity("email.body_chars", float(len(body)), kind=OutcomeKind.COUNT),
                                    Quantity("email.withheld", float(len(withheld)), kind=OutcomeKind.COUNT)])

    def _send(self, action, ctx, started, h, ops) -> ActionResult:
        a = action.arguments
        to = list(a["to"]) if isinstance(a["to"], list) else [a["to"]]
        body = {"to": to, "subject": a["subject"], "text": a["text"]}
        if a.get("html"):
            body["html"] = a["html"]
        data = self._request(action, ctx, started, h, ops, "POST", "/messages/send", body=body, content=dict(body))
        mid, tid = str(data.get("message_id", "")), str(data.get("thread_id", ""))
        return self._ok(action, ctx, started, ops,
                        f"email sent from {self.inbox} to {', '.join(to)}: \"{a['subject'][:200]}\" "
                        f"(message {mid}, thread {tid})",
                        {"inbox": self.inbox, "message_id": mid, "thread_id": tid, "to": to, "subject": a["subject"]},
                        trust=Trust.SELF, verified=bool(mid) or None, artifacts={"message_id": mid} if mid else {})

    def _reply(self, action, ctx, started, h, ops) -> ActionResult:
        a = action.arguments
        mid = str(a["message_id"])
        body: Dict[str, Any] = {"text": a["text"], "reply_all": bool(a.get("reply_all", False))}
        if a.get("html"):
            body["html"] = a["html"]
        data = self._request(action, ctx, started, h, ops, "POST", f"/messages/{quote(mid, safe='')}/reply",
                             body=body, content=dict(body, message_id=mid))
        new, tid = str(data.get("message_id", "")), str(data.get("thread_id", ""))
        return self._ok(action, ctx, started, ops,
                        f"reply sent from {self.inbox} to message {mid}"
                        f"{' (all recipients)' if body['reply_all'] else ''}: message {new}, thread {tid}",
                        {"inbox": self.inbox, "in_reply_to": mid, "message_id": new, "thread_id": tid,
                         "reply_all": body["reply_all"]},
                        trust=Trust.SELF, verified=bool(new) or None, artifacts={"message_id": new} if new else {})

    def _mark(self, action, ctx, started, h, ops) -> ActionResult:
        a = action.arguments
        mid = str(a["message_id"])
        body = {k: list(a[k]) for k in ("add_labels", "remove_labels") if a.get(k)}
        data = self._request(action, ctx, started, h, ops, "PATCH", f"/messages/{quote(mid, safe='')}",
                             body=body, content=dict(body, message_id=mid))
        labels = [str(x) for x in (data.get("labels") or [])] if isinstance(data, Mapping) else []
        verified = None
        if isinstance(data, Mapping) and "labels" in data:
            verified = all(x in labels for x in body.get("add_labels", [])) and \
                not any(x in labels for x in body.get("remove_labels", []))
        return self._ok(action, ctx, started, ops,
                        f"labels of message {mid}: " + (", ".join(labels) if "labels" in (data or {}) else
                                                        f"added {body.get('add_labels', [])}, removed "
                                                        f"{body.get('remove_labels', [])}"),
                        dict({"inbox": self.inbox, "message_id": mid, "labels": labels}, **body),
                        trust=Trust.SELF, verified=verified)

    # ---- email.open_link -----------------------------------------------------------------------------------
    def _open_link(self, action, ctx, started, h, ops) -> ActionResult:
        clock = ctx.clock
        ref = str(action.arguments["ref"])
        name = ref[len("secret:"):]
        with self._lock:
            meta = dict(self._known.get(name) or {})
        if meta.get("kind") == "code":
            rep = classify(FailureEvidence(arg_errors=[f"arguments.ref: {ref} is a one-time code, not a link"],
                                           modality=Modality.API))
            return failed_result(action, rep, clock, started)
        host = meta.get("host") or name[len("mail."):-9]
        dest = f"https://{host}/"
        get = getattr(h, "get", None) if h is not None else None
        if not callable(get):
            why = f"blocked: no secrets handle; the link behind {ref} cannot be obtained"
            rep = classify(FailureEvidence(exception=PermissionError(why), detail=why, modality=Modality.API))
            return failed_result(action, rep, clock, started, status=ResultStatus.DENIED)
        try:
            value = get(name, dest)
        except Exception as e:  # noqa: BLE001 — refused by the authorization service
            why = f"the link behind {ref} was not released for {dest} ({short_error(e)})"
            rep = classify(FailureEvidence(exception=PermissionError(why), detail=why, modality=Modality.API))
            return failed_result(action, rep, clock, started, status=ResultStatus.DENIED)
        value = str(value or "")
        try:
            vu = urlsplit(value)
            vhost = (vu.hostname or "").lower()
        except ValueError:
            vu, vhost = None, ""
        if vu is None or vu.scheme not in ("http", "https") or vhost != host:
            rep = classify(FailureEvidence(arg_errors=[f"arguments.ref: {ref} does not hold a link to {host}"],
                                           modality=Modality.API))
            return failed_result(action, rep, clock, started)

        seen: List[str] = [value]

        def check(u: str, hop: int, addrs: List[str]) -> None:
            seen.append(u)
            op = PrimitiveOp(op="web.fetch", modality=Modality.API, started=clock.now(),
                             arguments={"url": _origin(u), "method": "GET", "hop": hop,
                                        "peer_ip": addrs[0] if addrs else "", "via": "email.open_link", "ref": ref})
            ops.append(op)
            dec = ctx.check(op, action)
            op.ended = clock.now()
            if getattr(dec, "verdict", AuthVerdict.DENY) != AuthVerdict.ALLOW:
                op.status = ResultStatus.DENIED
                raise net.Blocked("; ".join(getattr(dec, "reasons", []) or []) or "refused", kind="policy",
                                  url=_origin(u), decision=dec)

        def clean(s: str) -> str:
            return _strip_link_values(s, seen)

        try:
            fetched = self._fetch(value, check=check, timeout_s=self.timeout_s, max_bytes=self.link_max_bytes,
                                  max_redirects=self.link_max_redirects,
                                  headers={"User-Agent": USER_AGENT,
                                           "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5",
                                           "Accept-Language": "en;q=0.9,*;q=0.5"},
                                  cancel=ctx.cancel, deadline=ctx.deadline, clock=clock.now)
        except net.Blocked as b:
            if b.kind == "policy" and b.decision is not None:
                res = authorization_result(action, b.decision, clock, started, ops=ops)
                if res is not None:
                    return res
            ev = FailureEvidence(arg_errors=[f"{ref}: {clean(b.reason)}"], modality=Modality.API) if b.kind == "url" \
                else FailureEvidence(exception=PermissionError("blocked"), modality=Modality.API,
                                     detail=f"the link behind {ref} was not fetched: {clean(b.reason)}")
            return failed_result(action, classify(ev), clock, started, ops=ops)
        except net.FetchFailed as f:
            rep = classify(FailureEvidence(exception=f.exception if f.kind != "dns" else None, timed_out=f.timed_out,
                                           target_missing=f.kind in ("dns", "redirects"), modality=Modality.API,
                                           detail=f"the link behind {ref}: {clean(f.reason)}"))
            for op in ops:
                if op.status == ResultStatus.OK:
                    op.failure_class = rep.failure_class
            return failed_result(action, rep, clock, started, ops=ops)
        seen += [fetched.final_url] + list(fetched.redirects or [])
        final_host = (urlsplit(fetched.final_url).hostname or "").lower()
        ex = X.extract(fetched.body, content_type=fetched.content_type, charset=fetched.charset,
                       url=fetched.final_url, status=fetched.status)
        w = Withholder(ref, final_host, None)               # values shown by the page itself: withheld, not stored
        w.add("title", clean(ex.title or ""))
        w.add("text", clean(ex.text or ""))
        r = w.finish()
        page_text, cut = _bounded(r["text"].strip(), self.link_text_chars)
        title = r["title"].strip()[:300]
        scrub = getattr(h, "scrub", None)
        if callable(scrub):
            page_text, title = scrub(page_text), scrub(title)
        page_text, title = sweep(clean(page_text), w.forms()), sweep(clean(title), w.forms())
        status = int(fetched.status)
        data = {"ref": ref, "status": status, "final_host": final_host, "title": title, "text": page_text,
                "text_truncated": cut, "redirects": len(fetched.redirects or []), "withheld": w.withheld}
        text = (f"opened {ref}: HTTP {status} at {final_host}" + (f" after {data['redirects']} redirect(s)"
                                                                 if data["redirects"] else "")
                + (f"\ntitle: {title}" if title else "") + (f"\n\n{page_text}" if page_text else "")
                + (f"\n[text cut at {self.link_text_chars} characters]" if cut else ""))
        q = [Quantity("email.open_link.status", float(status)),
             Quantity("email.open_link.redirects", float(data["redirects"]), kind=OutcomeKind.COUNT)]
        res = self._ok(action, ctx, started, ops, text, data, kind="page", uri=f"https://{final_host}/", quantities=q)
        if status >= 400 or ex.challenge:
            detail = (f"the link behind {ref} answered with a bot challenge at {final_host}; it is not solved"
                      if ex.challenge else f"the link behind {ref} answered HTTP {status} at {final_host}")
            rep = classify(FailureEvidence(http_status=status if status >= 400 else None, platform_rule=bool(ex.challenge),
                                           limit_exceeded=status == 429, target_missing=status in (404, 410),
                                           modality=Modality.API, detail=detail))
            return failed_result(action, rep, clock, started, ops=ops, observations=res.observations)
        return res


def _strip_link_values(text: str, urls: Sequence[str]) -> str:
    """``text`` without any of ``urls`` (raw, percent-decoded or HTML-escaped) nor their token-like parts (path /
    query / fragment components of 16+ characters, or 8+ with a digit); any other URL of the same hosts is reduced
    to its origin."""
    if not text:
        return text
    needles = set()
    hosts = set()
    for u in urls:
        if not u:
            continue
        needles |= {u, unquote(u), _html.escape(u, quote=False)}
        try:
            p = urlsplit(u)
            hosts.add((p.hostname or "").lower())
            tail = f"{p.path}?{p.query}#{p.fragment}"
        except ValueError:
            continue
        for comp in re.split(r"[/?&=#;]", tail):
            for c in (comp, unquote(comp)):
                if len(c) >= 16 or (len(c) >= 8 and re.search(r"\d", c)):
                    needles.add(c)
    for n in sorted((n for n in needles if len(n) >= 4), key=len, reverse=True):
        text = text.replace(n, "[withheld]")

    def origin_only(m: "re.Match[str]") -> str:
        raw = _trim_url(m.group(0))
        try:
            host = (urlsplit(raw if "://" in raw else "https://" + raw).hostname or "").lower()
        except ValueError:
            return "[link]" + m.group(0)[len(raw):]
        return (_origin(raw if "://" in raw else "https://" + raw) if host in hosts else raw) + m.group(0)[len(raw):]
    return _URL_RE.sub(origin_only, text)
