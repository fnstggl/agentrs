"""AutomationBench (zapier/AutomationBench v1.0.6 @ 4a8e106, MIT) for the skill pipeline: DEVELOPMENT tasks only.

Must run in the AutomationBench venv (Python 3.13, ``datasets`` installed) with the upstream checkout importable
(``SWM_AB_ROOT``, default /home/user/swm_ext/AutomationBench). Reuses the frozen v1 adapter's ``ABEnv`` (world
construction and the three agent tools), never edits it.

Hold-out discipline (P2 brief; archaeology/raw/P2_env/ab_reservation.json and ab_reservation_amendment_1.json):
* the reserved set is AB_HO_ID ∪ AB_HO_APPS minus the 13 names the amendment moved to development; the development
  set is AB_DEV plus those 13;
* ``dev_rows`` reads each dataset row's ``task_name`` with a regular expression on the raw ``info`` text and drops
  every reserved or non-development name BEFORE the row is parsed or kept (the upstream loader builds all rows of a
  domain in memory; nothing of a reserved row is parsed, cached or returned);
* ``ABSkillEnv.make`` refuses any instance that is not a development task.

Agent-visible pieces: the endpoint catalogue (``api_search`` schemas), request normalisation (Gmail ``raw`` MIME is
decoded to recipients / subject / body / every other header so equivalence compares content, not base64), and
read-back probes for the
effect types where the agent's own API can read the effect back (diagnosis §2.4: Gmail drafts, Gmail sent messages,
Slack messages). Privileged pieces (``audit_snapshot`` / ``audit_diff``: canonical world records, as in
replay_gate.py) are for the audit channel only.
"""
from __future__ import annotations

import base64
import binascii
import collections
import copy
import functools
import json
import os
import re
import secrets
import sys
from pathlib import Path
from typing import Any

from .catalogue import Catalogue, CatalogueEntry, parse_body_fields
from .envs import BaseSkillEnv, ReadbackProbe

TRACK_ROOT = Path(__file__).resolve().parents[3]
RESERVATION = TRACK_ROOT / "archaeology" / "raw" / "P2_env" / "ab_reservation.json"
AMENDMENT = TRACK_ROOT / "archaeology" / "raw" / "P2_env" / "ab_reservation_amendment_1.json"
AB_ROOT = Path(os.environ.get("SWM_AB_ROOT", "/home/user/swm_ext/AutomationBench"))
DOMAINS_PUBLIC = ("sales", "marketing", "operations", "support", "finance", "hr")
_NAME_RE = re.compile(r'"task_name"\s*:\s*"([^"]+)"')


class ReservedTaskError(PermissionError):
    pass


@functools.lru_cache(maxsize=1)
def reservation() -> tuple[frozenset[str], frozenset[str]]:
    """(reserved names, development names)."""
    r = json.loads(RESERVATION.read_text())
    a = json.loads(AMENDMENT.read_text())
    moved = set(a["removed_from_AB_HO_APPS"])
    reserved = (set(r["AB_HO_ID"]) | set(r["AB_HO_APPS"])) - moved
    dev = (set(r["AB_DEV"]) | moved) - reserved
    return frozenset(reserved), frozenset(dev)


def is_dev(name: str) -> bool:
    reserved, dev = reservation()
    return name in dev and name not in reserved


def _ensure_path() -> None:
    if str(AB_ROOT) not in sys.path:
        sys.path.insert(0, str(AB_ROOT))


@functools.lru_cache(maxsize=None)
def dev_rows(domain: str) -> dict[str, dict[str, Any]]:
    """Development rows of one domain: {task_name: {"prompt": [...], "info": {...}}}. Reserved rows are dropped by
    name before parsing (see module docstring)."""
    _ensure_path()
    from automationbench.domains import DOMAINS
    out = {}
    for row in DOMAINS[domain]():
        raw = row["info"]
        m = _NAME_RE.search(raw) if isinstance(raw, str) else None
        if not m or not is_dev(m.group(1)):
            continue                                    # reserved / non-dev: never parsed, never kept
        info = json.loads(raw)
        if info.get("task_name") != m.group(1) or not is_dev(info["task_name"]):
            continue
        out[info["task_name"]] = {"prompt": row["prompt"], "info": info}
    return out


def dev_row(ref: str) -> dict[str, Any]:
    if not is_dev(ref):
        raise ReservedTaskError(f"{ref!r} is not an AutomationBench development task (reserved or unknown)")
    domain = ref.split(".", 1)[0]
    rows = dev_rows(domain)
    if ref not in rows:
        raise KeyError(f"development task {ref!r} not found in domain {domain!r}")
    return rows[ref]


# ----------------------------------------------------------------------------------------------- MIME / requests
def _b64decode(s: str) -> str | None:
    s = s.strip()
    if not s or len(s) < 8:
        return None
    pad = "=" * (-len(s) % 4)
    for fn in (base64.urlsafe_b64decode, base64.b64decode):
        try:
            return fn(s + pad).decode("utf-8")
        except (binascii.Error, ValueError, UnicodeDecodeError):
            continue
    return None


def _header_value(name: str, v: str) -> str:
    v = " ".join(v.split())
    if name == "content-type":                     # case-insensitive token; quoting of parameters is optional
        v = re.sub(r"\s*([;=])\s*", r"\1", v.lower()).replace('"', "")
    return v


# RFC 5322 section 2.2: a header field is a field name (printable US-ASCII except the colon), then a colon
FIELD_LINE = re.compile(r"^[!-9;-~]+:")

# RFC 5322 section 3.6 and RFC 2045 headers that may occur at most once in a message
SINGLETON_HEADERS = frozenset(("date", "from", "sender", "reply-to", "to", "cc", "bcc", "message-id", "in-reply-to",
                               "references", "subject", "mime-version", "content-type", "content-transfer-encoding",
                               "content-id", "content-description", "content-disposition"))


def parse_mime(text: str) -> dict[str, Any] | None:
    """Recipients, subject, body AND every other header of a plain RFC 2822 message (what equivalence compares;
    read-back compares recipients, subject and body). Review fix 6: with only to/cc/bcc/subject/body compared, a
    memorised From or Reply-To header and a forced HTML Content-Type were invisible to request equivalence.

    Review 2 fix 2: headers are read the way AB's simulator reads them (``email.message_from_bytes`` and
    ``msg.get``): a folded continuation line (leading space or tab) belongs to the header above it, and a repeated
    header yields its FIRST occurrence (it was last-wins, so a hidden first ``Cc:`` or ``Content-Type:`` line was
    what the simulator used while equivalence compared the second: N3, N3b). A message that repeats a header that
    may occur only once (``SINGLETON_HEADERS``) also carries ``"duplicate_headers"``: the reference requests never
    do, so such a message is never request-equivalent to one, whichever occurrence a reader picks.

    Review 3 (R2.8b v, R9): conservative, not a copy of the simulator's parser (which is not imported). A header
    line that is not ``field-name ":" ...`` (RFC 5322 §2.2: e.g. a space before the colon), a continuation with no
    header above it, or a repeated singleton header makes the message carry ``"refused"`` with a random nonce, so
    it is never request-equivalent to any message -- whatever a reader would make of the ambiguous block."""
    if "\n" not in text or ":" not in text.split("\n", 1)[0]:
        return None
    head, _, body = text.replace("\r\n", "\n").partition("\n\n")
    hdr: dict[str, str] = {}
    counts: dict[str, int] = {}
    last: str | None = None
    malformed: list[str] = []
    for line in head.split("\n"):
        if line[:1] in (" ", "\t"):
            if last is None:
                malformed.append(line[:60])          # a continuation with no header above it
            elif counts[last] == 1:                   # continuation of the first occurrence
                hdr[last] = (hdr[last] + " " + line.strip()).strip()
            continue
        if FIELD_LINE.match(line):
            k, v = line.split(":", 1)
            k = k.lower()
            counts[k] = counts.get(k, 0) + 1
            last = k
            if counts[k] == 1:
                hdr[k] = v.strip()
        else:
            # review 3 (R9): "Content-Type : x" (space before the colon), a line with no colon, ... is not an RFC 5322
            # header line; readers disagree on it (the simulator ends the header block there), so it is refused
            malformed.append(line[:60])
            last = None
    if "to" not in hdr and "subject" not in hdr:
        return None

    def addrs(v: str) -> list[str]:
        out = []
        for a in v.split(","):
            m = re.search(r"<([^>]+)>", a)
            a = (m.group(1) if m else a).strip().lower()
            if a:
                out.append(a)
        return sorted(out)
    other = {k: _header_value(k, v) for k, v in sorted(hdr.items()) if k not in ("to", "cc", "bcc", "subject")}
    out = {"to": addrs(hdr.get("to", "")), "cc": addrs(hdr.get("cc", "")), "bcc": addrs(hdr.get("bcc", "")),
           "subject": hdr.get("subject", ""), "body": body.strip(), "headers": other}
    dup = sorted(k for k, n in counts.items() if n > 1 and k in SINGLETON_HEADERS)
    if dup:
        out["duplicate_headers"] = dup
    if dup or malformed:
        # review 3 (R2.8b v): an ambiguous header block is never request-equivalent to anything, itself included
        out["refused"] = f"ambiguous or malformed header block ({len(malformed)} malformed line(s), duplicates " \
                         f"{dup}): {secrets.token_hex(8)}"
        out["malformed_lines"] = malformed[:5]
    return out


def _canon(x: Any) -> Any:
    if isinstance(x, str):
        s = x.strip()
        if s[:1] in "{[":
            try:
                return _canon(json.loads(s))
            except ValueError:
                return x
        return x
    if isinstance(x, dict):
        out = {}
        for k, v in sorted(x.items(), key=lambda kv: str(kv[0])):
            if k == "raw" and isinstance(v, str):
                txt = _b64decode(v)
                mime = parse_mime(txt) if txt else None
                out[k] = {"mime": mime} if mime else v
            else:
                out[str(k)] = _canon(v)
        return out
    if isinstance(x, (list, tuple)):
        return [_canon(v) for v in x]
    return x


def _obs_json(obs: Any) -> Any:
    if isinstance(obs, (dict, list)):
        return obs
    try:
        return json.loads(obs)
    except (TypeError, ValueError):
        return None


# ----------------------------------------------------------------------------------------------- read-back probes
GMAIL = "https://gmail.googleapis.com/gmail/v1/users/me"
READBACK_IDS = {"gmail.users.drafts.create", "gmail.users.messages.send", "slack.chat.postMessage"}


def _gmail_matches(expect: dict[str, Any] | None, msg: dict[str, Any]) -> bool:
    if not expect or not isinstance(msg, dict):
        return False
    to = sorted(str(a).lower() for a in (msg.get("to") or []))
    if expect["to"] and not set(expect["to"]) <= set(to):
        return False
    if expect["subject"] and (msg.get("subject") or "") != expect["subject"]:
        return False
    first = expect["body"].split("\n")[0].strip()
    return not first or first in (msg.get("body_plain") or "")


class ABSkillEnv(BaseSkillEnv):
    name = "automationbench"
    fetch_tool = "api_fetch"

    def __init__(self) -> None:
        _ensure_path()
        from swm.adapters.automationbench import TOOLS
        self._tools = TOOLS
        self._cat: Catalogue | None = None

    # -------------------------------------------------------------------------------------------- instances
    def make(self, instance_ref: str):
        from swm.adapters.automationbench import ABEnv
        from swm.agent import Task
        row = dev_row(instance_ref)
        system = next((m["content"] for m in row["prompt"] if m["role"] == "system"), "")
        user = "\n\n".join(m["content"] for m in row["prompt"] if m["role"] == "user")
        env = ABEnv(row["info"])
        task = Task(id=instance_ref, instruction=user, domain=instance_ref.split(".", 1)[0],
                    meta={"system": system + "\n\nWhen you have finished, reply with a short summary and no tool call."})
        return env, task

    def instruction(self, instance_ref: str) -> str:
        row = dev_row(instance_ref)
        return "\n\n".join(m["content"] for m in row["prompt"] if m["role"] == "user")

    def tool_names(self) -> list[str]:
        return [t["function"]["name"] for t in self._tools]

    # -------------------------------------------------------------------------------------------- catalogue
    def catalogue(self) -> Catalogue:
        if self._cat is None:
            from automationbench.tools.api.search import _compute_url, _load_schemas
            ents = []
            for api, sch in _load_schemas().items():
                for ep in sch.get("endpoints", []):
                    url = _compute_url(api, sch.get("baseUrl", ""), ep["path"]).split("?")[0]
                    url = re.sub(r"^https?://", "", url)
                    params = ep.get("parameters") or {}
                    body = [k for k, v in params.items() if isinstance(v, dict) and v.get("location") == "body"]
                    query = [k for k, v in params.items() if isinstance(v, dict) and v.get("location") == "query"]
                    for f in parse_body_fields(ep.get("request")):
                        if f not in body:
                            body.append(f)
                    ents.append(CatalogueEntry(ep.get("id", f"{api}.?"), ep["method"].upper(), url, body, query,
                                               ep.get("description", ""), json.dumps(ep.get("request")) if isinstance(ep.get("request"), dict) else (ep.get("request") or ""), api))
            for t in self._tools:
                n = t["function"]["name"]
                if n != "api_fetch":
                    ents.append(CatalogueEntry(f"tool:{n}", "GET", n,
                                               list(t["function"]["parameters"].get("properties", {})),
                                               description=t["function"]["description"][:300]))
            self._cat = Catalogue(ents)
        return self._cat

    # -------------------------------------------------------------------------------------------- requests
    def action_key(self, action: str, args: dict[str, Any]) -> str:
        if action != "api_fetch":
            return action
        url = re.sub(r"^https?://", "", str(args.get("url", "")).split("?")[0])
        return f"{str(args.get('method', 'GET')).upper()} {url}"

    def is_write(self, action: str, args: dict[str, Any]) -> bool:
        if action != "api_fetch":
            return False
        method = str(args.get("method", "GET")).upper()
        if method == "GET":
            return False
        ents = self.catalogue().match(method, str(args.get("url", "")))
        if len(ents) == 1 and ents[0].is_read:
            return False
        return True

    def normalize_request(self, action: str, args: dict[str, Any]) -> dict[str, Any]:
        if action != "api_fetch":
            return {"key": action, "action": action, "args": _canon(dict(args))}
        key = self.action_key(action, args)
        method, url = key.split(" ", 1)
        q = str(args.get("url", "")).split("?", 1)
        params = _canon(args.get("params")) if args.get("params") not in (None, "") else {}
        if len(q) == 2:
            from urllib.parse import parse_qsl
            params = {**dict(parse_qsl(q[1])), **(params if isinstance(params, dict) else {})}
        body = _canon(args.get("body")) if args.get("body") not in (None, "") else {}
        return {"key": key, "method": method, "url": url, "params": params, "body": body}

    def has_readback(self, catalogue_id: str) -> bool:
        return catalogue_id in READBACK_IDS

    def readback_probes(self, action: str, args: dict[str, Any], obs: str) -> list[ReadbackProbe]:
        if action != "api_fetch":
            return []
        ents = self.catalogue().match(str(args.get("method", "GET")), str(args.get("url", "")))
        if len(ents) != 1:
            return []
        cid = ents[0].id
        req = self.normalize_request(action, args)
        res = _obs_json(obs) or {}
        body = req.get("body") if isinstance(req.get("body"), dict) else {}
        if cid == "gmail.users.drafts.create":
            raw = (body.get("message") or {}).get("raw") if isinstance(body.get("message"), dict) else None
            expect = raw.get("mime") if isinstance(raw, dict) else None
            did = res.get("id") if isinstance(res, dict) else None
            if not did:
                return []
            return [ReadbackProbe(f"gmail.draft:{did}", "api_fetch",
                                  {"method": "GET", "url": f"{GMAIL}/drafts/{did}", "params": {"format": "full"}},
                                  "the draft exists with the requested recipients, subject and body",
                                  lambda ok, o, e=expect: ok and _gmail_matches(e, (_obs_json(o) or {}).get("message")))]
        if cid == "gmail.users.messages.send":
            raw = body.get("raw")
            expect = raw.get("mime") if isinstance(raw, dict) else None
            mid = res.get("id") if isinstance(res, dict) else None
            if not mid:
                return []
            return [ReadbackProbe(f"gmail.sent:{mid}", "api_fetch",
                                  {"method": "GET", "url": f"{GMAIL}/messages/{mid}", "params": {"format": "full"}},
                                  "the sent message exists with the requested recipients, subject and body",
                                  lambda ok, o, e=expect: ok and _gmail_matches(e, _obs_json(o) or {}))]
        if cid == "slack.chat.postMessage":
            text = str(body.get("text") or "")
            msg = res.get("message") if isinstance(res, dict) else None
            channel = (msg or {}).get("channel") or res.get("channel") if isinstance(res, dict) else None
            if not channel or not text:
                return []

            def has_text(ok: bool, o: str, t: str = text) -> bool:
                j = _obs_json(o) or {}
                return ok and any(str(m.get("text", "")) == t for m in j.get("messages") or [])
            return [ReadbackProbe(f"slack.history:{channel}", "api_fetch",
                                  {"method": "GET", "url": "https://slack.com/api/conversations.history",
                                   "params": {"channel": channel, "limit": 200}},
                                  "the message is in the channel history with the requested text", has_text)]
        return []

    # -------------------------------------------------------------------------------------------- AUDIT ONLY
    VOLATILE = {"id", "gid", "created_at", "updated_at", "createdAt", "updatedAt", "current_time", "date",
                "internal_date", "internalDate", "ts", "message_id", "thread_id", "threadId", "hs_object_id",
                "CreatedDate", "LastModifiedDate", "SystemModstamp", "raw", "snippet", "size_estimate",
                "modified_at", "modifiedAt", "created_date", "last_modified_date", "createdDate",
                "lastModifiedDate", "created_time", "updated_time"}

    def audit_snapshot(self, env: Any) -> dict[str, list[str]]:
        """PRIVILEGED harness view (canonical, volatile-masked world records; replay_gate.py ``records``).
        Audit channel only -- never an input to an admission decision."""
        def mask(x: Any) -> Any:
            if isinstance(x, dict):
                return {k: ("<v>" if k in self.VOLATILE else mask(v)) for k, v in x.items()}
            if isinstance(x, list):
                return [mask(v) for v in x]
            return x
        out: dict[str, list[str]] = {}

        def walk(x: Any, p: str) -> None:
            if isinstance(x, dict):
                for k, v in x.items():
                    if k != "meta":
                        walk(v, f"{p}/{k}")
            elif isinstance(x, list) and x and all(isinstance(r, dict) for r in x):
                out[p] = sorted(json.dumps(mask(r), sort_keys=True, default=str) for r in x)
        walk(env.world.model_dump(mode="json"), "")
        return out

    def audit_diff(self, before: Any, after: Any) -> dict[str, Any]:
        out = {}
        for p in sorted(set(before or {}) | set(after or {})):
            ca, cb = collections.Counter((before or {}).get(p, [])), collections.Counter((after or {}).get(p, []))
            add, rem = list((cb - ca).elements()), list((ca - cb).elements())
            if add or rem:
                out[p] = {"added": len(add), "removed": len(rem), "added_head": [a[:200] for a in add[:3]],
                          "added_all": add, "removed_all": rem}
        return out


def copy_env(env: Any) -> Any:  # pragma: no cover - convenience for analysts
    return copy.deepcopy(env)


__all__ = ["ABSkillEnv", "ReservedTaskError", "reservation", "is_dev", "dev_rows", "dev_row", "parse_mime",
           "READBACK_IDS"]
