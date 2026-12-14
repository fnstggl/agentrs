"""Policy-source awareness: where the governing instructions of a kind of task were found in earlier runs.

Deterministic, LLM-free, additive to ``swm2.experience`` (which keeps only the dependency slice of a run): this
module reads the RAW episode records (``<root>/experience/raw/*.json``, ``swm3.episode_raw/1``) and derives, for
every full-score episode, the *consulted sources before the writes*: the successful, non-documentation reads that
precede the first successful write, in order, each classified into a source kind by its service and route --
``mailbox`` (mail search / message reads), ``channel`` (chat history), ``spreadsheet``, ``document`` (files, pages,
notes), ``calendar``, else ``<service> records``. Only the text-bearing kinds (``TEXT_KINDS``) can carry
instructions, so only they are rendered; record lookups are data, not policy.

``source_hint(raws, instruction, scope)`` aggregates the top-k most similar full-score episodes (tf-idf cosine of
the instructions) and returns the kinds that at least half of them consulted, ordered by mean position -- rendered
by the controller as "check A, then B". ``sources_from_payload`` is the fallback when a store holds experiences but
no raw records (older stores): the payload's ``consulted`` list if present, the read steps of the experience
pattern, then its exploration keys.

No task text, record value or identifier is rendered: an item names source kinds and route tails only."""
from __future__ import annotations

import dataclasses
import hashlib
import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from swm2.experience.extract import DOC_KEYS, key_parts, route_tail
from swm2.knowledge.retrieval import tokenize

TEXT_KINDS = ("mailbox", "channel", "spreadsheet", "document")
_SERVICE_KIND = (
    (("gmail", "outlook", "mail", "imap", "sendgrid"), "mailbox"),
    (("slack", "teams", "discord", "chat", "telegram"), "channel"),
    (("sheets", "sheet", "excel", "airtable", "smartsheet"), "spreadsheet"),
    (("docs", "drive", "notion", "confluence", "dropbox", "onedrive", "wiki", "evernote", "box"), "document"),
    (("calendar", "calendly"), "calendar"),
)
_ROUTE_KIND = (
    (("spreadsheets", "values", "worksheets"), "spreadsheet"),
    (("messages", "threads", "inbox", "mailfolders"), "mailbox"),
    (("conversations", "channels", "history"), "channel"),
    (("documents", "files", "pages", "notes"), "document"),
    (("events", "calendars"), "calendar"),
)
LABEL = {"mailbox": "the mailbox (search / read messages)", "channel": "the team channel history",
         "spreadsheet": "the spreadsheet", "document": "the shared documents / notes", "calendar": "the calendar"}


def source_kind(key: str) -> str:
    """Source kind of a read action key ('' for documentation lookups and helper tools)."""
    key = str(key or "")
    if not key or key in DOC_KEYS or key.startswith(("search_api", "read_docs", "get_base64", "base64")):
        return ""
    _, service, segs = key_parts(key)
    sv = service.lower()
    words = {w for s in segs for w in s.lower().replace(":", " ").replace(".", " ").replace("_", " ").split()}
    for names, kind in _SERVICE_KIND:
        if any(sv == n or sv.startswith(n) or sv.endswith(n) for n in names):
            if kind == "mailbox" and sv in ("gmail", "outlook") and words & {"events", "calendars"}:
                return "calendar"
            return kind
    if not service:
        low = key.lower()
        for names, kind in _SERVICE_KIND + _ROUTE_KIND:
            if any(n in low for n in names):
                return kind
        return ""
    if service.lower() in ("googleapis", "google", "microsoft", "graph"):
        for names, kind in _ROUTE_KIND:
            if words & set(names):
                return kind
    return f"{service} records"


def consulted_sources(raw: dict[str, Any]) -> list[dict[str, Any]]:
    """Ordered distinct sources read before the first successful write of a raw episode record:
    ``[{"kind", "key", "position"}]``."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for tr in raw.get("transitions") or []:
        if not tr.get("ok"):
            continue
        key = str(tr.get("key") or tr.get("action") or "")
        if not tr.get("read"):
            break
        kind = source_kind(key)
        if kind and kind not in seen:
            seen.add(kind)
            out.append({"kind": kind, "key": key, "position": len(out)})
    return out


def sources_from_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Fallback without the raw record: the payload's own ``consulted`` list when the extractor wrote one
    (extraction version 2: text-bearing reads before the first write), then the read steps of the pattern (in
    order), then exploration keys."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    keys = [str(c.get("key")) for c in payload.get("consulted") or [] if isinstance(c, dict) and c.get("key")]
    for s in payload.get("pattern") or []:
        if s.get("role") != "read":
            if s.get("role") == "write":
                break
            continue
        keys.append(s["key"])
    keys += sorted((payload.get("exploration") or {}).get("keys") or {})
    for key in keys:
        if not str(key).startswith(("get_", "search", "list", "read", "query", "find")):
            continue
        kind = source_kind(key)
        if kind and kind not in seen:
            seen.add(kind)
            out.append({"kind": kind, "key": key, "position": len(out)})
    return out


def load_raws(root: str | Path, limit: int = 2000) -> list[dict[str, Any]]:
    """Raw episode records under ``<root>/experience/raw`` (read-only; [] when there are none)."""
    try:
        from swm2.experience.store import ExperienceFiles  # noqa: PLC0415
        files = ExperienceFiles(root)
        if not (Path(root) / "experience" / "raw").is_dir():
            return []
        out = []
        for r in files.raws():
            out.append(r)
            if len(out) >= limit:
                break
        return out
    except Exception:  # noqa: BLE001 -- an unreadable record store means no source hints, never a failed task
        return []


def _cos(a: Counter, b: Counter) -> float:
    dot = sum(a[t] * b[t] for t in a if t in b)
    if not dot:
        return 0.0
    return dot / (math.sqrt(sum(x * x for x in a.values())) * math.sqrt(sum(x * x for x in b.values())))


@dataclasses.dataclass
class SourceHint:
    id: str
    order: list[dict[str, Any]]   # [{"kind", "route", "n"}], check in this order
    n_runs: int                   # similar full-score runs aggregated
    episodes: list[str]
    similarity: float             # mean instruction similarity of those runs
    basis: str                    # "raw" | "experience"

    def text(self) -> str:
        parts = [LABEL.get(o["kind"], o["kind"]) + (f" [{o['route']}]" if o.get("route") else "") for o in self.order]
        seq = parts[0] if len(parts) == 1 else ", then ".join(parts)
        return (f"Where the governing instructions usually live for this kind of task: check {seq} -- before any "
                f"write (consulted first in {max(o['n'] for o in self.order)} of {self.n_runs} similar full-score "
                f"run(s)).")


def _in_scope(own: str, scope: str) -> bool:
    own, scope = str(own or "").strip("/"), str(scope or "").strip("/")
    return not scope or not own or own == scope or own.startswith(scope + "/") or scope.startswith(own + "/")


def source_hint(raws: Iterable[dict[str, Any]], instruction: str, scope: str = "", *, k: int = 5,
                min_similarity: float = 0.1, min_share: float = 0.5, full_score: float = 1.0,
                payloads: Iterable[dict[str, Any]] = (), exclude_episode: str | None = None,
                exclude_services: Iterable[str] = ()) -> SourceHint | None:
    """``exclude_services``: services this workspace does not have (sources read through them are left out)."""
    q = Counter(tokenize(instruction or ""))
    gone = {str(s).lower() for s in exclude_services}

    def keep(srcs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not gone:
            return srcs
        # a run that only used the missing service says nothing about the alternatives: it is not counted
        left = [s for s in srcs if key_parts(s["key"])[1].lower() not in gone]
        return left if any(s["kind"] in TEXT_KINDS for s in left) else []

    rows = []
    for raw in raws:
        fb = raw.get("feedback") or {}
        if float(fb.get("score") or 0.0) < full_score or not _in_scope(raw.get("scope"), scope):
            continue
        if exclude_episode and raw.get("episode_id") == exclude_episode:
            continue
        srcs = keep(consulted_sources(raw))
        if not srcs:
            continue
        sim = _cos(q, Counter(tokenize(str(raw.get("instruction") or ""))))
        if sim >= min_similarity:
            rows.append((sim, str(raw.get("episode_id")), srcs))
    basis = "raw"
    if not rows:
        basis = "experience"
        for p in payloads:
            if p.get("polarity") != "positive" or not _in_scope(p.get("scope"), scope):
                continue
            srcs = keep(sources_from_payload(p))
            if not srcs:
                continue
            doc = Counter(tokenize(" ".join([str(p.get("goal") or "")] + list(p.get("services") or [])
                                            + list(p.get("entities") or []))))
            sim = _cos(q, doc)
            if sim >= min_similarity:
                ep = str(((p.get("sources") or [{}])[0]).get("episode") or p.get("signature", "")[:12])
                for n in range(max(1, min(5, int(p.get("support") or 1)))):  # one row per supporting run
                    rows.append((sim, f"{ep}#{n}" if n else ep, srcs))
    if not rows:
        return None
    rows.sort(key=lambda r: (-r[0], r[1]))
    rows = rows[:k]
    count: Counter[str] = Counter()
    pos: dict[str, list[int]] = {}
    route: dict[str, Counter] = {}
    for _, _, srcs in rows:
        for s in srcs:
            count[s["kind"]] += 1
            pos.setdefault(s["kind"], []).append(s["position"])
            route.setdefault(s["kind"], Counter())[route_tail(s["key"])] += 1
    # only text-bearing sources can hold instructions; record lookups are data, not policy
    kinds = [kd for kd, n in count.items() if kd in TEXT_KINDS and n / len(rows) >= min_share]
    if not kinds and gone:  # the usual source is not available here: any text-bearing source that ever served
        kinds = [kd for kd in count if kd in TEXT_KINDS]
    if not kinds:
        return None
    kinds.sort(key=lambda kd: (sum(pos[kd]) / len(pos[kd]), -count[kd], kd))
    svc: dict[str, set[str]] = {}
    for _, _, srcs in rows:
        for s in srcs:
            svc.setdefault(s["kind"], set()).add(key_parts(s["key"])[1])
    order = [{"kind": kd, "route": sorted(route[kd].items(), key=lambda x: (-x[1], x[0]))[0][0], "n": count[kd],
              "services": sorted(x for x in svc[kd] if x)} for kd in kinds[:3]]
    hid = "src-" + hashlib.sha256(("|".join(o["kind"] for o in order) + "@" + str(scope)).encode()).hexdigest()[:10]
    return SourceHint(hid, order, len(rows), [r[1] for r in rows], round(sum(r[0] for r in rows) / len(rows), 4),
                      basis)


__all__ = ["LABEL", "SourceHint", "TEXT_KINDS", "consulted_sources", "load_raws", "source_hint", "source_kind",
           "sources_from_payload"]
