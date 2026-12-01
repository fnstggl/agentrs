"""The run's store of retrieved documents (``<exec run dir>/web``): every extracted page is kept whole, referenced as
``webdoc:<id>``, and paged by character offset; a fresh copy of a URL is reused within the cache TTL (Hermes's
extract-cache semantics: only successful extractions, local addresses never)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from typing import Any, Dict, Optional, Tuple

from .vendor.hermes_cache import content_sha, host_slug

DOC_PREFIX = "webdoc:"
_DOC_RE = re.compile(r"^[0-9a-f]{32}$")
_INDEX_MAX = 2000


def url_key(url: str, render: str) -> str:
    return hashlib.sha256(f"{url}\n{render}".encode("utf-8")).hexdigest()[:32]


class DocStore:
    def __init__(self, root: str):
        self.root = os.path.abspath(root)
        self.docs = os.path.join(self.root, "docs")
        self._index_path = os.path.join(self.root, "index.json")
        self._lock = threading.Lock()
        self._index: Optional[Dict[str, Any]] = None

    def _ensure(self) -> None:
        os.makedirs(self.docs, mode=0o700, exist_ok=True)

    def _load_index(self) -> Dict[str, Any]:
        if self._index is None:
            try:
                with open(self._index_path, encoding="utf-8") as f:
                    d = json.load(f)
                self._index = d if isinstance(d, dict) else {}
            except (OSError, ValueError):
                self._index = {}
        return self._index

    def _save_index(self) -> None:
        idx = self._index or {}
        if len(idx) > _INDEX_MAX:
            keep = sorted(idx.items(), key=lambda kv: kv[1].get("fetched_at", 0), reverse=True)[:_INDEX_MAX]
            self._index = idx = dict(keep)
        tmp = f"{self._index_path}.tmp.{os.getpid()}.{threading.get_ident()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(idx, f)
        os.replace(tmp, self._index_path)

    def put(self, doc: Dict[str, Any], *, requested_url: str, render: str) -> str:
        """Store ``doc`` (needs ``text``); returns its reference ``webdoc:<id>``."""
        self._ensure()
        sha = content_sha(doc.get("text", ""))
        doc_id = hashlib.sha256(f"{doc.get('final_url', '')}\n{render}\n{sha}".encode("utf-8")).hexdigest()[:32]
        rec = dict(doc, doc_id=doc_id, content_sha256=sha, render=render, requested_url=requested_url)
        path = os.path.join(self.docs, f"{host_slug(requested_url)}-{doc_id}.json")
        with self._lock:
            if not os.path.exists(path):
                tmp = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(rec, f, ensure_ascii=False)
                os.replace(tmp, path)
            idx = self._load_index()
            idx[url_key(requested_url, render)] = {"doc_id": doc_id, "file": os.path.basename(path),
                                                   "fetched_at": float(doc.get("fetched_at", 0.0))}
            idx["doc:" + doc_id] = {"file": os.path.basename(path), "fetched_at": float(doc.get("fetched_at", 0.0))}
            self._save_index()
        return DOC_PREFIX + doc_id

    def _read(self, fname: str) -> Optional[Dict[str, Any]]:
        if not fname or "/" in fname or fname.startswith("."):
            return None
        try:
            with open(os.path.join(self.docs, fname), encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError):
            return None
        return d if isinstance(d, dict) else None

    def get(self, ref: str) -> Optional[Dict[str, Any]]:
        h = str(ref or "")[len(DOC_PREFIX):] if str(ref or "").startswith(DOC_PREFIX) else str(ref or "")
        if not _DOC_RE.match(h):
            return None
        with self._lock:
            e = self._load_index().get("doc:" + h)
        return self._read(e["file"]) if e else None

    def fresh(self, url: str, render: str, now: float, ttl_s: float) -> Optional[Dict[str, Any]]:
        """The stored copy of ``url`` fetched less than ``ttl_s`` ago, if any."""
        if ttl_s <= 0:
            return None
        with self._lock:
            e = self._load_index().get(url_key(url, render))
        if not e or now - float(e.get("fetched_at", 0.0)) >= ttl_s:
            return None
        d = self._read(e.get("file", ""))
        if d is None or content_sha(d.get("text", "")) != d.get("content_sha256"):
            return None
        return d


def page(text: str, offset: int, max_chars: int) -> Tuple[str, int, Optional[int]]:
    """(slice, start, next offset or None). The slice ends at a whitespace boundary when one lies in its last
    fifth, so words are not cut; ``next`` continues exactly where the slice stopped."""
    n = len(text)
    start = max(0, min(int(offset), n))
    end = min(n, start + max(1, int(max_chars)))
    if end < n:
        cut = max(text.rfind("\n", start, end), text.rfind(" ", start, end))
        if cut > start + int(0.8 * (end - start)):
            end = cut + 1
    return text[start:end], start, (end if end < n else None)
