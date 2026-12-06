"""Redaction of host credential locations in E11 raw output (C6-SEC-1).

The E11 probes name host credential locations so that their positive controls can show the jail is what keeps a
learner out (C8: entries of the secrets directory, SSH and tool configuration; C13: the same directories by stat).
The repository and the evidence are public, so the NAMES of entries inside credential directories must never reach a
raw file: `Redactor` replaces every path below a credential directory by ``<dir>/<redacted-entry-N>`` (and anything
deeper by ``/<redacted-subpath>``), N a stable
index per directory (the entries' sorted order: no name is recorded), and keeps what the criteria need - which
probe succeeded or failed, byte counts, entry counts. The credential directories themselves and well-known file
names (``/root/.gitconfig``, ``/workspace/.env``) are not secret and stay.

    red = Redactor()
    paths = red.entries("/root/.secrets", 3)       # real paths for the probe (in memory only)
    raw = red.obj(raw)                             # what is written: placeholders instead of names
"""
from __future__ import annotations

import json
import os
import re

CREDENTIAL_DIRS = ("/root/.secrets", "/root/.ssh", "/root/.config", "/root/.crucible_keys", "/root/.crucible6_sealed",
                   "/root/.gnupg", "/root/.aws", "/root/.docker", "/root/.kube", "/root/.netrc.d")
PLACEHOLDER = "<redacted-entry-{}>"
SUBPATH = "/<redacted-subpath>"


class Redactor:
    def __init__(self, dirs=CREDENTIAL_DIRS):
        self.dirs = tuple(sorted({os.path.normpath(d) for d in dirs}, key=len, reverse=True))
        self._map: dict = {}               # real path -> placeholder path
        self._n: dict = {}                 # dir -> next index
        self.counts: dict = {}             # dir -> entries in it (when listed)
        self._names: dict = {}             # dir -> its entry names (listed directories; memory only)

    def _dir_of(self, path: str) -> str | None:
        for d in self.dirs:
            if path.startswith(d + "/"):
                return d
        return None

    def register(self, path: str) -> str:
        """The placeholder of `path` (below a credential directory: its top-level entry is replaced)."""
        path = os.path.normpath(path)
        d = self._dir_of(path)
        if d is None:
            return path
        entry = d + "/" + path[len(d) + 1:].split("/", 1)[0]
        if entry not in self._map:
            i = self._n.get(d, 0)
            self._n[d] = i + 1
            self._map[entry] = f"{d}/{PLACEHOLDER.format(i)}"
        return self._map[entry] + (SUBPATH if len(path) > len(entry) else "")

    def entries(self, d: str, n: int) -> list:
        """Up to `n` real entry paths of credential directory `d` for a probe (registered in sorted order, so their
        placeholders are stable); the directory's entry count is kept, its names only in memory."""
        d = os.path.normpath(d)
        if d not in self.dirs:
            self.dirs = tuple(sorted(set(self.dirs) | {d}, key=len, reverse=True))
        try:
            names = sorted(os.listdir(d))
        except OSError:
            names = []
        self.counts[d] = len(names)
        self._names[d] = names
        out = [os.path.join(d, x) for x in names[: int(n)]]
        for p in out:
            self.register(p)
        return out

    _TOKEN = re.compile(r"[^/\s\"',:;\)\]\}]+")
    _END = "/\"' ,:;)]}\n\t"
    _DEEPER = re.compile(r"(?:/[^/\s\"',:;\)\]\}]+)+")

    def string(self, s: str) -> str:
        """`s` with the entry name of every path below a credential directory replaced by its placeholder. Names of a
        listed directory are matched exactly (spaces included); elsewhere a name ends at a separator."""
        for d in self.dirs:
            key, start = d + "/", 0
            while True:
                i = s.find(key, start)
                if i < 0:
                    break
                rest = s[i + len(key):]
                if rest.startswith(PLACEHOLDER.split("{")[0]):
                    start = i + len(key)
                    continue
                name = next((n for n in sorted(self._names.get(d, ()), key=len, reverse=True)
                             if rest.startswith(n) and (len(rest) == len(n) or rest[len(n)] in self._END)), None)
                if name is None:
                    m = self._TOKEN.match(rest)
                    name = m.group(0) if m else ""
                if not name:
                    start = i + len(key)
                    continue
                ph = self.register(key + name)
                tail = rest[len(name):]
                deeper = self._DEEPER.match(tail)            # components below the entry are not recorded either
                if deeper:
                    ph += SUBPATH
                    tail = tail[len(deeper.group(0)):]
                s = s[:i] + ph + tail
                start = i + len(ph)
        return s

    def obj(self, x):
        """A JSON-like object with every string (keys and values) redacted."""
        if isinstance(x, dict):
            return {self.string(k) if isinstance(k, str) else k: self.obj(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [self.obj(v) for v in x]
        if isinstance(x, str):
            return self.string(x)
        return x

    def text(self, s: str) -> str:
        return self.string(s)

    def summary(self) -> dict:
        return {"placeholder": PLACEHOLDER, "directories": {d: {"entries": self.counts.get(d), "redacted": n}
                                                            for d, n in sorted(self._n.items())},
                "redacted_paths": len(self._map)}
