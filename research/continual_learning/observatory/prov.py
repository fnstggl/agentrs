"""Provenance: source-file registry (sha256 + git commit) and the derivation registry.

Every number rendered on a page and every plotted series is produced by a *derivation*: a pure function
``fn(coll, **args)`` registered here under a name. The build records (name, args, value, input files with sha256);
tests re-load the artefacts from disk, re-execute the derivation and compare. A value that is not produced by a
registered derivation cannot be rendered by ``html.Ctx.num`` (the only number-emitting helper).
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

GITHUB_BLOB = "https://github.com/fnstggl/agentrs/blob/{commit}/research/continual_learning/{path}"

DERIV: dict[str, Callable[..., Any]] = {}


def deriv(name: str):
    """Register a derivation under ``name``. Derivations must be deterministic functions of the loaded artefacts."""

    def deco(fn):
        if name in DERIV and DERIV[name] is not fn:
            raise ValueError(f"duplicate derivation {name}")
        DERIV[name] = fn
        return fn

    return deco


def jsonable(v: Any) -> Any:
    """Normalise a derivation result to plain JSON (NaN/inf -> None, numpy -> python)."""
    if isinstance(v, dict):
        return {str(k): jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return [jsonable(x) for x in v.tolist()]
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return None if (math.isnan(f) or math.isinf(f)) else f
    return v


def same(a: Any, b: Any, rtol: float = 1e-9, atol: float = 1e-12) -> bool:
    """Structural equality of two jsonable values with float tolerance (used by tests and self-checks)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k], rtol, atol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y, rtol, atol) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=rtol, abs_tol=atol)
    return a == b


@dataclass
class Src:
    path: str                 # relative to the research root
    sha256: str
    commit: Optional[str]     # last commit that touched the file (None: never committed)
    state: str                # "committed" | "modified" | "untracked"

    def to_json(self) -> dict:
        return {"path": self.path, "sha256": self.sha256, "commit": self.commit, "state": self.state}

    @property
    def commit_url(self) -> Optional[str]:
        if not self.commit or self.state != "committed":
            return None
        return GITHUB_BLOB.format(commit=self.commit, path=self.path)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class GitIndex:
    """Map research-root-relative paths to the last commit that touched them (one `git log` pass)."""

    def __init__(self, root: Path):
        self.root = root
        self.last: dict[str, str] = {}
        self.dirty: dict[str, str] = {}
        self.head: Optional[str] = None
        self.prefix = ""
        try:
            top = subprocess.run(["git", "-C", str(root), "rev-parse", "--show-toplevel"], capture_output=True,
                                 text=True, timeout=30, check=True).stdout.strip()
            self.prefix = str(root.resolve().relative_to(Path(top).resolve())).replace("\\", "/")
            if self.prefix == ".":
                self.prefix = ""
            self.head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                                       timeout=30, check=True).stdout.strip()
            out = subprocess.run(["git", "-C", top, "log", "--format=%x00%H", "--name-only", "--", self.prefix or "."],
                                 capture_output=True, text=True, timeout=120, check=True).stdout
            commit = None
            for line in out.splitlines():
                if line.startswith("\x00"):
                    commit = line[1:].strip()
                    continue
                line = line.strip()
                if not line or commit is None:
                    continue
                rel = self._rel(line)
                if rel is not None and rel not in self.last:
                    self.last[rel] = commit
            st = subprocess.run(["git", "-C", top, "status", "--porcelain", "--ignored", "--", self.prefix or "."],
                                capture_output=True, text=True, timeout=120, check=True).stdout
            for line in st.splitlines():
                code, path = line[:2], line[3:].strip().strip('"')
                rel = self._rel(path)
                if rel is not None:
                    self.dirty[rel] = {"??": "untracked", "!!": "ignored"}.get(code, "modified")
        except (OSError, subprocess.SubprocessError, ValueError):
            pass

    def _rel(self, repo_path: str) -> Optional[str]:
        if not self.prefix:
            return repo_path
        if repo_path.startswith(self.prefix + "/"):
            return repo_path[len(self.prefix) + 1:]
        return None

    def info(self, rel: str) -> tuple[Optional[str], str]:
        """(last commit, state); state in committed | modified | untracked | ignored (by a .gitignore rule)."""
        if rel in self.dirty:
            return self.last.get(rel), self.dirty[rel]
        # `git status` reports a wholly untracked / ignored directory once, as "dir/"
        parts = rel.split("/")
        for k in range(len(parts) - 1, 0, -1):
            d = "/".join(parts[:k]) + "/"
            if d in self.dirty:
                return self.last.get(rel), self.dirty[d]
        if rel in self.last:
            return self.last[rel], "committed"
        return None, "untracked"


class SourceRegistry:
    """Loads raw files once, records their sha256 and git state."""

    def __init__(self, root: Path):
        self.root = root
        self.git = GitIndex(root)
        self.srcs: dict[str, Src] = {}
        self._json_cache: dict[str, Any] = {}

    def src(self, rel: str) -> Src:
        if rel not in self.srcs:
            p = self.root / rel
            commit, state = self.git.info(rel)
            self.srcs[rel] = Src(rel, sha256_file(p), commit, state)
        return self.srcs[rel]

    def json(self, rel: str) -> Any:
        if rel not in self._json_cache:
            self.src(rel)
            with open(self.root / rel) as f:
                if rel.endswith(".jsonl"):
                    self._json_cache[rel] = [json.loads(l) for l in f if l.strip()]
                else:
                    self._json_cache[rel] = json.load(f)
        return self._json_cache[rel]

    def text(self, rel: str) -> str:
        self.src(rel)
        return (self.root / rel).read_text(errors="replace")

    def npz(self, rel: str) -> dict:
        self.src(rel)
        with np.load(self.root / rel, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}


def resolve_pointer(doc: Any, pointer: str) -> Any:
    """RFC-6901-style pointer ("/a/0/b"); '~1' = '/', '~0' = '~'."""
    if pointer in ("", "/"):
        return doc
    cur = doc
    for raw in pointer.lstrip("/").split("/"):
        tok = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, list):
            cur = cur[int(tok)]
        else:
            cur = cur[tok]
    return cur


def ptr(*parts: Any) -> str:
    return "/" + "/".join(str(p).replace("~", "~0").replace("/", "~1") for p in parts)
