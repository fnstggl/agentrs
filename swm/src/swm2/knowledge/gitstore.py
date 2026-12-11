"""Minimal git plumbing for the knowledge repository (the repository directory is its own git repo).

Isolated from the user's git configuration (no global/system config, no hooks, no signing) so commits are
reproducible and never blocked by local settings.

Authorship: every commit names its writer. ``git_identity(author)`` maps a transaction's author string
(``learner/L2``, ``learner:E4``, ``reviewer:x``, ``human:hand-edit``, ...) to a git name ``<class>:<detail>`` and a
synthetic address ``<class>.<detail>@swm2-knowledge.invalid`` used for both author and committer, so
``git log --format=%an`` tells learner writes from hand edits. ``IDENTITY`` is the single fixed identity of
repositories written before per-transaction authorship (reported as ``unattributed``).
"""
from __future__ import annotations

import contextlib
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Iterator

IDENTITY = ("swm2-knowledge", "knowledge@swm2.invalid")  # legacy: one identity for every commit
AUTHOR_EMAIL_DOMAIN = "swm2-knowledge.invalid"  # fixed synthetic domain (RFC 2606 .invalid) of every writer
_CLASS_BAD = re.compile(r"[^a-z0-9_-]+")
_LOCAL_BAD = re.compile(r"[^a-z0-9_-]+")
_GIT_CRUD = " .,:;<>\"'\\"  # git trims these from the ends of an identity name


def canonical_author(author: str | None) -> str:
    """``'learner/L2'`` -> ``'learner:L2'``; ``'learner:E4'`` unchanged; ``'bench'`` -> ``'bench'``. The class is the
    part before the first ``:`` or ``/`` (lower-cased, ``[a-z0-9_-]``); the detail is kept as written (one line,
    no ``<`` / ``>``, which git forbids in names)."""
    s = " ".join(str(author or "").replace("<", " ").replace(">", " ").split())
    cuts = [i for i in (s.find(":"), s.find("/")) if i >= 0]
    cls, detail = (s[: min(cuts)], s[min(cuts) + 1:]) if cuts else (s, "")
    cls = _CLASS_BAD.sub("-", cls.strip().lower()).strip("-") or "unknown"
    detail = detail.strip(_GIT_CRUD)
    return f"{cls}:{detail}" if detail else cls


def author_class(name: str) -> str:
    """The author class of a canonical name: ``'learner:L2'`` -> ``'learner'``."""
    return name.split(":", 1)[0]


def git_identity(author: str | None) -> tuple[str, str]:
    """(git name, git email) recorded as author and committer of a commit written by ``author``."""
    name = canonical_author(author)
    local = _LOCAL_BAD.sub(".", name.lower()).strip(".")[:64].strip(".") or "unknown"
    return name, f"{local}@{AUTHOR_EMAIL_DOMAIN}"


class GitError(RuntimeError):
    pass


class Git:
    def __init__(self, root: Path):
        self.root = Path(root)
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env.update({
            "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_TERMINAL_PROMPT": "0",
            "GIT_AUTHOR_NAME": IDENTITY[0], "GIT_AUTHOR_EMAIL": IDENTITY[1],
            "GIT_COMMITTER_NAME": IDENTITY[0], "GIT_COMMITTER_EMAIL": IDENTITY[1], "LC_ALL": "C",
            # readers never take index.lock (``git status`` would refresh the index opportunistically), so a lock
            # file found by a writer holding the repository lock is always left by a dead process
            "GIT_OPTIONAL_LOCKS": "0",
        })
        self.env = env

    @contextlib.contextmanager
    def identity(self, name: str, email: str) -> Iterator[None]:
        """Author and committer of the commits made inside the block."""
        saved = {k: self.env[k] for k in ("GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_COMMITTER_NAME",
                                         "GIT_COMMITTER_EMAIL")}
        self.env.update(GIT_AUTHOR_NAME=name, GIT_AUTHOR_EMAIL=email, GIT_COMMITTER_NAME=name,
                        GIT_COMMITTER_EMAIL=email)
        try:
            yield
        finally:
            self.env.update(saved)

    def _cmd(self, *args: str, input: bytes | None = None) -> subprocess.CompletedProcess:
        cmd = ["git", "-C", str(self.root), "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false",
               "-c", "core.quotepath=false", "-c", "core.autocrlf=false", "-c", "core.fsync=committed",
               "-c", "gc.auto=0", *args]
        return subprocess.run(cmd, input=input, capture_output=True, env=self.env)

    def run(self, *args: str, input: bytes | None = None, check: bool = True) -> bytes:
        p = self._cmd(*args, input=input)
        if check and p.returncode != 0:
            raise GitError(f"git {' '.join(args[:3])} failed ({p.returncode}): {p.stderr.decode(errors='replace')[-800:]}")
        return p.stdout

    def out(self, *args: str, check: bool = True) -> str:
        return self.run(*args, check=check).decode("utf-8", errors="replace").strip()

    # ------------------------------------------------------------------------------------------------ ops
    def init(self) -> None:
        self.run("init", "-q", "-b", "main")

    def head(self) -> str | None:
        p = self.run("rev-parse", "--verify", "-q", "HEAD", check=False)
        s = p.decode().strip()
        return s or None

    def resolve(self, rev: str) -> str:
        s = self.out("rev-parse", "--verify", "-q", f"{rev}^{{commit}}", check=False)
        if not s:
            raise GitError(f"unknown snapshot {rev!r}")
        return s

    def tree_of(self, rev: str = "HEAD") -> str:
        return self.out("rev-parse", f"{rev}^{{tree}}")

    def is_dirty(self) -> bool:
        return bool(self.out("status", "--porcelain", "--untracked-files=all"))

    def dirty_paths(self) -> list[str]:
        raw = self.run("status", "--porcelain", "--untracked-files=all").decode("utf-8", errors="replace")
        return [ln[3:] for ln in raw.split("\n") if len(ln) > 3]

    def stale_locks(self) -> list[Path]:
        """git's own lock files (index.lock, HEAD.lock, ref locks) -- left behind when git itself is killed."""
        g = self.root / ".git"
        if not g.is_dir():
            return []
        out = [p for p in g.glob("*.lock") if p.is_file()]
        if (g / "refs").is_dir():
            out += [p for p in (g / "refs").rglob("*.lock") if p.is_file()]
        return sorted(out)

    def clear_stale_locks(self, grace_s: float = 2.0) -> list[str]:
        """Remove git lock files. Call only while holding the repository's writer lock: then no live writer can
        own them. A lock younger than ``grace_s`` gets that long to disappear first (a git child orphaned by a
        killed parent may still be finishing its commit). Returns the removed paths (relative to the root)."""
        locks = self.stale_locks()
        deadline = time.time() + grace_s
        while locks and time.time() < deadline and any(time.time() - _mtime(p) < grace_s for p in locks):
            time.sleep(0.05)
            locks = self.stale_locks()
        removed = []
        for p in locks:
            try:
                p.unlink()
                removed.append(p.relative_to(self.root).as_posix())
            except FileNotFoundError:
                pass
        return removed

    def is_ancestor(self, a: str, b: str) -> bool:
        """Is commit ``a`` an ancestor of (or equal to) commit ``b``?"""
        return self._cmd("merge-base", "--is-ancestor", a, b).returncode == 0

    def update_ref(self, ref: str, sha: str) -> None:
        self.run("update-ref", ref, sha)

    def refs(self, prefix: str) -> list[tuple[str, str]]:
        """[(ref name, sha)] under ``prefix`` (e.g. ``refs/swm2/discarded/``)."""
        raw = self.out("for-each-ref", "--format=%(refname) %(objectname)", prefix, check=False)
        return [tuple(ln.split(" ", 1)) for ln in raw.splitlines() if ln.strip()]  # type: ignore[misc]

    def reset_to(self, rev: str) -> None:
        """Move the current branch, index and working tree to ``rev`` (files absent there are removed)."""
        self.run("reset", "-q", "--hard", rev)
        self.run("clean", "-q", "-f", "-d")

    def commit_all(self, message: str, allow_empty: bool = False) -> str:
        self.run("add", "-A")
        args = ["commit", "-q", "--no-verify", "-m", message]
        if allow_empty:
            args.append("--allow-empty")
        self.run(*args)
        return self.out("rev-parse", "HEAD")

    def reset_hard(self) -> None:
        if self.head():
            self.run("reset", "-q", "--hard", "HEAD")
        self.run("clean", "-q", "-f", "-d")

    def read_tree_reset(self, rev: str) -> None:
        """Make index and working tree equal to ``rev``'s tree (files absent there are removed)."""
        self.run("read-tree", "--reset", "-u", rev)

    def ls_tree(self, rev: str, *paths: str) -> list[tuple[str, str]]:
        """[(path, blob sha)] of the files under ``paths`` at ``rev``."""
        raw = self.run("ls-tree", "-r", "-z", rev, "--", *paths)
        out = []
        for rec in raw.split(b"\0"):
            if not rec:
                continue
            meta, path = rec.split(b"\t", 1)
            _mode, typ, sha = meta.split(b" ")
            if typ == b"blob":
                out.append((path.decode("utf-8"), sha.decode()))
        return out

    def cat_blobs(self, shas: list[str]) -> dict[str, bytes]:
        if not shas:
            return {}
        raw = self.run("cat-file", "--batch", input=("\n".join(shas) + "\n").encode())
        out: dict[str, bytes] = {}
        i = 0
        while i < len(raw):
            nl = raw.index(b"\n", i)
            sha, _typ, size = raw[i:nl].split(b" ")
            n = int(size)
            out[sha.decode()] = raw[nl + 1: nl + 1 + n]
            i = nl + 1 + n + 1
        return out

    def log(self, limit: int = 50) -> list[dict]:
        fmt = "%H%x1f%T%x1f%ct%x1f%B%x1e"
        raw = self.out("log", f"-n{int(limit)}", f"--format={fmt}", check=False)
        out = []
        for rec in raw.split("\x1e"):
            rec = rec.strip("\n")
            if not rec:
                continue
            sha, tree, ct, msg = rec.split("\x1f", 3)
            out.append({"snapshot_id": sha, "tree_id": tree, "time": int(ct), "message": msg.strip()})
        return out

    def log_identities(self, rev: str = "HEAD") -> list[dict]:
        """Every commit reachable from ``rev``, newest first: sha, author/committer name and email, subject."""
        fmt = "%H%x1f%an%x1f%ae%x1f%cn%x1f%ce%x1f%s%x1e"
        raw = self.out("log", f"--format={fmt}", rev, check=False)
        out = []
        for rec in raw.split("\x1e"):
            rec = rec.strip("\n")
            if not rec:
                continue
            sha, an, ae, cn, ce, subj = rec.split("\x1f", 5)
            out.append({"sha": sha, "author": an, "email": ae, "committer": cn, "committer_email": ce,
                        "subject": subj})
        return out

    def first_writers(self, rev: str, *paths: str) -> dict[tuple[str, str], str]:
        """{(path, blob sha): sha of the oldest commit reachable from ``rev`` that wrote that exact blob there}."""
        raw = self.run("log", "--reverse", "--root", "--raw", "--no-abbrev", "--no-renames", "--format=@@%H",
                       rev, "--", *paths, check=False).decode("utf-8", errors="replace")
        first: dict[tuple[str, str], str] = {}
        cur = ""
        for ln in raw.split("\n"):  # (not splitlines: it also splits on \x1c-\x1e)
            if ln.startswith("@@"):
                cur = ln[2:].strip()
            elif ln.startswith(":") and "\t" in ln:
                meta, path = ln.split("\t", 1)
                parts = meta.split()
                if len(parts) >= 5 and not parts[4].startswith("D"):
                    first.setdefault((path, parts[3]), cur)
        return first

    def changed_paths(self, a: str, b: str) -> list[tuple[str, str]]:
        """[(status letter, path)] between two revisions."""
        raw = self.out("diff", "--name-status", "--no-renames", a, b)
        out = []
        for line in raw.splitlines():
            if line.strip():
                st, path = line.split("\t", 1)
                out.append((st[0], path))
        return out


def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except OSError:
        return 0.0
