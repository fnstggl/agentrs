"""Minimal git plumbing for the knowledge repository (the repository directory is its own git repo).

Isolated from the user's git configuration (no global/system config, no hooks, no signing) so commits are
reproducible and never blocked by local settings.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

IDENTITY = ("swm2-knowledge", "knowledge@swm2.invalid")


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
        })
        self.env = env

    def run(self, *args: str, input: bytes | None = None, check: bool = True) -> bytes:
        cmd = ["git", "-C", str(self.root), "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false",
               "-c", "core.quotepath=false", "-c", "core.autocrlf=false", "-c", "core.fsync=committed",
               "-c", "gc.auto=0", *args]
        p = subprocess.run(cmd, input=input, capture_output=True, env=self.env)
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

    def changed_paths(self, a: str, b: str) -> list[tuple[str, str]]:
        """[(status letter, path)] between two revisions."""
        raw = self.out("diff", "--name-status", "--no-renames", a, b)
        out = []
        for line in raw.splitlines():
            if line.strip():
                st, path = line.split("\t", 1)
                out.append((st[0], path))
        return out
