"""File-system access audit of an evaluator process (E9.C5(a); WS-O sign-off O-SIGNOFF-E9C5a/1, condition (A)).

    audit = FileAudit()
    with audit:
        ...                                   # e.g. the claim tester
    hits = audit.under([learner_root, ...])   # every access that resolves inside a declared root (must be empty)

Covered (Python audit events, sys.addaudithook; installed once per process, active only inside ``with``):
* ``open`` (builtins.open, io.open, pathlib, os.open, os.fdopen); a descriptor argument (fd reuse: ``open(fd)``,
  ``os.fdopen``) is resolved through /proc/self/fd; ``os.open(path, ..., dir_fd=fd)`` is resolved against the directory
  of ``fd`` (the ``open`` event carries no dir_fd, so os.open is wrapped while the audit is active);
* directory listings: ``os.listdir``, ``os.scandir`` (paths or descriptors), ``os.walk``, ``os.fwalk`` (with dir_fd),
  ``glob.glob`` and ``glob.glob/2`` (root_dir and dir_fd);
* ``mmap.__new__`` (the mapped descriptor's file);
* writes and process launches (os.mkdir / remove / rename / ..., shutil.*, subprocess.Popen, os.system, os.exec*);
* descriptors held by the process: /proc/self/fd is snapshotted on entry and on exit (descriptors opened before the
  window and read with os.read leave no audit event; a held descriptor inside a root is reported).
Relative paths resolve against the working directory at the event (or the event's root_dir / dir_fd).
Not covered: file access by C extensions that bypass the Python audit hooks (the kernel-level confirmation is WS-O's
E11/v5 C17).
"""
from __future__ import annotations

import os
import sys
import threading

EVENTS = frozenset({
    "open", "os.listdir", "os.scandir", "os.walk", "os.fwalk", "glob.glob", "glob.glob/2", "mmap.__new__",
    "os.chdir", "os.mkdir", "os.remove", "os.rename", "os.rmdir", "os.symlink", "os.link", "os.truncate", "os.chmod",
    "os.chown", "os.utime", "os.chflags", "os.lchflags", "os.lchmod", "os.lchown", "os.listxattr", "os.getxattr",
    "os.setxattr", "os.removexattr", "shutil.copyfile", "shutil.copymode", "shutil.copystat", "shutil.copytree",
    "shutil.rmtree", "shutil.move", "shutil.chown", "shutil.make_archive", "shutil.unpack_archive",
    "subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.startfile"})
_INSTALLED: list = []


def _fd_path(fd: int) -> str | None:
    try:
        return os.readlink(f"/proc/self/fd/{int(fd)}")
    except OSError:
        return None


def _as_path(p, base: str | None = None) -> str | None:
    """Absolute, normalised path of a path-like / bytes / descriptor argument (None if not a path)."""
    if isinstance(p, bool) or p is None:
        return None
    if isinstance(p, int):
        return _fd_path(p) if p >= 0 else None
    try:
        p = os.fsdecode(os.fspath(p))
    except TypeError:
        return None
    if not os.path.isabs(p):
        p = os.path.join(base or os.getcwd(), p)
    return os.path.normpath(p)


class FileAudit:
    def __init__(self):
        self.rows: list = []
        self.fds_start: dict = {}
        self.fds_end: dict = {}
        self._on = False
        self._local = threading.local()
        self._dir_base: str | None = None
        self._orig_open = None

    # -------------------------------------------------------------------------------------- the hook
    def _hook(self, event, args):
        if not self._on or event not in EVENTS or getattr(self._local, "busy", False):
            return
        self._local.busy = True
        try:
            self.rows.append({"event": event, "paths": self._paths(event, args)})
        except Exception as e:                          # noqa: BLE001 - never break the audited code
            self.rows.append({"event": event, "paths": [], "error": repr(e)[:200]})
        finally:
            self._local.busy = False

    def _paths(self, event, args) -> list:
        if event == "open":
            return [p for p in [_as_path(args[0], self._dir_base)] if p]
        if event in ("os.listdir", "os.scandir"):
            return [p for p in [_as_path("." if args[0] is None else args[0])] if p]
        if event == "os.fwalk":
            top, dir_fd = args[0], args[4] if len(args) > 4 else None
            return [p for p in [_as_path(top, _fd_path(dir_fd) if dir_fd is not None else None)] if p]
        if event == "glob.glob/2":
            pathname, _, root_dir, dir_fd = args[:4]
            base = _as_path(root_dir) if root_dir is not None else (_fd_path(dir_fd) if dir_fd is not None else None)
            return [p for p in [_as_path(pathname, base)] if p]
        if event == "mmap.__new__":
            return [p for p in [_fd_path(args[0]) if int(args[0]) >= 0 else None] if p]
        out = []
        for a in args:
            if isinstance(a, (list, tuple)):
                out += [p for p in (_as_path(x) for x in a) if p]
            elif isinstance(a, (str, bytes, os.PathLike)):
                p = _as_path(a)
                if p:
                    out.append(p)
        return out

    # -------------------------------------------------------------------------------------- os.open with dir_fd
    def _os_open(self, path, flags, mode=0o777, *, dir_fd=None):
        if dir_fd is None:
            return self._orig_open(path, flags, mode)
        prev, self._dir_base = self._dir_base, _fd_path(dir_fd)
        try:
            return self._orig_open(path, flags, mode, dir_fd=dir_fd)
        finally:
            self._dir_base = prev

    @staticmethod
    def _fds() -> dict:
        out = {}
        try:
            for name in os.listdir("/proc/self/fd"):
                p = _fd_path(int(name))
                if p:
                    out[int(name)] = p
        except OSError:
            pass
        return out

    # -------------------------------------------------------------------------------------- window
    def __enter__(self):
        if not _INSTALLED:
            sys.addaudithook(lambda e, a: [h._hook(e, a) for h in _INSTALLED])
        _INSTALLED.append(self)
        self.fds_start = self._fds()
        self._orig_open, os.open = os.open, self._os_open
        self._on = True
        return self

    def __exit__(self, *exc):
        self._on = False
        os.open = self._orig_open
        self.fds_end = self._fds()
        if self in _INSTALLED:
            _INSTALLED.remove(self)
        return False

    # -------------------------------------------------------------------------------------- results
    def under(self, roots) -> list:
        """Accesses (and held descriptors) that resolve inside any of ``roots``."""
        rs = [os.path.normpath(os.path.realpath(os.fspath(r))) for r in roots]

        def inside(p):
            q = os.path.normpath(os.path.realpath(p)) if os.path.isabs(p) else p
            return any(q == r or q.startswith(r + os.sep) for r in rs)
        hits = [r for r in self.rows if any(inside(p) for p in r["paths"])]
        hits += [{"event": f"fd held at {when}", "paths": [p]} for when, fds in (("start", self.fds_start),
                                                                                 ("end", self.fds_end))
                 for p in fds.values() if os.path.isabs(p) and inside(p)]
        return hits

    def summary(self) -> dict:
        ev: dict = {}
        for r in self.rows:
            ev[r["event"]] = ev.get(r["event"], 0) + 1
        return {"events": ev, "n": len(self.rows), "errors": sum(1 for r in self.rows if "error" in r)}


__all__ = ["FileAudit", "EVENTS"]
