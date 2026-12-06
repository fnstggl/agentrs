"""Per-learner disk budget (C6-ISO-2, review R-E11-2): what a learner holds on disk, measured by the orchestrator.

`held(work, pid, uid)` -> (bytes, entries, unmeasured): the blocks of every file under the learner's private directory
(a listing), plus the files it keeps open after unlinking them (/proc/<pid>/task/*/fd, read under the learner's own
filesystem uid: root here has no CAP_SYS_PTRACE), plus a flag when a deleted file of the directory is kept alive by a
memory mapping alone (its size cannot be read without privileges). `launcher.Role` runs `Watchdog` for every jailed
learner: above the configured budget (bytes or entries), or on an unmeasurable mapping, it kills the learner's process
group, records the event in the orchestrator's run directory (watchdog.jsonl) and the role (`Role.stopped`), and
empties the directory. Ported from the Crucible 5 learner host (metering.held_bytes, DEFECTS DEF-O-17/DEF-O-24).
"""
from __future__ import annotations

import ctypes
import json
import os
import shutil
import threading
import time

POLL_S = 0.05
_libc = ctypes.CDLL(None, use_errno=True)


def dir_usage(top: str, max_entries: int) -> tuple[int, int]:
    total, n = 0, 0
    for dp, dns, fns in os.walk(top):
        for x in dns + fns:
            n += 1
            if n > max_entries:
                return total, n
            try:
                st = os.lstat(os.path.join(dp, x))
            except OSError:
                continue
            total += st.st_blocks * 512
    return total, n


def _as_fsuid(uid: int, fn):
    """Run `fn` on this thread with filesystem uid and gid `uid` (a role's gid equals its uid): the kernel then lets
    the orchestrator read the learner's /proc/<pid>/fd links as it would let the learner itself."""
    pg = _libc.setfsgid(int(uid))
    pu = _libc.setfsuid(int(uid))
    try:
        return fn()
    finally:
        _libc.setfsuid(pu)
        _libc.setfsgid(pg)


def held_deleted(pid: int, uid: int, prefix: str) -> tuple[int, bool]:
    """(bytes of deleted files under `prefix` the process holds open, whether one is held by a mapping only)."""
    def scan():
        total, seen, unmeasured = 0, set(), False
        try:
            tasks = os.listdir(f"/proc/{pid}/task")
        except OSError:
            tasks = []
        for tid in tasks:
            d = f"/proc/{pid}/task/{tid}/fd"
            try:
                fds = os.listdir(d)
            except OSError:
                continue
            for fd in fds:
                try:
                    t = os.readlink(f"{d}/{fd}")
                    if not (t.endswith(" (deleted)") and t.startswith(prefix)):
                        continue
                    st = os.stat(f"{d}/{fd}")
                except OSError:
                    continue
                if (st.st_dev, st.st_ino) not in seen:
                    seen.add((st.st_dev, st.st_ino))
                    total += st.st_blocks * 512
        try:
            with open(f"/proc/{pid}/maps") as fh:
                for line in fh:
                    if line.rstrip().endswith("(deleted)") and prefix in line:
                        ino = int(line.split()[4])
                        if not any(i == ino for _, i in seen):
                            unmeasured = True
        except (OSError, ValueError, IndexError):
            pass
        return total, unmeasured
    return _as_fsuid(uid, scan)


def held(work: str, pid: int | None, uid: int | None, max_entries: int) -> tuple[int, int, bool]:
    b, n = dir_usage(work, max_entries)
    hidden, unmeasured = (0, False)
    if pid and uid is not None:
        hidden, unmeasured = held_deleted(pid, uid, work.rstrip("/") + "/")
    return b + hidden, n, unmeasured


class Watchdog(threading.Thread):
    def __init__(self, role, budget: int, max_entries: int, log_path: str):
        super().__init__(daemon=True, name=f"disk-watchdog-{role.role}")
        self.role, self.budget, self.max_entries, self.log_path = role, int(budget), int(max_entries), log_path
        self.peak = 0

    def run(self) -> None:
        r = self.role
        while r.proc is not None and r.proc.poll() is None:
            b, n, unmeasured = held(r.work, getattr(r, "pid", None), r.proc_uid if r.jail else None,
                                    self.max_entries)
            self.peak = max(self.peak, b)
            if b > self.budget or n > self.max_entries or unmeasured:
                why = ("a deleted file of its directory is kept alive by a memory mapping alone (unmeasurable)"
                       if unmeasured else f"{b} bytes held (directory + deleted files kept open) in {n} entries; "
                                          f"budget {self.budget} bytes, {self.max_entries} entries")
                r.stopped = {"reason": "disk budget exceeded", "detail": why, "bytes": b, "entries": n,
                             "budget": self.budget, "max_entries": self.max_entries, "uid": r.proc_uid,
                             "t": time.time()}
                r.kill()
                with open(self.log_path, "a") as fh:
                    fh.write(json.dumps(dict(r.stopped, role=r.role, work=r.work)) + "\n")
                for x in os.listdir(r.work):
                    p = os.path.join(r.work, x)
                    shutil.rmtree(p, ignore_errors=True) if os.path.isdir(p) and not os.path.islink(p) else \
                        os.unlink(p)
                return
            time.sleep(POLL_S)
