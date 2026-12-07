"""Jail-directory hygiene attributed to the run: E11/v6.1 C22'.

Deviation record. E11/v6 C22 FAILED at its registration commit 134aaae8a: it listed every per-run entry that
appeared in the shared jail directory during the run and was still there at its end. All six entries it listed
belonged to a concurrent full test suite of another session (uid claims named that suite's xdist worker; its entries
changed after the run had exited). C22' counts only entries attributable to the run:

- every entry the run's processes created through fs.per_run_dir (the run journal, fs.JOURNAL_ENV, set by the run and
  inherited by its descendants, never by roles), counted while it is present, and also when it is gone but the run
  never removed it (another process's sweep must not hide a leak);
- every present per-run entry owned by a uid whose current claim names a process of the run (one that wrote to the
  journal, or a live descendant of the orchestrator), or a uid the run claimed whose claim is now released;
- the in-process Track A directories (bundle.in_process, prefix inproc-) go through fs.per_run_dir, so they are
  journal entries.

Everything else present is recorded as foreign and does not count. Two controls run with the measurement:
- a positive control plants, after the run's own measurement, one entry for each attribution rule (journal entry
  left present; journal entry deleted by someone other than the run; unjournaled directory owned by a uid the run
  claims; inproc- through fs.per_run_dir). C22' must list exactly the plants; they are then removed and the claim
  released;
- a concurrency control: a process outside the run's process tree (double-forked into its own session, without the
  journal variable) claims a uid and keeps per-run entries (orchestrator-, inproc- and a uid-owned simulator-) for
  the whole run, holding them open like a live cluster, and churns short-lived entries. The v6 window rule lists
  its entries; C22' must not.
"""
from __future__ import annotations

import json
import os
import select
import shutil
import subprocess
import sys
import tempfile
import time

from . import fs


# ---------------------------------------------------------------------------------------------- journal
class Journal:
    """The run journal: a private file named by fs.JOURNAL_ENV for this process and its descendants."""

    def __init__(self):
        self.dir = tempfile.mkdtemp(prefix="c6-jail-journal-")
        self.path = os.path.join(self.dir, "journal.jsonl")
        self.prev = os.environ.get(fs.JOURNAL_ENV)
        self.root_pid = os.getpid()
        os.environ[fs.JOURNAL_ENV] = self.path
        fs.journal("begin")

    def records(self) -> list:
        try:
            with open(self.path) as fh:
                return [json.loads(ln) for ln in fh if ln.strip()]
        except OSError:
            return []

    def close(self) -> None:
        if self.prev is None:
            os.environ.pop(fs.JOURNAL_ENV, None)
        else:
            os.environ[fs.JOURNAL_ENV] = self.prev
        shutil.rmtree(self.dir, ignore_errors=True)


def _ident(pid: int) -> str | None:
    try:
        return f"{pid} {fs._proc_start(pid)}"
    except (OSError, IndexError):
        return None


def live_tree(root: int) -> set:
    """'pid start' of `root` and of its live descendants."""
    parent = {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                with open(f"/proc/{d}/stat") as fh:
                    parent[int(d)] = int(fh.read().rsplit(")", 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                pass
    tree, todo = set(), [root]
    while todo:
        p = todo.pop()
        if p in tree:
            continue
        tree.add(p)
        todo += [c for c, pp in parent.items() if pp == p]
    return {i for i in (_ident(p) for p in tree) if i}


def _claim_of(uid: int) -> str | None:
    try:
        with open(os.path.join(fs.base(), "uid-claims", str(int(uid)))) as fh:
            return " ".join(fh.read().split()[:2])
    except OSError:
        return None


def attribute(records: list, root_pid: int) -> dict:
    """C22': the per-run entries of the jail directory attributable to the run (see the module docstring)."""
    created, removed, claimed, procs = {}, {}, set(), set()
    for r in records:
        procs.add(f"{r['pid']} {r['start']}")
        if r["op"] == "create":
            created[r["entry"]] = r
        elif r["op"] == "remove":
            removed[r["entry"]] = r
        elif r["op"] == "claim":
            claimed.add(int(r["uid"]))
    procs |= live_tree(root_pid)
    b = fs.base()
    present = {e for e in os.listdir(b) if e.startswith(fs.PER_RUN_PREFIXES)}
    run_left, foreign = [], []
    for e in sorted(present | set(created)):
        p = os.path.join(b, e)
        why = []
        try:
            st = os.lstat(p)
        except FileNotFoundError:
            st = None
        if e in created:
            if st is not None:
                why.append("journal: created by the run, present")
            elif e not in removed:
                why.append("journal: created by the run, never removed by it")
        if st is not None and st.st_uid:
            claim = _claim_of(st.st_uid)
            if claim is not None and claim in procs:
                why.append("uid claim: claimed by a process of the run")
            elif claim is None and st.st_uid in claimed:
                why.append("uid claim: claimed by the run, released")
        if why:
            run_left.append({"entry": e, "why": why})
        elif st is not None:
            foreign.append(e)
    return {"run_left": run_left, "foreign_present": foreign,
            "journal": {"records": len(records), "created": len(created), "removed": len(removed),
                        "uids_claimed": len(claimed), "processes": len(procs)}}


def window_rule(before: list) -> list:
    """E11/v6 C22's rule: per-run entries that appeared since `before` and are present."""
    return sorted(e for e in set(os.listdir(fs.base())) - set(before) if e.startswith(fs.PER_RUN_PREFIXES))


# ---------------------------------------------------------------------------------------------- concurrency control
_FOREIGN = r"""
import json, os, select, sys, time
os.environ.pop(%(env)r, None)
if os.fork():
    os._exit(0)                                   # the worker is reparented: it is not in the run's process tree
os.setsid()
sys.path.insert(0, %(src)r)
from crucible6.iso import fs
assert fs.JOURNAL_ENV not in os.environ
uid = fs.claim_uid("simulator")
keep = [fs.per_run_dir("orchestrator-"), fs.per_run_dir("inproc-"), fs.per_run_dir("simulator-")]
os.chown(keep[2], uid, uid)
held = [os.open(d, os.O_RDONLY | os.O_DIRECTORY) for d in keep]          # in use, as a live cluster's run_dir
print(json.dumps({"pid": os.getpid(), "ppid": os.getppid(), "uid": uid,
                  "entries": [os.path.basename(d) for d in keep]}), flush=True)
churned, deadline = 0, time.time() + %(life)r
while time.time() < deadline:
    r, _, _ = select.select([sys.stdin], [], [], %(every)r)
    if r and not sys.stdin.buffer.read1(1):
        break                                     # EOF: the run stopped the control (or died)
    d = fs.per_run_dir("chroot-")                 # short-lived entries, like a test suite's clusters
    fs.remove_per_run(d)
    churned += 1
for fd in held:
    os.close(fd)
for d in keep:
    fs.remove_per_run(d)
fs.release_uid(uid)
print(json.dumps({"done": True, "churned": churned,
                  "left": [os.path.basename(d) for d in keep if os.path.lexists(d)]}), flush=True)
"""


class ForeignJailUser:
    """An unrelated jail-directory user for the whole run (the concurrency control)."""

    def __init__(self, every_s: float = 2.0, life_s: float = 4 * 3600.0):
        self.every_s, self.life_s = every_s, life_s
        self.proc = self.info = self.result = None

    def start(self) -> dict:
        code = _FOREIGN % {"env": fs.JOURNAL_ENV, "src": fs.src_root(), "life": self.life_s, "every": self.every_s}
        env = {"PATH": "/usr/bin:/bin", "LC_ALL": "C"}
        self.proc = subprocess.Popen([sys.executable, "-I", "-B", "-c", code], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, env=env, start_new_session=True, close_fds=True)
        self.proc.wait(60)                        # the intermediate exits at once; the worker keeps the pipes
        self.info = json.loads(self._line(60))
        return self.info

    def _line(self, timeout: float) -> str:
        r, _, _ = select.select([self.proc.stdout], [], [], timeout)
        if not r:
            raise RuntimeError("the concurrency control did not answer")
        return self.proc.stdout.readline().decode()

    def stop(self) -> dict:
        if self.proc is None or self.result is not None:
            return self.result or {}
        try:
            self.proc.stdin.close()
            self.result = json.loads(self._line(60))
        except (RuntimeError, ValueError, OSError) as e:
            self.result = {"done": False, "error": repr(e)}
        for e in (self.info or {}).get("entries", []):      # never leave the control's entries behind
            p = os.path.join(fs.base(), e)
            if os.path.lexists(p):
                shutil.rmtree(p, ignore_errors=True)
                self.result.setdefault("removed_by_run", []).append(e)
        self.proc.stdout.close()
        return self.result


# ---------------------------------------------------------------------------------------------- measurement
def _plants() -> tuple[dict, int]:
    """One per-run entry for each attribution rule, made by this (run) process and not removed."""
    present = fs.per_run_dir("orchestrator-")             # journal entry, present
    gone = fs.per_run_dir("chroot-")                      # journal entry, then deleted by someone else
    shutil.rmtree(gone)                                   # (not through fs.remove_per_run: not the run's removal)
    uid = fs.claim_uid("simulator")
    owned = tempfile.mkdtemp(prefix="simulator-", dir=fs.base())      # not journaled: the uid claim rule alone
    os.chown(owned, uid, uid)
    inproc = fs.per_run_dir("inproc-")                    # as bundle.in_process creates it
    return {"journal_present": os.path.basename(present), "journal_never_removed": os.path.basename(gone),
            "uid_claim": os.path.basename(owned), "inproc": os.path.basename(inproc)}, uid


def measure(before: list, journal: Journal, foreign: ForeignJailUser | None) -> dict:
    """E11/v6.1 C22' raw record. Call after every cluster of the run has closed."""
    out = {"window_rule_v6": window_rule(before)}
    out["run"] = attribute(journal.records(), journal.root_pid)
    if foreign is not None and foreign.info:
        ents = foreign.info["entries"]
        out["concurrency_control"] = {
            "entries": ents, "pid_alive": _ident(foreign.info["pid"]) is not None,
            "pid_outside_run_tree": _ident(foreign.info["pid"]) not in live_tree(journal.root_pid),
            "present_at_measurement": [e for e in ents if os.path.lexists(os.path.join(fs.base(), e))],
            "listed_by_window_rule_v6": [e for e in ents if e in out["window_rule_v6"]],
            "attributed_to_run": [e for e in ents if e in {x["entry"] for x in out["run"]["run_left"]}],
            "classified_foreign": [e for e in ents if e in out["run"]["foreign_present"]]}
    plants, uid = _plants()
    try:
        with_plants = attribute(journal.records(), journal.root_pid)
    finally:
        for k, e in plants.items():
            p = os.path.join(fs.base(), e)
            if k == "uid_claim":
                shutil.rmtree(p, ignore_errors=True)
            elif k != "journal_never_removed":
                fs.remove_per_run(p)
        fs.release_uid(uid)
    real = {x["entry"] for x in out["run"]["run_left"]}
    out["positive_control"] = {
        "plants": plants,
        "found": {k: next((x["why"] for x in with_plants["run_left"] if x["entry"] == e), None)
                  for k, e in plants.items()},
        "extra": sorted({x["entry"] for x in with_plants["run_left"]} - set(plants.values()) - real),
        "removed_after": all(not os.path.lexists(os.path.join(fs.base(), e)) for e in plants.values()),
        "claim_released": _claim_of(uid) is None}
    if foreign is not None:
        out["concurrency_control_stop"] = foreign.stop()
    sw = fs.sweep(force=True)
    out["sweep"] = {k: v for k, v in sw.items() if k != "removed"}
    out["cap"] = fs.BASE_CACHE_BYTES
    return out
