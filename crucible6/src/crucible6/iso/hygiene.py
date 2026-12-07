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
        with open(os.path.join(fs._claim_dir(), str(int(uid)))) as fh:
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


# ---------------------------------------------------------------------------------------------- E11/v7 C22''
# Review M4_E11v6 R-E11v6-1 (C6-ISO-13): C22' saw only leaks of cooperating creators; a root-owned entry made directly
# by a run process, the same from a double-forked descendant, and an entry owned by a uid that an unjournaled
# descendant claims were classified foreign. C22'': the run owns a private jail directory (fs.use_base; the variable
# CRUCIBLE6_JAIL_DIR reaches every descendant), so everything in it is the run's and the window rule over it is exact.
# The journal is kept to say which creator made a leftover; uid claims stay host-wide (fs.UID_CLAIMS).
CACHE_PREFIXES = ("root-", "copy-", "site-", "client-", "code-", "closure-")     # caches a run may leave behind
PRIVATE_PREFIX = "crucible6-jail-run-"


def _cache_entry(e: str) -> bool:
    return e.startswith(CACHE_PREFIXES) or e == ".last-sweep"


def _owner_alive(path: str) -> bool:
    try:
        pid, start = open(os.path.join(path, ".owner")).read().split()[:2]
        return fs._proc_start(int(pid)) == start
    except (OSError, ValueError, IndexError):
        return False


def _du(path: str) -> int:
    n = 0
    for dp, _, fns in os.walk(path):
        for f in fns:
            try:
                n += os.lstat(os.path.join(dp, f)).st_size
            except OSError:
                pass
    return n


class PrivateBase:
    """A private jail directory for one evidence run, beside the shared one (same filesystem). Private directories
    whose owning run is gone are removed when a new one is made (disk safety: they hold learner-root bases)."""

    def __init__(self):
        parent = os.path.dirname(fs.SHARED_BASE)
        self.stale_removed = []
        for e in os.listdir(parent):
            p = os.path.join(parent, e)
            if e.startswith(PRIVATE_PREFIX) and os.path.isdir(p) and not _owner_alive(p):
                shutil.rmtree(p, ignore_errors=True)
                self.stale_removed.append(e)
        self.path = tempfile.mkdtemp(prefix=PRIVATE_PREFIX, dir=parent)
        os.chmod(self.path, 0o711)
        with open(os.path.join(self.path, ".owner"), "w") as fh:
            fh.write(_ident(os.getpid()) or "")
        os.chmod(os.path.join(self.path, ".owner"), 0o600)
        self.prev_env = {k: os.environ.get(k) for k in ("CRUCIBLE6_JAIL_DIR", fs.PRIVATE_ENV)}
        self.prev_base = fs.use_base(self.path)
        os.environ[fs.PRIVATE_ENV] = self.path
        self.removed = None

    def remove(self) -> dict:
        if self.removed is None:
            n = _du(self.path)
            shutil.rmtree(self.path, ignore_errors=True)
            self.removed = {"bytes": n, "gone": not os.path.lexists(self.path)}
        return self.removed

    def close(self) -> None:
        self.remove()
        fs.use_base(self.prev_base)
        for k, v in self.prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


_DESCENDANT = r"""
import json, os, sys, tempfile
if os.fork():
    os._exit(0)                                   # double fork: reparented, in its own session
os.setsid()
sys.path.insert(0, %(src)r)
from crucible6.iso import fs
kind = %(kind)r
if kind == "unjournaled_claim":
    os.environ.pop(fs.JOURNAL_ENV, None)
    uid = fs.claim_uid("simulator")
    d = tempfile.mkdtemp(prefix="simulator-", dir=fs.base())
    os.chown(d, uid, uid)
else:                                             # "root_direct": keeps the journal variable, bypasses per_run_dir
    uid, d = None, tempfile.mkdtemp(prefix="orchestrator-", dir=fs.base())
print(json.dumps({"pid": os.getpid(), "entry": os.path.basename(d), "dir": fs.base(), "uid": uid}), flush=True)
if kind == "unjournaled_claim":
    sys.stdin.read()                              # hold the claim until the run closes the pipe
    fs.release_uid(uid)
"""


class _Descendant:
    """A process of the run (it inherits the run's environment), double-forked out of the orchestrator's tree."""

    def __init__(self, kind: str):
        code = _DESCENDANT % {"src": fs.src_root(), "kind": kind}
        self.proc = subprocess.Popen([sys.executable, "-I", "-B", "-c", code], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, env=dict(os.environ), close_fds=True)
        self.proc.wait(60)
        r, _, _ = select.select([self.proc.stdout], [], [], 60)
        if not r:
            raise RuntimeError(f"the {kind} plant did not answer")
        self.info = json.loads(self.proc.stdout.readline().decode())

    def close(self) -> None:
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        self.proc.stdout.close()


def _label(e: str, recs: list, procs: set) -> list:
    why = []
    for r in recs:
        if r["op"] == "create" and r["entry"] == e:
            why.append(f"journal: created by pid {r['pid']} (cooperating creator)")
    try:
        uid = os.lstat(os.path.join(fs.base(), e)).st_uid
    except OSError:
        uid = 0
    if uid:
        claim = _claim_of(uid)
        why.append("uid claim: " + ("held by a process of the run" if claim in procs else
                                    "released" if claim is None else "held by a process outside the journal"))
    return why or ["no record: a non-cooperating creator (counted: the directory is the run's)"]


def leftovers(journal: Journal) -> dict:
    """C22'' (a): every entry of the run's private jail directory except the caches a run may keep. Exact: nothing
    else writes there. Each is labelled by the journal and the uid claims (attribution only; all count)."""
    recs = journal.records()
    procs = {f"{r['pid']} {r['start']}" for r in recs} | live_tree(journal.root_pid)
    left = [e for e in sorted(os.listdir(fs.base())) if not _cache_entry(e) and e != ".owner"]
    return {"left": [{"entry": e, "why": _label(e, recs, procs)} for e in left],
            "journal": {"records": len(recs), "created": sum(1 for r in recs if r["op"] == "create"),
                        "removed": sum(1 for r in recs if r["op"] == "remove"),
                        "uids_claimed": sum(1 for r in recs if r["op"] == "claim")}}


def measure_v7(shared_before: list, journal: Journal, foreign: ForeignJailUser | None, private: PrivateBase) -> dict:
    """E11/v7 C22'' raw record. Call after every cluster of the run has closed."""
    assert fs.base() == private.path
    t_end = time.time()
    out = {"private_base": os.path.basename(private.path), "stale_private_removed": private.stale_removed}
    out["run"] = leftovers(journal)
    shared = [e for e in os.listdir(fs.SHARED_BASE) if e.startswith(fs.PER_RUN_PREFIXES)]
    in_shared = sorted({r["entry"] for r in journal.records() if r["op"] == "create" and r.get("dir") == fs.SHARED_BASE}
                       & set(shared))
    out["run_entries_in_shared_base"] = in_shared          # counted: a run entry outside its directory
    out["shared_window_rule"] = sorted(set(shared) - set(shared_before))
    if foreign is not None and foreign.info:
        ents = foreign.info["entries"]
        out["concurrency_control"] = {
            "entries": ents, "pid_alive": _ident(foreign.info["pid"]) is not None,
            "pid_outside_run_tree": _ident(foreign.info["pid"]) not in live_tree(journal.root_pid),
            "present_in_shared_base": [e for e in ents if os.path.lexists(os.path.join(fs.SHARED_BASE, e))],
            "listed_by_shared_window_rule": [e for e in ents if e in out["shared_window_rule"]],
            "counted_for_run": [e for e in ents if e in {x["entry"] for x in out["run"]["left"]}]}
    # positive control: the review's three missed leaks plus the two cooperating kinds
    plants, holders, claim_uid = {}, [], None
    try:
        plants["journaled"] = os.path.basename(fs.per_run_dir("evaluator-"))
        plants["inproc"] = os.path.basename(fs.per_run_dir("inproc-"))
        plants["root_direct_by_run"] = os.path.basename(tempfile.mkdtemp(prefix="chroot-", dir=fs.base()))
        h = _Descendant("root_direct")
        holders.append(h)
        plants["root_direct_by_double_forked_descendant"] = h.info["entry"]
        h = _Descendant("unjournaled_claim")
        holders.append(h)
        plants["uid_claimed_by_unjournaled_descendant"] = h.info["entry"]
        claim_uid = h.info["uid"]
        with_plants = leftovers(journal)
    finally:
        for h in holders:
            h.close()
        t0 = time.monotonic()                     # the claim holder releases its uid when its pipe closes
        while plants.get("uid_claimed_by_unjournaled_descendant") and _claim_of(claim_uid) is not None and \
                time.monotonic() - t0 < 30:
            time.sleep(0.1)
        for e in plants.values():
            shutil.rmtree(os.path.join(fs.base(), e), ignore_errors=True)
    real = {x["entry"] for x in out["run"]["left"]}
    found = {x["entry"]: x["why"] for x in with_plants["left"]}
    out["positive_control"] = {
        "plants": plants, "found": {k: found.get(e) for k, e in plants.items()},
        "extra": sorted(set(found) - set(plants.values()) - real),
        "removed_after": all(not os.path.lexists(os.path.join(fs.base(), e)) for e in plants.values()),
        "claim_released": claim_uid is not None and _claim_of(claim_uid) is None}
    if foreign is not None:
        out["concurrency_control_stop"] = foreign.stop()
    sw = fs.sweep(force=True)
    out["sweep"] = {k: v for k, v in sw.items() if k != "removed"}
    out["cap"] = fs.BASE_CACHE_BYTES
    out["shared_root_owned_in_window"] = sorted(                    # findings to explain, not counted (review)
        e for e in os.listdir(fs.SHARED_BASE) if e.startswith(fs.PER_RUN_PREFIXES) and e not in shared_before
        and _root_owned_ctime(os.path.join(fs.SHARED_BASE, e), journal, t_end)
        and e not in ((foreign.info or {}).get("entries", []) if foreign else []))
    out["private_base_removed"] = private.remove()
    return out


def _root_owned_ctime(p: str, journal: Journal, t_end: float) -> bool:
    try:
        st = os.lstat(p)
    except OSError:
        return False
    recs = journal.records()
    t0 = min((r["t"] for r in recs), default=t_end)
    return st.st_uid == 0 and t0 <= st.st_ctime <= t_end
