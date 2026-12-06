"""Jailed learner processes: evaluate a learner whose code is not trusted (MASTER_SPEC Parts 15 and 16; SP-15.8,
SP-16b "learners can be evaluated out of process").

The research instrument keeps worlds, verifiers, partitions and the sealed salt in an evaluator process
(`crucible.research.v5.evaluator`) and gives a learner only a *participant channel*. That separation means nothing
if the learner's code runs in the harness process that also holds the evaluator channel, or as the same user as
the evaluator: an adversarial learner then finds the evaluator handle through the garbage collector and reads its
own verified score mid-episode (a privileged progress signal) and its episode's partition, reads the evaluator
process's environment (``/proc/<pid>/environ`` names the sealed directory) and the sealed salt, and reads the
evaluator's memory (``/proc/<pid>/mem``; the harness is the evaluator's parent, which Yama ptrace scope 1 allows).
All four were measured on the integrated tree (SP-15.8 gate, control ``evaluator_internals``).

`LearnerHost` runs the learner in its own process under the native-tool jail (`crucible.sandbox.jail`, as for
FFmpeg and Chromium): its own unprivileged uid (not root, not a sandbox tenant's), ``no_new_privs``, Landlock
(read-only: system libraries, the Python standard library, site-packages without any crucible distribution, the
learner client SDK and the learner's own code directories; read-write: one private working directory; no ``/proc``,
no TCP), seccomp (no new sockets, no new processes, no ptrace, signals only to itself) and rlimits. It inherits
exactly one descriptor beyond its pipes: the participant channel. The harness talks to it over a JSON-lines control
pipe and never deserialises anything else from it:

    host = LearnerHost("crucible.research.v5.learners:make", {"arch": "weights", "seed": 0},
                       participant=ev.part.sock)           # the evaluator's participant socket
    rec = host.episode(ticket, learn=True, seed=7)          # the learner's own episode record (diagnostics only)
    man = host.checkpoint()                                 # files copied out and hashed by the HOST
    out = fresh.weights_only_eval(man, worlds)              # scored in a fresh process from the parameters alone
    host.close()

What the learner reports (its episode record) is diagnostics; outcomes come from the evaluator channel. A
checkpoint is the two files the weights-only protocol loads (``arch.json``, ``params.npz``), opened without
following links, size-capped and hashed by the host; the learner's own manifest is never read.

What the learner reads of crucible (DEFECTS DEF-O-31, C6-REC-2). The jail used to read the whole crucible source
tree and the whole of site-packages: an untrusted learner could open and import the reference solvers
(``economy/needs.py``, ``rapid/oracles.py``), world generators, graders and the evaluator. Now `crucible` comes from
`jail_tree()`, a root-owned copy of `JAIL_FILES` alone - the client SDK (`crucible.sandbox.learnersdk`: the two
participant protocols, the lever episode driver, the checkpoint writer) and the learner modules shipped with crucible
(the control learners, the red team's adversaries) - under empty package files. Site-packages is seen through
`_site_view()`: one link per entry and a read-only rule per entry, without any crucible distribution (a regular
install's copy, an editable install's ``.egg-link``/``.pth``/finder files), ``.pth`` or ``.egg-link`` file; the jail
cannot list site-packages itself. A host whose read-only, executable or code paths would still contain this
checkout's package, its repository root or an installed crucible (e.g. a checkout below ``/usr``, a code directory
inside the package, crucible installed into the interpreter's own standard-library tree) refuses to start. A learner
that needs more of crucible brings it in its own code directories; nothing else of crucible is readable. The same
jail (`learner_jail`) runs the research instrument's hosted learners (`research.v5.hosted.HostedLearner`, DEF-O-32)
and every learner `crucible.experience.remote.evaluate` evaluates (DEF-O-33); for the latter the jail tree also holds
the experience package's learner side. Of /proc and /sys only the machine-wide CPU description is readable
(`CPU_INFO`: PyTorch refuses to start without it).

Limits: process-level isolation on a shared kernel (no VM); the learner may use the CPU, memory and time its
rlimits allow and may write within its private directory (RLIMIT_FSIZE per file, a watchdog-enforced quota for the
directory). Learners that need a GPU or extra system paths are out of scope here.
"""
from __future__ import annotations

import hashlib
import json
import os
import resource
import select
import shutil
import socket
import stat
import subprocess
import sys
import sysconfig
import tempfile
import time
from typing import Any

from . import isolation

MAX_REPLY = 16 * 2**20           # a control reply larger than this is a protocol violation
MAX_CKPT_FILE = 256 * 2**20      # largest arch.json / params.npz the host copies out of the jail
NPROC = 512                      # tasks (threads) a learner process's own uid may hold
DISK_POLL_S = 0.05               # how often the host measures the learner's private directory (was 0.25 s: 3x a 32 MiB quota written before a poll)

# The crucible files a jailed learner process can read (DEFECTS DEF-O-31, DEF-O-32, DEF-O-33): the client SDK and the
# learner code shipped with crucible - nothing of the worlds, domains, economy, rapid families, research instrument
# or evaluator. A listed module may import only listed modules, except the world- or evaluator-side helpers named in
# JAIL_LAZY_EXTERNAL, which a learner never calls and which fail in the jail by design
# (tests/test_v5_learner_jail_sources.py checks both).
JAIL_FILES = ("crucible/sandbox/learnersdk.py",        # participant protocol clients, episode driver, checkpoints,
                                                       # the hosted-learner child (research/v5/hosted.py)
              "crucible/research/v5/learners.py",      # the built-in control learners (numpy only)
              "crucible/redteam/v5/adversaries.py",    # the red team's adversarial learners (they import learners)
              # the experience package's learner side (crucible.experience.remote.evaluate runs its learners here):
              "crucible/experience/__init__.py",       # public names; world-side ones are imported lazily
              "crucible/experience/observation.py", "crucible/experience/modes.py",
              "crucible/experience/features.py", "crucible/experience/store.py", "crucible/experience/loop.py",
              "crucible/experience/reference.py", "crucible/experience/statistical.py",
              "crucible/experience/remote.py",         # RemoteParticipant and the built-in learner functions
              "crucible/experience/isolation.py")      # the evaluation-path adversary (red-team probe code)
JAIL_LAZY_EXTERNAL = ("crucible.core.evaluator_only", "crucible.core.kernel",      # experience.modes: world policies
                      "crucible.experience.registry",                              # world construction
                      "crucible.experience.probes", "crucible.experience.probes_tiers",   # evaluator-side probes
                      "crucible.sandbox.learnerhost", "crucible.sandbox.isolation")   # remote.evaluate: the jail
_TREE_VERSION = b"crucible-learner-jail-tree/1\n"
_INIT = b'"""Learner jail copy (crucible.sandbox.learnerhost.JAIL_FILES): nothing else of crucible is here."""\n'
STALE_S = 2 * 86400              # jail trees and site views unused this long are removed
# Machine-wide CPU descriptions numerical libraries read at import (PyTorch's cpuinfo refuses to start without them;
# the experience package's reference learner uses torch): no process's information, nothing of /proc/<pid>.
CPU_INFO = ("/proc/cpuinfo", "/sys/devices/system/cpu")

_BOOT = r"""
import json, os, sys
work, sdk, site, entry, kw, pfd, proto, code = sys.argv[1:9]
sys.path[:0] = [sdk, site] + json.loads(code)          # the learner's own code directories are importable too
os.chdir(work)
_proto = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)                                 # anything the learner prints goes to stderr, never into the protocol
sys.stdout = sys.stderr
import numpy as np


def _jd(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (set, frozenset)):
        return sorted(x)
    return str(x)


def _reply(obj):
    _proto.write(json.dumps(obj, default=_jd) + "\n")
    _proto.flush()


def _target(spec):
    mod, _, fn = str(spec).rpartition(":")
    if not mod or not fn:
        raise ValueError("a target is named 'module:function', got %r" % (spec,))
    if mod.endswith(".py"):                    # a learner file of a code directory (crucible.experience.remote._target)
        from importlib import util
        name = "crucible_evaluated_" + os.path.basename(mod)[:-3]
        s = util.spec_from_file_location(name, mod)
        if s is None or s.loader is None:
            raise ImportError("cannot load %s" % mod)
        m = util.module_from_spec(s)
        sys.modules[name] = m
        s.loader.exec_module(m)
        return getattr(m, fn)
    return getattr(__import__(mod, fromlist=["_"]), fn)


try:
    learner = _target(entry)(**json.loads(kw)) if entry else None
    chan = None
    if int(pfd) >= 0 and proto == "research-evaluator":
        import socket
        from crucible.sandbox.learnersdk import Channel
        chan = Channel(socket.socket(fileno=int(pfd)))
    elif int(pfd) >= 0:                        # crucible.experience.remote: JSON frames on a multiprocessing pipe
        from multiprocessing.connection import Connection
        from crucible.sandbox.learnersdk import PARTICIPANT_OPS, RemoteParticipant
        chan = RemoteParticipant(Connection(int(pfd)), PARTICIPANT_OPS)
    _reply({"ok": True, "ready": True, "pid": os.getpid(), "uid": os.getuid()})
except BaseException as e:
    _reply({"ok": False, "ready": False, "error": "%s: %s" % (type(e).__name__, str(e)[:500])})
    raise SystemExit(1)
n_ckpt = 0
for line in sys.stdin:
    try:
        req = json.loads(line)
        op = req.get("op")
        if op == "episode":
            from crucible.sandbox.learnersdk import ParticipantEnv, run_episode
            env = ParticipantEnv(chan, str(req["ticket"]))
            rec = run_episode(env, learner, learn=bool(req.get("learn")), rng=np.random.default_rng(int(req["seed"])),
                              budget=req.get("budget"))
            out = {"ok": True, "record": rec}
        elif op == "checkpoint":
            from crucible.sandbox.learnersdk import save_checkpoint
            n_ckpt += 1
            d = os.path.join(work, "ckpt-%d" % n_ckpt)
            save_checkpoint(learner, d)
            out = {"ok": True, "dir": d}
        elif op == "function":                  # fn(participant, **kw): the experience.remote learner contract
            out = {"ok": True, "value": _target(req["target"])(chan, **dict(req.get("kw") or {}))}
        elif op == "call":
            name = str(req.get("method"))
            if name.startswith("_"):
                raise ValueError("private methods are not callable")
            out = {"ok": True, "value": getattr(learner, name)(*list(req.get("args") or []))}
        elif op == "close":
            _reply({"ok": True})
            break
        else:
            out = {"ok": False, "error": "unknown op %r" % (op,)}
    except BaseException as e:
        import traceback
        out = {"ok": False, "error": "%s: %s" % (type(e).__name__, str(e)[:500]),
               "trace": traceback.format_exc(limit=6)[-4000:]}
    _reply(out)
"""


class LearnerHostError(RuntimeError):
    pass


class LearnerFunctionError(LearnerHostError):
    """The learner's own code raised (`LearnerHost.function`): `error` is its "Type: message", `trace` its traceback."""

    def __init__(self, msg: str, error: str | None = None, trace: str | None = None):
        super().__init__(msg)
        self.error, self.trace = error, trace


def _site_packages() -> str:
    import numpy
    return os.path.dirname(os.path.dirname(os.path.abspath(numpy.__file__)))


def _src_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _traversable(path: str, uid: int) -> bool:
    """Whether `uid` (no supplementary groups, gid = uid) may search every directory down to and including `path`."""
    d = os.path.realpath(path)
    while True:
        try:
            st = os.stat(d)
        except OSError:
            return False
        if not (st.st_mode & 0o001 or (st.st_uid == uid and st.st_mode & 0o100)
                or (st.st_gid == uid and st.st_mode & 0o010)):
            return False
        if d == "/":
            return True
        d = os.path.dirname(d)


def _reachable_copy(src: str, uid: int) -> str:
    """`src` itself when the jail uid can reach it; otherwise a copy of the tree (hard links where the filesystem
    allows, no extra disk) under the jail base, keyed by the files' paths, sizes and modification times - a checkout
    below a root-only directory (an agent scratchpad, a fresh clone in a private temporary directory) is otherwise
    unreadable to the jail (the same DAC limit as DEFECTS DEF-P-16)."""
    if _traversable(src, uid):
        return src
    h = hashlib.sha256(os.path.realpath(src).encode())
    for root, dirs, files in os.walk(src):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for f in sorted(files):
            if f.endswith(".pyc"):
                continue
            st = os.stat(os.path.join(root, f))
            h.update(f"{os.path.relpath(os.path.join(root, f), src)}|{st.st_size}|{st.st_mtime_ns}\n".encode())
    dst = os.path.join(isolation._base(), f"src-{h.hexdigest()[:16]}")
    if os.path.exists(os.path.join(dst, ".complete")):
        return dst
    for old in os.listdir(isolation._base()):          # copies of earlier source states, a day old
        p = os.path.join(isolation._base(), old)
        try:
            if old.startswith("src-") and time.time() - os.stat(p).st_mtime > 86400:
                shutil.rmtree(p, ignore_errors=True)
        except OSError:
            pass
    tmp = f"{dst}.tmp{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)

    def link(s, d):
        try:
            os.link(s, d)
        except OSError:
            shutil.copy2(s, d)
    shutil.copytree(src, tmp, copy_function=link, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for root, dirs, files in os.walk(tmp):
        os.chmod(root, 0o755)
        for f in files:
            p = os.path.join(root, f)
            if not os.stat(p).st_mode & 0o004:
                shutil.copy2(p, p + ".r")
                os.replace(p + ".r", p)
                os.chmod(p, 0o644)
    try:
        os.rename(tmp, dst)
    except OSError:                       # another process finished first
        shutil.rmtree(tmp, ignore_errors=True)
    open(os.path.join(dst, ".complete"), "w").close()
    return dst


def _prune(prefix: str, keep: str) -> None:
    """Remove the jail base's `prefix`* entries (other than `keep`) unused for STALE_S."""
    base = isolation._base()
    for old in os.listdir(base):
        p = os.path.join(base, old)
        if old.startswith(prefix) and p != keep:
            try:
                if time.time() - os.lstat(p).st_mtime > STALE_S:
                    shutil.rmtree(p, ignore_errors=True)
            except OSError:
                pass


def _owned_readonly(st: os.stat_result) -> bool:
    return st.st_uid == os.getuid() and not st.st_mode & 0o022


def _tree_matches(d: str, want: dict[str, bytes]) -> bool:
    """Whether `d` holds exactly the files `want` (relative path -> bytes): regular files and directories owned by
    this (root) process and writable by nobody else, no links, nothing more."""
    found: dict[str, bytes] = {}
    try:
        if not _owned_readonly(os.lstat(d)) or not stat.S_ISDIR(os.lstat(d).st_mode):
            return False
        for dp, dns, fns in os.walk(d):
            for x in dns:
                st = os.lstat(os.path.join(dp, x))
                if not stat.S_ISDIR(st.st_mode) or not _owned_readonly(st):
                    return False
            for f in fns:
                p = os.path.join(dp, f)
                st = os.lstat(p)
                if not stat.S_ISREG(st.st_mode) or not _owned_readonly(st):
                    return False
                with open(p, "rb") as fh:
                    found[os.path.relpath(p, d)] = fh.read()
    except OSError:
        return False
    return found == want


def jail_tree() -> str:
    """The directory a jailed learner imports `crucible` from (DEFECTS DEF-O-31): the files of `JAIL_FILES` copied
    from this checkout, under package ``__init__`` files that hold nothing. Built once per content (keyed by the
    files' SHA-256) under the jail base, owned by root, directories 0755 and files 0644 - the jail uid reads it and
    cannot change it - and verified file by file whenever it is reused."""
    root = _src_root()
    want: dict[str, bytes] = {}
    for rel in JAIL_FILES:
        with open(os.path.join(root, rel), "rb") as fh:
            want[rel] = fh.read()
    for rel in JAIL_FILES:
        parts = rel.split("/")
        for i in range(1, len(parts)):
            want.setdefault("/".join(parts[:i] + ["__init__.py"]), _INIT)
    h = hashlib.sha256(_TREE_VERSION)
    for rel in sorted(want):
        h.update(rel.encode() + b"\0" + hashlib.sha256(want[rel]).digest())
    dst = os.path.join(isolation._base(), f"sdk-{h.hexdigest()[:20]}")
    if _tree_matches(dst, want):
        os.utime(dst)
        return dst
    _prune("sdk-", dst)
    _prune(".sdk-tmp-", dst)
    tmp = tempfile.mkdtemp(prefix=".sdk-tmp-", dir=isolation._base())
    try:
        for rel, data in want.items():
            p = os.path.join(tmp, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as fh:
                fh.write(data)
            os.chmod(p, 0o644)
        for dp, _, _ in os.walk(tmp):
            os.chmod(dp, 0o755)
        try:
            os.rename(tmp, dst)
        except OSError:                   # another host built it first
            pass
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if not _tree_matches(dst, want):
        raise LearnerHostError(f"the learner jail tree {dst} does not hold exactly JAIL_FILES (refusing to use it)")
    return dst


def _hidden_site_entry(name: str) -> bool:
    """Site-packages entries a jailed learner never sees: anything of a crucible distribution (a regular install's
    package and metadata, an editable install's ``.egg-link``, ``.pth`` and finder files), every ``.pth`` and
    ``.egg-link`` file (read only by the `site` module, which the jail's ``-S`` interpreter does not run; they name
    checkouts) and the top-level ``__pycache__``."""
    n = name.lower()
    return "crucible" in n or n.endswith((".pth", ".egg-link")) or n == "__pycache__"


def _view_matches(d: str, site: str, names: list[str]) -> bool:
    try:
        st = os.lstat(d)
        if not stat.S_ISDIR(st.st_mode) or not _owned_readonly(st) or sorted(os.listdir(d)) != names:
            return False
        return all(os.readlink(os.path.join(d, e)) == os.path.join(site, e) for e in names)
    except OSError:
        return False


def _site_view(site: str) -> tuple[str, list[str]]:
    """(directory for the jail's module search path, read-only paths) exposing `site` without the entries
    `_hidden_site_entry` names (DEFECTS DEF-O-31). The directory, under the jail base and owned by root, holds one
    symbolic link per visible entry; the read-only paths are the visible entries themselves (Landlock checks a link's
    target), never `site`: the jail can neither list site-packages nor open anything of a hidden entry."""
    site = os.path.realpath(site)
    names = sorted(e for e in os.listdir(site) if not _hidden_site_entry(e))
    h = hashlib.sha256("\0".join([site] + names).encode()).hexdigest()[:20]
    dst = os.path.join(isolation._base(), f"site-{h}")
    if _view_matches(dst, site, names):
        os.utime(dst, follow_symlinks=False)
    else:
        _prune("site-", dst)
        _prune(".site-tmp-", dst)
        tmp = tempfile.mkdtemp(prefix=".site-tmp-", dir=isolation._base())
        try:
            for e in names:
                os.symlink(os.path.join(site, e), os.path.join(tmp, e))
            os.chmod(tmp, 0o755)
            try:
                os.rename(tmp, dst)
            except OSError:               # another host built it first
                pass
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        if not _view_matches(dst, site, names):
            raise LearnerHostError(f"the site-packages view {dst} is not what the host built (refusing to use it)")
    return dst, [os.path.join(site, e) for e in names]


def _site_dirs() -> list[str]:
    """The site directories whose entries the host inspects: numpy's and every site-/dist-packages on sys.path."""
    out = {os.path.realpath(_site_packages())}
    for p in sys.path:
        if os.path.basename(os.path.normpath(p or ".")) in ("site-packages", "dist-packages") and os.path.isdir(p):
            out.add(os.path.realpath(p))
    return sorted(out)


def _protected() -> tuple[list[str], list[str]]:
    """(sealed, roots): paths a jail path may neither contain nor lie inside - this checkout's crucible package and
    every crucible distribution in a site directory - and paths it may not contain - the checkout's repository root
    (the nearest directory above the sources holding ``.git``; else the project directory)."""
    src = os.path.realpath(_src_root())
    sealed = {os.path.join(src, "crucible")}
    for s in _site_dirs():
        try:
            names = os.listdir(s)
        except OSError:
            continue
        sealed |= {os.path.realpath(os.path.join(s, e)) for e in names if "crucible" in e.lower()}
    d, roots = src, set()
    while d != "/":
        if os.path.exists(os.path.join(d, ".git")):
            roots.add(d)
            break
        d = os.path.dirname(d)
    else:
        roots.add(os.path.dirname(src))
    return sorted(sealed), sorted(roots)


def _exposure(paths, sealed: list[str], roots: list[str]) -> str | None:
    """Why one of `paths` would show the jail crucible sources, or None."""
    for p in paths:
        rp = os.path.realpath(p)
        for f in sealed + roots:
            if f == rp or f.startswith(rp.rstrip("/") + "/"):
                return f"{p} contains {f}"
        for f in sealed:
            if rp.startswith(f + "/"):
                return f"{p} lies inside {f}"
    return None


def learner_jail(uid: int, work: str, code_dirs=(), *, env: dict | None = None,
                 protected: tuple[list[str], list[str]] | None = None) -> dict:
    """The jail of one untrusted learner process (DEFECTS DEF-O-31; shared by `LearnerHost`, the research instrument's
    `hosted.HostedLearner` and `crucible.experience.remote.evaluate`): {"cfg": the `isolation._write_cfg` configuration
    for uid `uid` with read-write `work`, "sdk": the jail tree (`jail_tree`), "site": the site-packages view,
    "code": {host code directory: the directory the jail reads}, "python": the interpreter}. Read-only: system
    libraries, the standard library, the site-packages view, the jail tree and `code_dirs`, nothing else. Raises
    LearnerHostError when any of its paths would expose crucible sources (fail closed)."""
    sealed, roots = protected or _protected()
    why = _exposure([os.path.realpath(d) for d in code_dirs], sealed, roots)
    if why:
        raise LearnerHostError(f"a learner code directory would expose crucible sources to the jail: {why}")
    py = os.path.realpath(sys.executable)
    paths = sysconfig.get_paths()
    sdk = jail_tree()                                                    # crucible: JAIL_FILES only
    view, site_ro = _site_view(_reachable_copy(_site_packages(), uid))
    code = {os.path.realpath(d): _reachable_copy(os.path.realpath(d), uid) for d in code_dirs}
    stdlib, plat = os.path.realpath(paths["stdlib"]), os.path.realpath(paths["platstdlib"])
    sites = _site_dirs()
    plat_ro = [plat]
    if plat != stdlib and any((s + "/").startswith(plat + "/") for s in sites):
        # a virtual environment's lib/pythonX.Y holds its site-packages, which only the view exposes
        plat_ro = [os.path.join(plat, e) for e in sorted(os.listdir(plat))
                   if not any((s + "/").startswith(os.path.join(plat, e) + "/") for s in sites)]
    ro = isolation.RO_SYSTEM + [stdlib, os.path.join(stdlib, "lib-dynload"), *plat_ro, sdk, view, *site_ro,
                                os.path.dirname(py), os.path.join(sys.base_prefix, "lib"), *code.values()]
    exe = [py] + isolation._loaders()
    why = _exposure(ro + exe + [work], sealed, roots)
    ro += [p for p in CPU_INFO if os.path.exists(p)]
    if why:                                                              # fail closed (module docstring)
        raise LearnerHostError(f"the learner jail would expose crucible sources: {why}")
    cfg = {"uid": uid, "gid": uid, "mode": "tool", "ro": sorted(set(ro)), "exec": exe, "rw": [work], "chown": [work]}
    if env is not None:
        cfg["env"] = dict(env)
    return {"cfg": cfg, "sdk": sdk, "site": view, "code": code, "python": py}


_INSTANCES = [0]
UID_SPAN = 0x10000                # instance uids: isolation.UID_BASE + 0x10000 + [0, UID_SPAN)


def _uid_busy(uid: int) -> bool:
    """Whether any live process runs as `uid` (a learner process whose harness died keeps its uid busy)."""
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                if os.stat(f"/proc/{d}").st_uid == uid:
                    return True
            except OSError:
                continue
    return False


def _claim_dir() -> str:
    d = os.path.join(isolation._base(), "uid-claims")
    os.makedirs(d, mode=0o700, exist_ok=True)
    return d


def _claim_alive(path: str) -> bool:
    try:
        pid, start = open(path).read().split()[:2]
        with open(f"/proc/{int(pid)}/stat") as fh:
            return fh.read().rsplit(")", 1)[1].split()[19] == start
    except (OSError, ValueError, IndexError):
        return False


def _instance_uid(kind: str) -> int:
    """A uid of this learner process alone, claimed machine-wide: learner processes of one kind used to share a uid,
    so one learner held the thread budget (RLIMIT_NPROC counts per uid) of every other, and the kernel's same-uid
    checks (signals by descriptor ownership, System V IPC, prlimit, setpriority) let it reach them (wave-3b review).
    The first version hashed (kind, harness pid, instance number) into 16 bits, so concurrent learner processes
    shared a uid with probability ~n^2/2^17, and a forced collision let one set the other's RLIMIT_CPU to 1 s and
    kill it (wave-3b verifier). Now a candidate is taken only when no live claim names it and no live process runs
    as it; the claim (an O_EXCL file holding the harness pid and its start time) is released by `close`, and a
    claim whose harness is gone is reclaimed. The jail's seccomp filter, independently, restricts prlimit,
    scheduling and signals to the process itself."""
    _INSTANCES[0] += 1
    nonce = f"{kind}|{os.getpid()}|{_INSTANCES[0]}"
    start = int(hashlib.blake2b(nonce.encode(), digest_size=2).hexdigest(), 16)
    d = _claim_dir()
    with open(f"/proc/{os.getpid()}/stat") as fh:
        me = f"{os.getpid()} {fh.read().rsplit(')', 1)[1].split()[19]}"
    for i in range(UID_SPAN):
        uid = isolation.UID_BASE + 0x10000 + (start + i) % UID_SPAN
        path = os.path.join(d, str(uid))
        if os.path.exists(path):
            if _claim_alive(path):
                continue
            try:
                os.unlink(path)                    # its harness is gone
            except OSError:
                continue
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            continue
        with os.fdopen(fd, "w") as fh:
            fh.write(me)
        if _uid_busy(uid):                         # a learner process left running by a harness that died
            os.unlink(path)
            continue
        return uid
    raise LearnerHostError("no free learner uid")


def _release_uid(uid: int | None) -> None:
    if uid is None:
        return
    path = os.path.join(_claim_dir(), str(int(uid)))
    try:
        if open(path).read().split()[0] == str(os.getpid()):
            os.unlink(path)
    except (OSError, IndexError):
        pass


class LearnerHost:
    """One learner in its own jailed process (module docstring). `entry` is ``"module:factory"`` (importable from the
    jail tree - `JAIL_FILES` - or `code_dirs`), called as ``factory(**kw)`` inside the jail to build a lever learner
    (or None: only `function` is used). `participant` is the participant endpoint the jail inherits: the research
    evaluator's participant socket (``protocol="research-evaluator"``) or the participant pipe of
    `crucible.experience.remote.host` (``protocol="experience-remote"``, anything with a ``fileno()``). `code_dirs`
    inside the crucible package, or containing the checkout, are refused (DEFECTS DEF-O-31)."""

    def __init__(self, entry: str | None, kw: dict | None = None, *, participant=None,
                 protocol: str = "research-evaluator", code_dirs: tuple[str, ...] = (), kind: str = "learner-host",
                 mem_mb: int = 3072, cpu_s: int = 3600, start_timeout: float = 120.0, op_timeout: float = 900.0,
                 disk_quota_mb: int = 2048, max_entries: int = 10000):
        ok, why = isolation.available()
        if not ok:
            raise isolation.JailUnavailable(why)
        if protocol not in ("research-evaluator", "experience-remote"):
            raise ValueError(f"unknown participant protocol {protocol!r}")
        self.entry, self.kw, self.protocol = str(entry or ""), dict(kw or {}), protocol
        self.op_timeout = float(op_timeout)
        sealed, roots = _protected()
        why = _exposure([os.path.realpath(d) for d in code_dirs], sealed, roots)
        if why:
            raise LearnerHostError(f"a learner code directory would expose crucible sources to the jail: {why}")
        self.uid = _instance_uid(kind)
        try:
            self._start(participant, code_dirs, sealed, roots, mem_mb, cpu_s, disk_quota_mb)
        except BaseException:
            self.close()
            raise
        self._buf = b""
        try:
            hello = self._read(start_timeout)
        except LearnerHostError:
            self.close()                         # releases the uid claim and the directories
            raise
        if not hello.get("ready"):
            err = hello.get("error") or self.stderr_tail()
            self.close()
            raise LearnerHostError(f"the learner process did not start: {err}")
        self.pid, self.jail_uid = int(hello["pid"]), int(hello["uid"])
        # The private directory has no per-directory rlimit (RLIMIT_FSIZE bounds one file): a watchdog measures it
        # while the process lives - also between operations, when a learner's own threads may keep writing - and
        # stops the learner beyond its quota (wave-3b review: a learner could fill the machine's disk).
        self.disk_quota = int(disk_quota_mb) * 2**20
        self.max_entries = int(max_entries)
        self.dead_reason: str | None = None
        import threading
        self._watch = threading.Thread(target=self._watchdog, name="learner-disk-watchdog", daemon=True)
        self._watch.start()

    def _start(self, participant, code_dirs, sealed, roots, mem_mb, cpu_s, disk_quota_mb) -> None:
        self.work = tempfile.mkdtemp(prefix="learner-", dir=isolation._base())
        self.out_dir = tempfile.mkdtemp(prefix="learner-out-")          # host side, root only
        jail = learner_jail(self.uid, self.work, code_dirs, protected=(sealed, roots),
                            env={"HOME": self.work, "TMPDIR": self.work, "OMP_NUM_THREADS": "1",
                                 "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "PYTHONHASHSEED": "0"})
        py, sdk, view, code = jail["python"], jail["sdk"], jail["site"], list(jail["code"].values())
        self.code_map = dict(jail["code"])
        self.ro_paths = jail["cfg"]["ro"]
        self._cfg = isolation._write_cfg(jail["cfg"])
        pfd = -1
        fds: tuple = ()
        if participant is not None:
            pfd = participant.fileno()
            os.set_inheritable(pfd, True)
            fds = (pfd,)
        cmd = [sys.executable, "-I", "-S", "-B", isolation.JAIL, self._cfg, py, "-I", "-S", "-B", "-c", _BOOT,
               self.work, sdk, view, self.entry, json.dumps(self.kw), str(pfd), self.protocol, json.dumps(code)]
        # one file may not be larger than the whole directory quota (second repair pass: with a 16 MiB quota a file
        # could still grow to MAX_CKPT_FILE between two watchdog polls; the quota watchdog bounds the sum)
        fsize = max(2**20, min(MAX_CKPT_FILE, int(disk_quota_mb) * 2**20))
        lim = (int(mem_mb) * 2**20, int(cpu_s), fsize)
        self._err = open(os.path.join(self.out_dir, "stderr.log"), "wb")

        def pre():
            os.setsid()
            resource.setrlimit(resource.RLIMIT_CPU, (lim[1], lim[1] + 5))
            resource.setrlimit(resource.RLIMIT_FSIZE, (lim[2], lim[2]))
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            resource.setrlimit(resource.RLIMIT_NPROC, (NPROC, NPROC))   # threads of the jail uid (no new processes)
            resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
            # RLIMIT_AS last (C6-REC-10): this runs in the forked child of a large parent; once the address-space limit
            # is below the inherited size, any further allocation in this function fails
            resource.setrlimit(resource.RLIMIT_AS, (lim[0], lim[0]))
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._err,
                                     pass_fds=fds, preexec_fn=pre, cwd=self.work,
                                     env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"})
    def disk_held(self) -> tuple[int, int, list[str]]:
        """(bytes, entries, unmeasured) the learner holds on disk: its private directory's listing, the files it
        holds open after unlinking them (metering.held_bytes - the listing alone missed 8x the quota held this way;
        wave-3b verifier) and its stderr log (written by the learner, outside its directory)."""
        from . import metering as M
        b, n = M.dir_usage(self.work, self.max_entries)
        pid = getattr(self, "pid", None)
        hidden, unmeasured, _ok = M.held_bytes(pid, self.jail_uid, self.jail_uid, self.work) if pid else (0, [], False)
        try:
            log = os.path.getsize(os.path.join(self.out_dir, "stderr.log"))
        except OSError:
            log = 0
        return b + hidden + log, n, unmeasured

    def _watchdog(self) -> None:
        while self.proc.poll() is None:
            b, n, unmeasured = self.disk_held()
            if b > self.disk_quota or n > self.max_entries or unmeasured:
                self.dead_reason = (f"the learner exceeded its disk quota ({b} bytes incl. deleted files held open "
                                    f"and its log, {n} entries; quota {self.disk_quota} bytes, {self.max_entries} "
                                    "entries)" if not unmeasured else
                                    "the learner keeps a deleted file of its directory alive by a memory mapping "
                                    "alone (its size cannot be measured)")
                self.kill()
                shutil.rmtree(self.work, ignore_errors=True)
                return
            time.sleep(DISK_POLL_S)

    # ------------------------------------------------------------------ protocol
    def _read(self, timeout: float) -> dict:
        end = time.monotonic() + timeout
        fd = self.proc.stdout.fileno()
        while b"\n" not in self._buf:
            left = end - time.monotonic()
            if left <= 0:
                self.kill()
                raise LearnerHostError(f"the learner process did not answer within {timeout:.0f}s")
            r, _, _ = select.select([fd], [], [], left)
            if not r:
                continue
            chunk = os.read(fd, 1 << 16)
            if not chunk:
                why = getattr(self, "dead_reason", None)
                raise LearnerHostError(f"the learner process exited: {why or self.stderr_tail()[-600:]}")
            self._buf += chunk
            if len(self._buf) > MAX_REPLY:
                self.kill()
                raise LearnerHostError("the learner process sent an oversized reply")
        line, _, self._buf = self._buf.partition(b"\n")
        try:
            m = json.loads(line.decode("utf-8"), parse_constant=lambda c: None)
        except (ValueError, UnicodeDecodeError, RecursionError):
            self.kill()
            raise LearnerHostError("the learner process broke the control protocol")
        if not isinstance(m, dict):
            self.kill()
            raise LearnerHostError("the learner process broke the control protocol")
        return m

    def _call(self, req: dict, timeout: float | None = None) -> dict:
        if self.proc.poll() is not None:
            why = getattr(self, "dead_reason", None)
            raise LearnerHostError(f"the learner process is not running: {why or self.stderr_tail()[-600:]}")
        self.proc.stdin.write((json.dumps(req) + "\n").encode())
        self.proc.stdin.flush()
        return self._read(timeout or self.op_timeout)

    # ------------------------------------------------------------------ operations
    def episode(self, ticket: str, *, learn: bool, seed: int, budget: int | None = None) -> dict:
        """Run one episode of the evaluator-held `ticket` in the learner process (`episodes.run_episode` over the
        participant channel, ``verify=False``). Returns the learner-side record (diagnostics; the verified outcome
        is read from the evaluator channel)."""
        r = self._call({"op": "episode", "ticket": str(ticket), "learn": bool(learn), "seed": int(seed),
                        "budget": None if budget is None else int(budget)})
        if not r.get("ok"):
            raise LearnerHostError(f"episode failed in the learner process: {r.get('error')}")
        return r.get("record") or {}

    def function(self, target: str, kw: dict | None = None, timeout: float | None = None) -> Any:
        """Call ``target(participant, **kw)`` inside the learner process (``"module:function"``): the learner contract
        of `crucible.experience.remote.evaluate`, with a `RemoteParticipant` over the inherited participant pipe
        (protocol ``experience-remote``). Returns the function's JSON result."""
        r = self._call({"op": "function", "target": str(target), "kw": dict(kw or {})}, timeout=timeout)
        if not r.get("ok"):
            raise LearnerFunctionError(f"{target} failed in the learner process: {r.get('error')}",
                                       error=r.get("error"), trace=r.get("trace"))
        return r.get("value")

    def jail_path(self, path: str) -> str:
        """Where the jail reads `path`, a file of one of the code directories (its reachable copy may differ)."""
        rp = os.path.realpath(path)
        for host, jailed in self.code_map.items():
            if rp == host or rp.startswith(host + "/"):
                return jailed + rp[len(host):]
        raise LearnerHostError(f"{path} is not in a code directory of this learner")

    def call(self, method: str, *args) -> Any:
        """Call a public method of the learner inside its process (JSON arguments and result)."""
        r = self._call({"op": "call", "method": str(method), "args": list(args)})
        if not r.get("ok"):
            raise LearnerHostError(f"{method} failed in the learner process: {r.get('error')}")
        return r.get("value")

    def checkpoint(self) -> dict:
        """Have the learner write its checkpoint (`fresh.save_checkpoint`) inside its private directory, copy the two
        files weights-only evaluation loads out of the jail (no links followed, size-capped) and compute the manifest
        here: the SHA-256 of arch.json and the parameter hash of params.npz loaded without pickle."""
        r = self._call({"op": "checkpoint"})
        if not r.get("ok"):
            raise LearnerHostError(f"checkpoint failed in the learner process: {r.get('error')}")
        src = os.path.realpath(os.path.join(self.work, os.path.basename(str(r.get("dir", "")))))
        if os.path.dirname(src) != os.path.realpath(self.work):
            raise LearnerHostError("the learner named a checkpoint outside its directory")
        dst = tempfile.mkdtemp(prefix="ckpt-", dir=self.out_dir)
        for name in ("arch.json", "params.npz"):
            try:
                fd = os.open(os.path.join(src, name), os.O_RDONLY | os.O_NOFOLLOW)
            except OSError as e:
                raise LearnerHostError(f"checkpoint file {name}: {e.strerror}")
            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_CKPT_FILE:
                    raise LearnerHostError(f"checkpoint file {name} is not a regular file within the size limit")
                with os.fdopen(os.dup(fd), "rb") as fh, open(os.path.join(dst, name), "wb") as out:
                    shutil.copyfileobj(fh, out, 1 << 20)
            finally:
                os.close(fd)
        import numpy as np
        from ..research.v5.learners import params_hash
        arch_bytes = open(os.path.join(dst, "arch.json"), "rb").read()
        try:
            arch = json.loads(arch_bytes.decode("utf-8"))
            with np.load(os.path.join(dst, "params.npz"), allow_pickle=False) as z:
                params = {k: np.array(z[k]) for k in z.files}
        except (ValueError, OSError, UnicodeDecodeError) as e:
            raise LearnerHostError(f"the checkpoint cannot be read safely: {type(e).__name__}")
        shutil.rmtree(src, ignore_errors=True)        # copied out: it no longer counts against the learner's quota
        return {"dir": dst, "arch_sha256": hashlib.sha256(arch_bytes).hexdigest(), "params_hash": params_hash(params),
                "arch": arch.get("arch") if isinstance(arch, dict) else None,
                "n_params": int(sum(a.size for a in params.values())), "hashed_by": "host"}

    def stderr_tail(self) -> str:
        try:
            self._err.flush()
            with open(os.path.join(self.out_dir, "stderr.log"), "rb") as fh:
                fh.seek(max(0, os.path.getsize(fh.name) - 4000))
                return fh.read().decode(errors="replace").replace(self.work, "<learner>")
        except OSError:
            return ""

    def kill(self) -> None:
        if self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, 9)
            except OSError:
                pass
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass

    def close(self) -> None:
        if getattr(self, "proc", None) is not None and self.proc.poll() is None:
            try:
                self._call({"op": "close"}, timeout=10)
            except (LearnerHostError, OSError, ValueError):
                pass
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.kill()
        try:
            self._err.close()
        except Exception:  # noqa: BLE001
            pass
        _release_uid(getattr(self, "uid", None))
        self.uid = None
        for p in (getattr(self, "_cfg", None),):
            if p:
                try:
                    os.unlink(p)
                except OSError:
                    pass
        shutil.rmtree(getattr(self, "work", ""), ignore_errors=True)
        shutil.rmtree(getattr(self, "out_dir", ""), ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
