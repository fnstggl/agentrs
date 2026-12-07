"""What each jailed role can read, and the identities it runs as (ISOLATION_DESIGN.md section 3; D6-13).

Ported from the Crucible 5 learner jail (crucible/src/crucible/sandbox/learnerhost.py at c6/o-legacy 853c4d456:
`jail_tree`, `_site_view`, `_protected`/`_exposure`, `_instance_uid`; DEFECTS DEF-O-31..O-33).

* `client_tree()`: the client package `crucible6_client` copied into a root-owned, content-keyed directory of the
  jail base and verified file by file on reuse - the only Crucible code a learner process can import.
* `code_tree(name, files)`: the same for a learner's own code given as files (e.g. the Track A learner bundle).
* `site_view(modules)`: site-packages as a directory of links to the entries the import closure of `modules` uses
  (plus their dist-info and .libs directories) and one read-only rule per entry; site-packages itself is never
  granted, so a role can neither list it nor open anything outside the allow-list (no crucible distribution, no .pth
  file).
* `protected(...)` / `exposure(...)`: the paths a role's read set may not contain (or lie inside); the launcher
  refuses to start a role whose jail would expose one (fail closed).
* `claim_uid(kind)` / `release_uid(uid)`: one uid per role instance, claimed machine-wide (O_EXCL claim file with the
  launcher's pid and start time; a uid any live process runs as is skipped).
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import sysconfig
import tempfile
import time

SHARED_BASE = "/var/tmp/crucible6-jail"
BASE = os.environ.get("CRUCIBLE6_JAIL_DIR", SHARED_BASE)
# uid claims are host-wide, whatever the jail directory: two jail directories must never hand out one uid (C6-ISO-13)
UID_CLAIMS = os.environ.get("CRUCIBLE6_UID_CLAIMS", os.path.join(SHARED_BASE, "uid-claims"))
# set (to the jail directory) by a runner that owns a private jail directory: the sweep keeps its per-run entries
PRIVATE_ENV = "CRUCIBLE6_JAIL_PRIVATE"
UID_BASE = 0x5E000000            # Crucible 6 role uids: UID_BASE + [0, UID_SPAN) (Crucible 5 uses 0x5D......)
UID_SPAN = 0x10000
RO_SYSTEM = ["/usr", "/lib", "/lib64", "/etc/ld.so.cache", "/etc/localtime", "/usr/share/zoneinfo",
             "/etc/alternatives"]
# machine-wide CPU descriptions numerical libraries read at import (no process's information)
CPU_INFO = ("/proc/cpuinfo", "/sys/devices/system/cpu")
CLIENT_FILES = ("crucible6_client/__init__.py", "crucible6_client/frames.py", "crucible6_client/env.py",
                "crucible6_client/formal.py")
# the import closure of a Track A learner; scipy.linalg because jaxlib's LAPACK kernels (QR in the orthogonal
# initialiser) load scipy's cython_lapack lazily
LEARNER_MODULES = ("numpy", "jax", "jax.numpy", "flax", "flax.linen", "flax.serialization", "optax", "scipy.linalg",
                   "scipy.linalg.cython_lapack")
WORLD_MODULES = ("numpy", "jax", "jax.numpy", "crucible6.env.vecenv", "crucible6.env.pool", "crucible6.ref",
                 "crucible6.gen", "crucible6.jaxb")
STALE_S = 2 * 86400
_TREE_VERSION = b"crucible6-jail-tree/1\n"


class IsolationError(RuntimeError):
    pass


def src_root() -> str:
    """crucible6/src (holds the crucible6 and crucible6_client packages)."""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def repo_root() -> str:
    d = os.path.realpath(src_root())
    while d != "/":
        if os.path.exists(os.path.join(d, ".git")):
            return d
        d = os.path.dirname(d)
    return os.path.dirname(os.path.dirname(os.path.realpath(src_root())))


def base() -> str:
    os.makedirs(BASE, exist_ok=True)
    os.chmod(BASE, 0o711)
    return BASE


def use_base(path: str) -> str:
    """Make `path` the jail directory of this process and of the descendants it starts from now on
    (CRUCIBLE6_JAIL_DIR). Returns the previous one. E11/v7 C22'': a private jail directory per evidence run."""
    global BASE
    prev, BASE = BASE, path
    os.environ["CRUCIBLE6_JAIL_DIR"] = path
    return prev


def loaders() -> list[str]:
    out = []
    for pat in ("/lib64/ld-linux*.so*", "/lib/x86_64-linux-gnu/ld-linux*.so*",
                "/usr/lib/x86_64-linux-gnu/ld-linux*.so*", "/lib/ld-linux*.so*", "/usr/lib64/ld-linux*.so*"):
        out.extend(os.path.realpath(p) for p in glob.glob(pat))
    return sorted(set(out))


def write_cfg(cfg: dict, where: str) -> str:
    fd, path = tempfile.mkstemp(prefix="jail-", suffix=".json", dir=where)
    with os.fdopen(fd, "w") as fh:
        json.dump(cfg, fh)
    os.chmod(path, 0o600)
    return path


def capabilities() -> dict:
    """What the jail needs here: root (to change uid), Landlock (ABI), libseccomp."""
    import ctypes
    import ctypes.util
    out = {"root": os.geteuid() == 0, "landlock_abi": 0, "seccomp": False}
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        out["landlock_abi"] = max(0, int(libc.syscall(444, None, 0, 1)))
    except OSError:
        pass
    out["seccomp"] = bool(ctypes.util.find_library("seccomp"))
    return out


def available() -> tuple[bool, str]:
    c = capabilities()
    if not c["root"]:
        return False, "not running as root (cannot switch to a role uid)"
    if c["landlock_abi"] < 1 or not c["seccomp"]:
        return False, f"Landlock/seccomp unavailable ({c})"
    return True, f"landlock ABI {c['landlock_abi']}, seccomp"


# ---------------------------------------------------------------------------------------------- disk policy
# WS-R review M4_E11v5: 20 GB of never-pruned learner-root bases (about 640 MB each) accumulated on the disk shared
# with live CAM. The policy:
# - a learner's chroot is removed when the learner is closed (Role.close);
# - per-run directories that no live process uses are removed as orphans once older than SWEEP_GRACE_S;
# - learner-root bases are an LRU cache capped at BASE_CACHE_BYTES (bases in use or used within the grace are kept);
# - small content-keyed trees are removed after SHARED_TREE_STALE_S unused.
# `sweep()` applies all of it. A Cluster runs it at start (at most once per SWEEP_EVERY_S per host), and
# learner_root_base enforces the cap after building a new base.
BASE_CACHE_BYTES = 2 << 30
SWEEP_GRACE_S = 600
SWEEP_EVERY_S = 600
SHARED_TREE_STALE_S = 86400
PER_RUN_PREFIXES = ("chroot-", "learner-", "verifier-", "evaluator-", "simulator-", "orchestrator-", "inproc-",
                    "slot-selftest-", ".root-tmp-")
SHARED_PREFIXES = ("copy-", "site-", "client-", "code-", "closure-", ".copy-tmp-", ".site-tmp-")


def _entry(p: str):
    root = base().rstrip("/") + "/"
    p = os.path.normpath(p)
    return p[len(root):].split("/")[0] if p.startswith(root) else None


# ---------------------------------------------------------------------------------------------- run journal
# E11/v6.1 C22' (deviation: E11/v6 C22 FAILED at 134aaae8a because it counted every per-run entry that appeared in
# the shared jail directory during the run, and another session's concurrent test suite left six). A run sets
# JOURNAL_ENV to a file; this process and every descendant that inherits the variable then record each per-run entry
# they create (per_run_dir) and remove (remove_per_run), and each uid they claim and release. Role processes never
# inherit it (role_env is a complete environment); without the variable nothing is recorded.
JOURNAL_ENV = "CRUCIBLE6_JAIL_JOURNAL"


def journal(op: str, **kw) -> None:
    path = os.environ.get(JOURNAL_ENV)
    if not path:
        return
    pid = os.getpid()
    line = json.dumps(dict(kw, op=op, pid=pid, start=_proc_start(pid), t=round(time.time(), 3)), sort_keys=True)
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_CLOEXEC, 0o600)
    try:
        os.write(fd, (line + "\n").encode())
    finally:
        os.close(fd)


def per_run_dir(prefix: str) -> str:
    """A new top-level entry of the jail directory (tempfile.mkdtemp, mode 0700), recorded in the run journal."""
    d = tempfile.mkdtemp(prefix=prefix, dir=base())
    journal("create", entry=os.path.basename(d), dir=BASE)
    return d


def remove_per_run(path: str) -> None:
    """shutil.rmtree (errors ignored); a top-level entry of the jail directory is recorded in the run journal, with
    whether it is gone."""
    shutil.rmtree(path, ignore_errors=True)
    p = os.path.normpath(path)
    if os.path.dirname(p) == os.path.normpath(base()):
        journal("remove", entry=os.path.basename(p), gone=not os.path.lexists(p), dir=BASE)


def entries_in_use() -> set:
    """Top-level entries of the jail directory that a live process uses: as its root, working directory or
    executable, through an open descriptor, on its command line, or in the read / exec / write / chroot lists of a
    live jail configuration."""
    used, cfgs = set(), set()
    for pid in (d for d in os.listdir("/proc") if d.isdigit()):
        refs = []
        for name in ("root", "cwd", "exe"):
            try:
                refs.append(os.readlink(f"/proc/{pid}/{name}"))
            except OSError:
                pass
        try:
            for fd in os.listdir(f"/proc/{pid}/fd"):
                try:
                    refs.append(os.readlink(f"/proc/{pid}/fd/{fd}"))
                except OSError:
                    pass
        except OSError:
            pass
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as fh:
                for a in fh.read().decode(errors="replace").split("\0"):
                    refs += [m for m in a.replace('"', " ").replace(",", " ").split() if m.startswith(base())]
                    if a.startswith(base()) and a.endswith(".json"):
                        cfgs.add(a)
        except OSError:
            pass
        for r in refs:
            e = _entry(r.replace(" (deleted)", ""))
            if e:
                used.add(e)
    for c in cfgs:
        try:
            with open(c) as fh:
                cfg = json.load(fh)
        except (OSError, ValueError):
            continue
        for k in ("ro", "exec", "rw", "chown"):
            used.update(e for e in (_entry(p) for p in cfg.get(k, [])) if e)
        if cfg.get("chroot"):
            used.add(_entry(cfg["chroot"]))
    return used


def _tree_bytes(p: str) -> int:
    marker = os.path.join(p, ".complete")          # a base records its size in its (root-only) completion marker
    try:
        with open(marker) as fh:
            return int(fh.read())
    except (OSError, ValueError):
        pass
    n = 0
    for dp, _, fns in os.walk(p):
        for f in fns:
            try:
                n += os.lstat(os.path.join(dp, f)).st_size
            except OSError:
                pass
    return n


def sweep(keep=(), force: bool = False) -> dict:
    """Apply the disk policy to the jail directory; returns what was removed and kept. Never removes an entry in
    `keep`, one a live process uses, one touched within SWEEP_GRACE_S, or the uid claims; in a run's private jail
    directory (PRIVATE_ENV) never a per-run entry (they are that run's hygiene evidence)."""
    b = base()
    stamp = os.path.join(b, ".last-sweep")
    now = time.time()
    if not force:
        try:
            if now - os.stat(stamp).st_mtime < SWEEP_EVERY_S:
                return {"skipped": True}
        except OSError:
            pass
    try:
        with open(stamp, "w"):
            pass
    except OSError:
        pass
    used = entries_in_use() | {os.path.basename(k.rstrip("/")) for k in keep}
    private = os.environ.get(PRIVATE_ENV) == b       # a run's private directory: its per-run entries are its evidence
    removed, kept_bases, base_bytes = [], [], 0
    bases = []
    for e in os.listdir(b):
        p = os.path.join(b, e)
        try:
            age = now - os.lstat(p).st_mtime
        except OSError:
            continue
        if e in used or age < SWEEP_GRACE_S or e.startswith(("uid", ".last-sweep")):
            if e.startswith("root-"):
                base_bytes += _tree_bytes(p)
                kept_bases.append(e)
            continue
        if e.startswith("root-"):
            bases.append((now - age, e))
        elif (e.startswith(PER_RUN_PREFIXES) and not private) or \
                (e.startswith(SHARED_PREFIXES) and age > SHARED_TREE_STALE_S):
            shutil.rmtree(p, ignore_errors=True) if os.path.isdir(p) else os.unlink(p)
            removed.append(e)
    for _mt, e in sorted(bases, reverse=True):               # most recently used first
        p = os.path.join(b, e)
        n = _tree_bytes(p)
        if base_bytes + n <= BASE_CACHE_BYTES:
            base_bytes += n
            kept_bases.append(e)
        else:
            shutil.rmtree(p, ignore_errors=True)
            removed.append(e)
    return {"removed": sorted(removed), "bases_kept": sorted(kept_bases), "base_bytes": base_bytes}


# ---------------------------------------------------------------------------------------------- trees
def _prune(prefix: str, keep: str) -> None:
    b = base()
    for old in os.listdir(b):
        p = os.path.join(b, old)
        if old.startswith(prefix) and p != keep:
            try:
                if time.time() - os.lstat(p).st_mtime > STALE_S:
                    shutil.rmtree(p, ignore_errors=True)
            except OSError:
                pass


def _owned_readonly(st: os.stat_result) -> bool:
    return st.st_uid == os.getuid() and not st.st_mode & 0o022


def tree_matches(d: str, want: dict) -> bool:
    """Whether `d` holds exactly the files `want` (relative path -> bytes): regular files and directories owned by
    this (root) process, writable by nobody else, no links, nothing more."""
    found: dict = {}
    try:
        st = os.lstat(d)
        if not stat.S_ISDIR(st.st_mode) or not _owned_readonly(st):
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


def build_tree(prefix: str, want: dict) -> str:
    """A root-owned, read-only directory holding exactly `want` (relative path -> bytes), keyed by its content,
    under the jail base; verified file by file when reused."""
    h = hashlib.sha256(_TREE_VERSION)
    for rel in sorted(want):
        h.update(rel.encode() + b"\0" + hashlib.sha256(want[rel]).digest())
    dst = os.path.join(base(), f"{prefix}-{h.hexdigest()[:20]}")
    if tree_matches(dst, want):
        os.utime(dst)
        return dst
    _prune(f"{prefix}-", dst)
    _prune(f".{prefix}-tmp-", dst)
    tmp = tempfile.mkdtemp(prefix=f".{prefix}-tmp-", dir=base())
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
        except OSError:                       # another launcher built it first
            pass
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if not tree_matches(dst, want):
        raise IsolationError(f"the jail tree {dst} does not hold exactly the files it should (refusing to use it)")
    return dst


def client_tree() -> str:
    """The client package for learners: CLIENT_FILES copied from this checkout."""
    want = {}
    for rel in CLIENT_FILES:
        with open(os.path.join(src_root(), rel), "rb") as fh:
            want[rel] = fh.read()
    return build_tree("client", want)


def code_tree(name: str, files: dict) -> str:
    """A learner's own code given as {relative path: bytes}, as a root-owned read-only tree."""
    return build_tree(f"code-{name}", dict(files))


# ---------------------------------------------------------------------------------------------- site-packages view
def site_packages() -> str:
    import numpy
    return os.path.dirname(os.path.dirname(os.path.abspath(numpy.__file__)))


_CLOSURE = r"""
import importlib, json, os, sys
site, mods, extra = sys.argv[1], json.loads(sys.argv[2]), json.loads(sys.argv[3])
sys.path[:0] = extra + [site]
for m in mods:
    importlib.import_module(m)
tops = set()
for mod in list(sys.modules.values()):
    f = getattr(mod, "__file__", None)
    if f and os.path.realpath(f).startswith(os.path.realpath(site) + "/"):
        tops.add(os.path.relpath(os.path.realpath(f), os.path.realpath(site)).split("/")[0])
import importlib.metadata as md
dists = md.packages_distributions()
names = {t[:-3] if t.endswith(".py") else t for t in tops}
extra_entries = set()
for t in names:
    for dist in dists.get(t, []):
        try:
            d = md.distribution(dist)
            p = getattr(d, "_path", None)
            if p is not None and os.path.realpath(str(p)).startswith(os.path.realpath(site) + "/"):
                extra_entries.add(os.path.basename(str(p)))
        except Exception:
            pass
    if os.path.isdir(os.path.join(site, t + ".libs")):
        extra_entries.add(t + ".libs")
print(json.dumps(sorted(tops | extra_entries)))
"""


def _hidden_site_entry(name: str) -> bool:
    n = name.lower()
    return "crucible" in n or n.endswith((".pth", ".egg-link")) or n == "__pycache__"


def site_closure(modules, extra_path=()) -> list[str]:
    """The site-packages entries the import closure of `modules` uses (computed in a fresh interpreter; cached by the
    site's listing, the module list and the extra path)."""
    site = os.path.realpath(site_packages())
    key = hashlib.sha256(json.dumps([site, sorted(os.listdir(site)), list(modules), list(extra_path)]).encode())
    cache = os.path.join(base(), f"closure-{key.hexdigest()[:20]}.json")
    try:
        with open(cache) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        pass
    r = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", _CLOSURE, site, json.dumps(list(modules)),
                        json.dumps(list(extra_path))], capture_output=True, text=True, timeout=600,
                       env={"PATH": "/usr/bin:/bin", "JAX_PLATFORMS": "cpu"})
    if r.returncode != 0:
        raise IsolationError(f"cannot compute the site-packages closure of {modules}: {r.stderr[-800:]}")
    entries = [e for e in json.loads(r.stdout.strip().splitlines()[-1]) if not _hidden_site_entry(e)]
    tmp = cache + f".{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(entries, fh)
    os.replace(tmp, cache)
    return entries


def _view_matches(d: str, site: str, names: list) -> bool:
    try:
        st = os.lstat(d)
        if not stat.S_ISDIR(st.st_mode) or not _owned_readonly(st) or sorted(os.listdir(d)) != names:
            return False
        return all(os.readlink(os.path.join(d, e)) == os.path.join(site, e) for e in names)
    except OSError:
        return False


def site_view(modules, extra_path=()) -> tuple[str, list[str]]:
    """(directory for the role's module search path, read-only paths): links to the allow-listed entries and one
    read-only rule per entry; never site-packages itself."""
    site = os.path.realpath(site_packages())
    names = sorted(e for e in site_closure(modules, extra_path) if os.path.exists(os.path.join(site, e)))
    h = hashlib.sha256("\0".join([site] + names).encode()).hexdigest()[:20]
    dst = os.path.join(base(), f"site-{h}")
    if _view_matches(dst, site, names):
        os.utime(dst, follow_symlinks=False)
    else:
        _prune("site-", dst)
        tmp = tempfile.mkdtemp(prefix=".site-tmp-", dir=base())
        try:
            for e in names:
                os.symlink(os.path.join(site, e), os.path.join(tmp, e))
            os.chmod(tmp, 0o755)
            try:
                os.rename(tmp, dst)
            except OSError:
                pass
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        if not _view_matches(dst, site, names):
            raise IsolationError(f"the site-packages view {dst} is not what the launcher built")
    return dst, [os.path.join(site, e) for e in names]


# ---------------------------------------------------------------------------------------------- exposure guard
def protected(role: str, private_dirs=()) -> tuple[list[str], list[str]]:
    """(sealed, roots) for `role`: sealed paths may neither be contained in nor contain a jail path; roots may not be
    contained. A learner may read no Crucible source (the crucible6 and crucible packages, the original client
    package) and nothing containing the repository; every role is kept out of the private directories of the others
    (`private_dirs`: the orchestrator's run directory, the evaluator's salt directory, other roles' directories)."""
    sealed = {os.path.realpath(p) for p in private_dirs}
    roots: set = set()
    if role == "learner":
        src = os.path.realpath(src_root())
        rr = repo_root()
        sealed |= {os.path.join(src, "crucible6"), os.path.join(src, "crucible6_client"),
                   os.path.join(rr, "crucible", "src", "crucible")}
        roots.add(rr)
        site = os.path.realpath(site_packages())
        sealed |= {os.path.realpath(os.path.join(site, e)) for e in os.listdir(site) if "crucible" in e.lower()}
    return sorted(sealed), sorted(roots)


def exposure(paths, sealed, roots) -> str | None:
    for p in paths:
        rp = os.path.realpath(p)
        for f in list(sealed) + list(roots):
            if f == rp or f.startswith(rp.rstrip("/") + "/"):
                return f"{p} contains {f}"
        for f in sealed:
            if rp.startswith(f + "/"):
                return f"{p} lies inside {f}"
    return None


def _traversable(path: str) -> bool:
    """Whether any other uid (no supplementary groups) may search every directory down to `path`."""
    d = os.path.realpath(path)
    while True:
        try:
            st = os.stat(d)
        except OSError:
            return False
        if not st.st_mode & 0o001:
            return False
        if d == "/":
            return True
        d = os.path.dirname(d)


def reachable_copy(src: str) -> str:
    """`src` when a role uid can traverse to it, else a root-owned read-only copy under the jail base."""
    if _traversable(src):
        return src
    want = {}
    for dp, dns, fns in os.walk(src):
        dns[:] = sorted(d for d in dns if d != "__pycache__")
        for f in sorted(fns):
            if not f.endswith(".pyc"):
                p = os.path.join(dp, f)
                with open(p, "rb") as fh:
                    want[os.path.relpath(p, src)] = fh.read()
    return build_tree("copy", want)


def python_ro(sites_inside=()) -> list[str]:
    """Interpreter paths: stdlib, lib-dynload, the interpreter's directory and lib; a virtual environment's
    lib/pythonX.Y (which holds site-packages) is never granted whole."""
    py = os.path.realpath(sys.executable)
    paths = sysconfig.get_paths()
    stdlib, plat = os.path.realpath(paths["stdlib"]), os.path.realpath(paths["platstdlib"])
    sites = [os.path.realpath(site_packages())] + [os.path.realpath(s) for s in sites_inside]
    plat_ro = [plat]
    if plat != stdlib and any((s + "/").startswith(plat + "/") for s in sites):
        plat_ro = [os.path.join(plat, e) for e in sorted(os.listdir(plat))
                   if not any((s + "/").startswith(os.path.join(plat, e) + "/") for s in sites)]
    return [stdlib, os.path.join(stdlib, "lib-dynload"), *plat_ro, os.path.dirname(py),
            os.path.join(sys.base_prefix, "lib")]


# ---------------------------------------------------------------------------------------------- uids
def _claim_dir() -> str:
    parent = os.path.dirname(UID_CLAIMS)
    if not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)
        os.chmod(parent, 0o711)
    os.makedirs(UID_CLAIMS, mode=0o700, exist_ok=True)
    return UID_CLAIMS


def proc_rss_kb(pid: int) -> int | None:
    """VmRSS of `pid` in kB, read by this (orchestrator, root) process from /proc/<pid>/status; None if unreadable.
    E11/v7 C19(b): a role inside its chroot has no /proc, so it cannot measure itself (C6-ISO-14)."""
    try:
        with open(f"/proc/{int(pid)}/status") as fh:
            for ln in fh:
                if ln.startswith("VmRSS:"):
                    return int(ln.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


def _proc_start(pid: int) -> str:
    with open(f"/proc/{pid}/stat") as fh:
        return fh.read().rsplit(")", 1)[1].split()[19]


def _claim_alive(path: str) -> bool:
    try:
        pid, start = open(path).read().split()[:2]
        return _proc_start(int(pid)) == start
    except (OSError, ValueError, IndexError):
        return False


def _uid_busy(uid: int) -> bool:
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                if os.stat(f"/proc/{d}").st_uid == uid:
                    return True
            except OSError:
                continue
    return False


_N = [0]


def claim_uid(kind: str) -> int:
    _N[0] += 1
    start = int(hashlib.blake2b(f"{kind}|{os.getpid()}|{_N[0]}|{time.time_ns()}".encode(), digest_size=2).hexdigest(),
                16)
    d = _claim_dir()
    me = f"{os.getpid()} {_proc_start(os.getpid())}"
    for i in range(UID_SPAN):
        uid = UID_BASE + (start + i) % UID_SPAN
        path = os.path.join(d, str(uid))
        if os.path.exists(path):
            if _claim_alive(path):
                continue
            try:
                os.unlink(path)
            except OSError:
                continue
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            continue
        with os.fdopen(fd, "w") as fh:
            fh.write(me)
        if _uid_busy(uid):
            os.unlink(path)
            continue
        journal("claim", uid=uid, claim=me)
        return uid
    raise IsolationError("no free role uid")


def release_uid(uid: int | None) -> None:
    if uid is None:
        return
    path = os.path.join(_claim_dir(), str(int(uid)))
    try:
        if open(path).read().split()[0] == str(os.getpid()):
            os.unlink(path)
            journal("release", uid=int(uid))
    except (OSError, IndexError):
        pass


def my_claims() -> list[int]:
    d = _claim_dir()
    out = []
    for c in os.listdir(d):
        try:
            if open(os.path.join(d, c)).read().split()[:1] == [str(os.getpid())]:
                out.append(int(c))
        except (OSError, ValueError):
            pass
    return out


# ---------------------------------------------------------------------------------------------- learner chroot
# C6-ISO-1 (review R-E11-1): Landlock mediates opens, not stat/lstat/readlink/access. A learner runs chrooted into a
# tree that holds only its read set, so a guessed path outside it (crucible sources, other roles' directories,
# /proc/<pid>, the jail base) does not exist for it. Mount namespaces are not permitted in this container; chroot
# (CAP_SYS_CHROOT) is. Files are hard links (one filesystem), so a tree costs no data copies.
STDLIB_SKIP = ("test", "idlelib", "tkinter", "turtledemo", "ensurepip", "lib2to3")
DEVICES = (("null", 1, 3), ("zero", 1, 5), ("random", 1, 8), ("urandom", 1, 9))


def _elf_deps(paths) -> set:
    """Absolute paths of the shared libraries `paths` load (ldd), outside the given set."""
    out: set = set()
    for p in paths:
        r = subprocess.run(["ldd", p], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"})
        for line in r.stdout.splitlines():
            parts = line.split()
            if "=>" in parts:
                i = parts.index("=>")
                if i + 1 < len(parts) and parts[i + 1].startswith("/"):
                    out.add(parts[i + 1])
            elif parts and parts[0].startswith("/"):
                out.add(parts[0])
    return out


class _Mirror:
    def __init__(self, root: str):
        self.root, self.done = root, set()

    def dst(self, p: str) -> str:
        return self.root + p

    def path(self, p: str) -> None:
        """Mirror absolute path `p` (parents, symlinks on the way and their targets, then `p` itself)."""
        p = os.path.normpath(p)
        if p in self.done:
            return
        parts = p.strip("/").split("/")
        cur = ""
        for i, part in enumerate(parts):
            cur = cur + "/" + part
            st = os.lstat(cur)
            d = self.dst(cur)
            if stat.S_ISLNK(st.st_mode):
                t = os.readlink(cur)
                if not os.path.lexists(d):
                    os.symlink(t, d)
                self.done.add(cur)
                target = t if t.startswith("/") else os.path.normpath(os.path.join(os.path.dirname(cur), t))
                rest = "/".join(parts[i + 1:])
                self.path(os.path.join(target, rest) if rest else target)
                return
            if stat.S_ISDIR(st.st_mode):
                if not os.path.lexists(d):
                    os.mkdir(d, 0o755)
            elif stat.S_ISREG(st.st_mode):
                if not os.path.lexists(d):
                    self._link(cur, d)
            self.done.add(cur)

    def _link(self, src: str, d: str) -> None:
        """A private inode for `src` (C4' / C6-ISO-7 follow-up): a reflink clone where the filesystem has one, a copy
        otherwise. Hard links made the jail's files the host's own inodes (6,263 of 6,264), so lock state, atime and
        page-cache residency of the shared interpreter and site-packages were shared with every host process."""
        private_copy(src, d)

    def tree(self, top: str, skip=()) -> None:
        self.path(top)
        top = os.path.realpath(top)
        self.path(top)
        for dp, dns, fns in os.walk(top):
            dns[:] = [x for x in dns if not (dp == top and x in skip)]
            for x in dns:
                p = os.path.join(dp, x)
                d = self.dst(p)
                if os.path.islink(p):
                    if not os.path.lexists(d):
                        os.symlink(os.readlink(p), d)
                elif not os.path.lexists(d):
                    os.mkdir(d, 0o755)
            for f in fns:
                p = os.path.join(dp, f)
                d = self.dst(p)
                if os.path.lexists(d):
                    continue
                if os.path.islink(p):
                    os.symlink(os.readlink(p), d)
                else:
                    self._link(p, d)


FICLONE = 0x40049409
ATIME_FROZEN = 2 ** 31 - 2 * 86400            # January 2038: later than any time the relatime rule compares with


def private_copy(src: str, dst: str) -> None:
    """Copy `src` to a new inode `dst` (mode and mtime kept): a reflink clone (no data copied) where the filesystem
    supports one, a full copy otherwise."""
    import fcntl
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        try:
            fcntl.ioctl(fo.fileno(), FICLONE, fi.fileno())
        except OSError:
            shutil.copyfileobj(fi, fo, 1 << 20)
    shutil.copystat(src, dst)


def freeze_atimes(top: str) -> int:
    """Set the access time of every regular file below `top` (the jail's own copies) to ATIME_FROZEN, after its
    mtime and ctime. Reads then never update it (relatime updates only when atime <= mtime or ctime, or when it is
    a day old), so a learner reading a shared file shows nothing to another learner that stats it (C4'). Returns
    the number of files."""
    n = 0
    for dp, _, fns in os.walk(top):
        for f in fns:
            q = os.path.join(dp, f)
            st = os.lstat(q)
            if stat.S_ISREG(st.st_mode):
                os.utime(q, ns=(ATIME_FROZEN * 10 ** 9, st.st_mtime_ns), follow_symlinks=False)
                n += 1
    return n


def _root_sources(paths, trees) -> list:
    """(kind, path) of everything a learner root mirrors: `paths` (single entries) and `trees` (recursive)."""
    import sysconfig
    py = os.path.realpath(sys.executable)
    stdlib = os.path.realpath(sysconfig.get_paths()["stdlib"])
    libdir = os.path.join(sys.base_prefix, "lib")
    out = [("path", py)] + [("path", os.path.join(libdir, f)) for f in sorted(os.listdir(libdir))
                            if f.startswith("libpython")]
    out += [("stdlib", stdlib)] + [("tree", t) for t in trees] + [("path", p) for p in paths]
    out += [("path", p) for p in ("/etc/ld.so.cache",) if os.path.exists(p)]
    return out


def _sources_key(sources) -> str:
    h = hashlib.sha256(b"crucible6-learner-root/3-private-inodes\n")
    for kind, p in sources:
        h.update(f"{kind}|{p}\n".encode())
        top = os.path.realpath(p)
        if kind == "path":
            st = os.stat(top)
            h.update(f"{st.st_size}|{st.st_mtime_ns}|{st.st_ino}\n".encode())
            continue
        for dp, dns, fns in os.walk(top):
            dns.sort()
            for f in sorted(fns):
                try:
                    st = os.lstat(os.path.join(dp, f))
                except OSError:
                    continue
                h.update(f"{os.path.relpath(os.path.join(dp, f), top)}|{st.st_size}|{st.st_mtime_ns}\n".encode())
    return h.hexdigest()[:20]


def learner_root_base(paths=(), trees=()) -> str:
    """A content-keyed, root-owned tree mirroring a learner's read set at the same absolute paths: the interpreter
    and its shared libraries (ldd closure), the standard library (without its test suites and GUI packages), the
    given `trees` (client tree, site-packages view and entries, code trees) and `paths`, the device nodes null, zero,
    random and urandom, and an empty jail base directory for the learner's private directory."""
    sources = _root_sources(paths, trees)
    dst = os.path.join(base(), f"root-{_sources_key(sources)}")
    if os.path.exists(os.path.join(dst, ".complete")):
        os.utime(dst)
        return dst
    sweep(keep=[dst], force=True)                  # the LRU cap on bases (and orphans) before adding one
    tmp = per_run_dir(".root-tmp-")
    os.chmod(tmp, 0o755)
    try:
        m = _Mirror(tmp)
        for kind, p in sources:
            if kind == "path":
                m.path(p)
            else:
                m.tree(p, STDLIB_SKIP if kind == "stdlib" else ())
        elves = [os.path.realpath(sys.executable)]
        for dp, _, fns in os.walk(tmp):
            elves += [os.path.join(dp, f)[len(tmp):] for f in fns
                      if ".so" in f and not os.path.islink(os.path.join(dp, f))]
        for lib in sorted(_elf_deps(sorted(set(elves)))):
            m.path(lib)
        os.makedirs(m.dst("/dev"), 0o755, exist_ok=True)
        for name, major, minor in DEVICES:
            try:
                os.mknod(m.dst(f"/dev/{name}"), stat.S_IFCHR | 0o666, os.makedev(major, minor))
            except OSError:
                pass
        os.makedirs(m.dst(BASE), 0o711, exist_ok=True)
        os.chmod(m.dst(BASE), 0o711)
        freeze_atimes(tmp)
        size = _tree_bytes(tmp)
        with open(os.path.join(tmp, ".complete"), "w") as fh:
            fh.write(str(size))
        os.chmod(os.path.join(tmp, ".complete"), 0o600)
        try:
            os.rename(tmp, dst)
        except OSError:
            pass
    finally:
        remove_per_run(tmp)
    return dst


def learner_root(base_tree: str) -> str:
    """A per-instance copy of a learner root (hard links to the base's private inodes, which no host process
    uses; nothing of another learner exists in it)."""
    dst = per_run_dir("chroot-")
    os.rmdir(dst)
    r = subprocess.run(["cp", "-al", base_tree, dst], capture_output=True, text=True)
    if r.returncode != 0:
        remove_per_run(dst)
        raise IsolationError(f"cannot build the learner root: {r.stderr[-400:]}")
    os.chmod(dst, 0o755)
    return dst
