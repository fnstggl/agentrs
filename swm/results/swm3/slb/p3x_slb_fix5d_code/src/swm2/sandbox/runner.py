"""Python API over the namespace engine (nsbox.py): run a command with no network, writes only to an allowed work
directory, a read-only view of allowed paths, a scrubbed environment, CPU / wall / memory / process limits, and
death with the parent.

    from swm2.sandbox import SandboxSpec, Limits, run
    res = run(SandboxSpec(argv=["/usr/bin/python3", "-c", "print(1)"], limits=Limits(wall_s=5)))

The engine always runs in a separate process (/usr/bin/python3 -IS nsbox.py), never in the caller's, so the
caller's threads, signal handlers and open files are not involved. See nsbox.py for the guarantees.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
NSBOX = HERE / "nsbox.py"
SHIM_DIR = HERE / "bin"
ENGINE_PYTHON = "/usr/bin/python3"           # under /usr, so it is visible inside every sandbox (nesting)
SYSTEM_LINKS = ("/lib", "/lib64", "/bin", "/sbin")
SYSTEM_ETC = ("/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d", "/etc/alternatives", "/etc/localtime",
              "/etc/passwd", "/etc/group", "/etc/nsswitch.conf")
WORK = "/work"


@dataclass
class Limits:
    wall_s: float | None = 60.0     # monitor kills the whole pid namespace (exit 124)
    cpu_s: int | None = 60          # RLIMIT_CPU per process
    mem_mb: int | None = 1024       # cgroup memory limit for the whole sandbox (privileged mode)
    as_mb: int | None = None        # RLIMIT_AS per process (breaks some runtimes that reserve address space)
    nproc: int | None = 64          # RLIMIT_NPROC for the sandbox uid (counts threads too)
    pids: int | None = 256          # cgroup pids.max for the whole sandbox (privileged mode)
    fsize_mb: int | None = 64       # RLIMIT_FSIZE
    nofile: int | None = 256        # RLIMIT_NOFILE
    tmp_mb: int = 64                # size of every tmpfs (/tmp, the private /work)
    strict: bool = True             # refuse to start (exit 1, nothing runs) when mem_mb / pids are requested and
                                    # the cgroup limit cannot be put in force (no privileged mode, no delegated
                                    # cgroup v2 subtree); False: best effort, as bubblewrap would
    unlimited: bool = False         # strict only: mem_mb / pids left None or 0 is INTENDED (no cgroup limit for
                                    # it). Without this flag a strict sandbox that lacks either limit does not
                                    # start: a zero is never silently "no limit" (audit round 2)


@dataclass
class SandboxSpec:
    argv: list[str]
    workdir: str | None = None              # host directory bound writable at its own path (cwd); None: private
                                            # tmpfs at /work (nothing written survives)
    writable: list[str] = field(default_factory=list)
    readonly: list[str] = field(default_factory=list)
    binds: list[tuple[str, str, bool]] = field(default_factory=list)   # (host source, inside target, writable)
    env: dict[str, str] | None = None       # exactly this environment (None: a minimal default)
    network: bool = False                   # False: own network namespace, loopback only
    limits: Limits = field(default_factory=Limits)
    system: bool = True                     # /usr and the /lib,/bin links read-only, minimal /etc
    dev: bool = True                        # minimal /dev (null, zero, full, random, urandom, tty, pts, shm)
    proc: bool = True                       # a proc of the sandbox's own pid namespace
    inside_uid: int | None = None           # None: the command runs as the unprivileged sandbox uid itself;
                                            # 0: it appears as uid 0 inside a user namespace (still unprivileged)
    pass_fds: tuple[int, ...] = ()
    chdir: str | None = None
    record_dir: str | None = None           # one JSON record of the applied policy per run
    sandbox_uid: int | None = None          # host uid of the command (default: 100000000 + monitor pid)
    seccomp: str | None = None              # "skill": nsbox's system-call filter (socket families, keyrings,
                                            # mount / namespace / ptrace / bpf ... denied). Not for sandboxes that
                                            # nest sandboxes (hermit): the filter forbids unshare and mount


@dataclass
class Result:
    returncode: int
    stdout: str
    stderr: str
    wall_s: float
    timed_out: bool


def build(spec: SandboxSpec) -> dict:
    """The engine's JSON spec (ordered mount operations, namespaces, limits, environment, command)."""
    ops: list[list] = []
    if spec.system:
        ops.append(["ro-bind", "/usr", "/usr"])
        for link in SYSTEM_LINKS:
            if os.path.islink(link):
                ops.append(["symlink", os.readlink(link), link])
            elif os.path.isdir(link):
                ops.append(["ro-bind", link, link])
        for path in SYSTEM_ETC:
            if os.path.exists(path):
                ops.append(["ro-bind", path, path])
    if spec.dev:
        ops.append(["dev", "/dev"])
    if spec.proc:
        ops.append(["proc", "/proc"])
    ops.append(["tmpfs", "/tmp", {"size": f"{spec.limits.tmp_mb}m"}])
    for path in spec.readonly:
        ops.append(["ro-bind", str(path), str(path)])
    for path in spec.writable:
        ops.append(["bind", str(path), str(path)])
    for source, target, writable in spec.binds:
        ops.append(["bind" if writable else "ro-bind", str(source), str(target)])
    if spec.workdir:
        ops.append(["bind", str(spec.workdir), str(spec.workdir)])
        cwd = str(spec.workdir)
    else:
        ops.append(["tmpfs", WORK, {"size": f"{spec.limits.tmp_mb}m"}])
        cwd = WORK
    env = spec.env if spec.env is not None else {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": cwd,
                                                 "LANG": "C.UTF-8", "TMPDIR": "/tmp"}
    lim = spec.limits
    return {"argv": list(spec.argv), "ops": ops,
            "unshare": {"user": True, "pid": True, "net": not spec.network, "ipc": True, "uts": True,
                        "cgroup": True},
            "chdir": spec.chdir or cwd, "env": dict(env), "die_with_parent": True, "new_session": True,
            "limits": {k: v for k, v in {"wall_s": lim.wall_s, "cpu_s": lim.cpu_s, "mem_mb": lim.mem_mb,
                                         "as_mb": lim.as_mb, "nproc": lim.nproc, "pids": lim.pids,
                                         "fsize_mb": lim.fsize_mb, "nofile": lim.nofile}.items() if v},
            "tmpfs_mb": lim.tmp_mb, "ro_root": True, "inside_uid": spec.inside_uid,
            "sandbox_uid": spec.sandbox_uid, "record_dir": spec.record_dir, "strip_setuid": True,
            "strict": bool(lim.strict), "unlimited": bool(lim.unlimited), "seccomp": spec.seccomp}


class SandboxUnavailable(RuntimeError):
    """The namespace sandbox cannot run on this host (not Linux, no memfd_create, no engine interpreter, user
    namespaces refused, or a limit it was asked for cannot be enforced). Raised by ``popen`` / ``run`` before
    anything is started; callers must fail closed (never fall back to in-process exec)."""


SYSTEMD_RUN = "/usr/bin/systemd-run"
_probe: dict | None = None          # {"reason": str, "prefix": [...], "env": {...}, "cgroup": "direct" | "scope"}


def _static_reason() -> str:
    if not sys.platform.startswith("linux"):
        return f"the namespace sandbox needs Linux namespaces (this platform is {sys.platform})"
    if not hasattr(os, "memfd_create"):
        return "os.memfd_create is not available"
    if not os.path.exists(ENGINE_PYTHON):
        return f"the engine interpreter {ENGINE_PYTHON} does not exist"
    return ""


def _scope_prefix() -> tuple[list[str], dict]:
    """A transient systemd user scope with Delegate=yes around one engine process: the engine is then alone in a
    cgroup v2 subtree it owns and can put the sandbox's memory / pids limits in force without privileges
    (nsbox._v2_base, case 3). `systemd-run --scope` execs the engine in place (same pid, same inherited fds)."""
    runtime = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    env = {"XDG_RUNTIME_DIR": runtime}
    if os.environ.get("DBUS_SESSION_BUS_ADDRESS"):
        env["DBUS_SESSION_BUS_ADDRESS"] = os.environ["DBUS_SESSION_BUS_ADDRESS"]
    manager = ["--user"] if os.geteuid() != 0 else []
    return [SYSTEMD_RUN, *manager, "--scope", "--quiet", "--collect", "-p", "Delegate=yes", "--"], env


def _start(spec: SandboxSpec, prefix: list[str], extra_env: dict, **kwargs) -> subprocess.Popen:
    lim = spec.limits
    if lim.strict and not lim.unlimited and not (lim.mem_mb and lim.pids):
        raise SandboxUnavailable("strict limits without a memory or pids cgroup limit (mem_mb / pids is None or 0) "
                                 "and without Limits(unlimited=True): nothing was started")
    fd = _spec_fd(build(spec))
    try:
        return subprocess.Popen([*prefix, ENGINE_PYTHON, "-IS", str(NSBOX), "--spec-fd", str(fd)],
                                pass_fds=(fd, *spec.pass_fds), env={"LANG": "C.UTF-8", **extra_env}, **kwargs)
    finally:
        os.close(fd)


def probe(refresh: bool = False) -> dict:
    """Once per process: can a sandbox with the default (strict) limits actually start here, and how? Runs
    /usr/bin/true in one, first directly (privileged mode, or this process already sits in a delegated cgroup
    layout), then inside a transient delegated systemd scope. "reason" is "" when one of them worked; otherwise
    it says what failed, and ``popen`` / ``run`` raise SandboxUnavailable (fail closed: there is no mode in which a
    requested memory or pids limit is silently not enforced)."""
    global _probe
    if _probe is not None and not refresh:
        return _probe
    reason = _static_reason()
    out = {"reason": reason, "prefix": [], "env": {}, "cgroup": ""}
    if not reason:
        attempts = [("direct", [], {})]
        if os.path.exists(SYSTEMD_RUN):
            attempts.append(("scope", *_scope_prefix()))
        errors = []
        for how, prefix, env in attempts:
            try:
                proc = _start(SandboxSpec(argv=[os.path.realpath("/usr/bin/true")], limits=Limits(wall_s=10)),
                              prefix, env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              stderr=subprocess.PIPE, text=True)
                _, err = proc.communicate(timeout=30)
            except (OSError, subprocess.TimeoutExpired) as exc:
                errors.append(f"{how}: {type(exc).__name__}: {exc}")
                continue
            if proc.returncode == 0:
                out.update(reason="", prefix=prefix, env=env, cgroup=how)
                break
            errors.append(f"{how}: exit {proc.returncode}: {(err or '').strip()[-400:]}")
        else:
            out["reason"] = "the namespace sandbox cannot start with its limits enforced (" + " | ".join(errors) + ")"
    _probe = out
    return out


def unavailable_reason() -> str:
    """Why the namespace sandbox cannot run on this host ("" = it can: a probe sandbox started with the default
    limits in force; see ``probe``). Cached per process."""
    return _static_reason() or probe()["reason"]


def _spec_fd(engine_spec: dict) -> int:
    fd = os.memfd_create("nsbox-spec", 0)          # inheritable only through pass_fds
    os.write(fd, json.dumps(engine_spec).encode())
    os.lseek(fd, 0, os.SEEK_SET)
    return fd


def popen(spec: SandboxSpec, **kwargs) -> subprocess.Popen:
    """Start the sandbox; the caller owns the Popen (stdin/stdout/stderr as given in kwargs)."""
    reason = unavailable_reason()
    if reason:
        raise SandboxUnavailable(reason)
    state = probe()
    return _start(spec, state["prefix"], state["env"], **kwargs)


def run(spec: SandboxSpec, *, input: str | None = None, capture: bool = True,
        timeout: float | None = None) -> Result:
    """Run to completion. `timeout` (outer, seconds) is a backstop beyond the sandbox's own wall limit: on expiry
    the engine is killed, and with it, through the death signals, the whole sandbox."""
    started = time.monotonic()
    proc = popen(spec, stdin=subprocess.PIPE if input is not None else subprocess.DEVNULL,
                 stdout=subprocess.PIPE if capture else None, stderr=subprocess.PIPE if capture else None,
                 text=True)
    backstop = timeout if timeout is not None else ((spec.limits.wall_s or 3600) + 30)
    try:
        out, err = proc.communicate(input, timeout=backstop)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
        return Result(124, out or "", err or "", round(time.monotonic() - started, 3), True)
    return Result(proc.returncode, out or "", err or "", round(time.monotonic() - started, 3),
                  proc.returncode == 124)


def shim_dir() -> Path:
    """The directory holding the `bwrap` shim: an executable copy of nsbox.py whose shebang names the resolved
    system interpreter (so it starts inside sandboxes that bind /usr but not /etc/alternatives). Prepend it to PATH
    for hermit runs only; it is never installed system-wide."""
    target = SHIM_DIR / "bwrap"
    body = NSBOX.read_bytes().split(b"\n", 1)[1]
    data = b"#!" + os.path.realpath("/usr/bin/python3").encode() + b" -IS\n" + body
    if not target.exists() or target.read_bytes() != data:
        SHIM_DIR.mkdir(exist_ok=True)
        tmp = target.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.chmod(0o755)
        tmp.replace(target)
    return SHIM_DIR


def hermit_env(base: dict | None = None, **extra: str) -> dict:
    """An environment for a hermit test run: the shim first on PATH (only for this process tree)."""
    env = dict(os.environ if base is None else base)
    env["PATH"] = f"{shim_dir()}{os.pathsep}{env.get('PATH', '')}"
    env.update(extra)
    return env


__all__ = ["Limits", "SandboxSpec", "Result", "build", "popen", "run", "shim_dir", "hermit_env", "NSBOX",
           "SandboxUnavailable", "unavailable_reason", "probe"]

