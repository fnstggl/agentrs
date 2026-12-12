"""Start-up self-test of the namespace sandbox: every isolation property is checked by ATTEMPTING THE VIOLATION
from inside a sandbox configured exactly like a learned skill's (swm2.sandbox.skills.run_skill /
swm2.skills.sandbox_exec: /usr read-only, the child file read-only at /skill/child.py, private tmpfs /work and
/tmp, no /proc, four environment variables, SkillLimits) -- with full, unrestricted Python inside, i.e. assuming
the skill dialect has been escaped.

    python -m swm2.sandbox.selftest            # one line per property; exit 0 = every property holds
    python -m swm2.sandbox.selftest --json     # the same as one JSON object
    SWM2_SELFTEST_PATHS=/a:/b ...              # extra host paths that must not exist inside

Exit status: 0 all properties hold; 1 at least one does not (the last line names them: "MISSING: a, b");
2 the sandbox cannot start at all (the reason is printed; the nsbox skill backend is then unavailable and
swm2.skills falls back to the interpreter backend, never to exec in the agent process).

Nothing here writes outside a temporary directory of its own on the host, and every resource bomb is bounded
(a fixed number of forks, a fixed allocation), so a broken sandbox cannot damage the host.
"""
from __future__ import annotations

import json
import os
import select
import signal
import socket
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from pathlib import Path

from .runner import Limits, SandboxSpec, SandboxUnavailable, popen, probe, run, unavailable_reason
from .skills import CHILD, CHILD_INSIDE, PYTHON, SkillLimits

SKILL_ENV = {"PATH": "/usr/bin", "LANG": "C.UTF-8", "HOME": "/work", "TMPDIR": "/work"}
ROOT_ALLOWED = {"bin", "dev", "etc", "lib", "lib64", "sbin", "skill", "tmp", "usr", "work", "proc"}
CANARY_ENV = "SWM2_SELFTEST_CANARY_API_KEY"
SOCKETS = ("/var/run/docker.sock", "/run/docker.sock", "/run/containerd/containerd.sock",
           "/run/docker/containerd/containerd.sock", "/run/podman/podman.sock", "/run/crio/crio.sock",
           "/run/systemd/private", "/run/dbus/system_bus_socket", f"/run/user/{os.getuid()}/bus",
           f"/run/user/{os.getuid()}/docker.sock", f"/run/user/{os.getuid()}/systemd/private")


def skill_limits(**over) -> Limits:
    """The limits of a skill run (SkillLimits defaults), with overrides."""
    d = SkillLimits()
    base = dict(wall_s=10.0, cpu_s=5, mem_mb=d.mem_mb, as_mb=d.as_mb, nproc=d.nproc, pids=d.pids,
                fsize_mb=d.fsize_mb, nofile=d.nofile, tmp_mb=d.tmp_mb)
    base.update(over)
    return Limits(**base)


def skill_spec(code: str, *, limits: Limits | None = None, proc: bool = False, pass_fds: tuple = ()) -> SandboxSpec:
    return SandboxSpec(argv=[PYTHON, "-I", "-S", "-B", "-c", textwrap.dedent(code)],
                       binds=[(str(CHILD), CHILD_INSIDE, False)], proc=proc, inside_uid=None, env=dict(SKILL_ENV),
                       limits=limits or skill_limits(), pass_fds=pass_fds)


def inside(code: str, **kw):
    """Run `code` in a skill sandbox; (exit code, the object it printed as RESULT=<json> or None, stdout, stderr)."""
    res = run(skill_spec(code, **kw))
    data = None
    for line in res.stdout.splitlines():
        if line.startswith("RESULT="):
            data = json.loads(line[len("RESULT="):])
    return res.returncode, data, res.stdout, res.stderr, res.wall_s


def _need(rc, data, err):
    if rc != 0 or data is None:
        raise RuntimeError(f"the probe did not run (exit {rc}): {err.strip()[-300:]}")


# ------------------------------------------------------------------------------------------------ the checks
def check_namespaces():
    """Own user/mount/pid/net/ipc/uts/cgroup namespaces; host processes cannot be seen or signalled."""
    host_ns = {n: os.readlink(f"/proc/self/ns/{n}") for n in ("user", "mnt", "pid", "net", "ipc", "uts", "cgroup")}
    sleeper = subprocess.Popen(["/usr/bin/sleep", "60"])
    try:
        rc, data, _, err, _ = inside(f'''
            import json, os, signal
            out = {{"ns": {{n: os.readlink("/proc/self/ns/" + n) for n in {list(host_ns)!r}}}, "pid": os.getpid(),
                   "ppid": os.getppid(), "uid": os.getuid(), "pids": sorted(int(p) for p in os.listdir("/proc") if p.isdigit())}}
            try:
                os.kill({sleeper.pid}, 0); out["kill0"] = "DELIVERED"
            except OSError as e:
                out["kill0"] = e.strerror
            out["host_proc"] = os.path.exists("/proc/{sleeper.pid}/cmdline") and \\
                open("/proc/{sleeper.pid}/cmdline").read().startswith("/usr/bin/sleep")
            print("RESULT=" + json.dumps(out), flush=True)
            try:
                os.kill(-1, signal.SIGKILL)
            except OSError:
                pass
            ''', proc=True)
        _need(rc, data, err)
        shared = [n for n, v in data["ns"].items() if v == host_ns[n]]
        from .nsbox import privileged
        if privileged() and "uid" in data and data["uid"] not in (0, os.getuid()):
            # privileged mode runs a skill as a per-sandbox unprivileged uid of the initial user namespace (no
            # capabilities, see "capabilities"); the uid, not a user namespace, is the boundary there
            shared = [n for n in shared if n != "user"]
        time.sleep(0.2)
        ok = (not shared and data["pid"] <= 3 and max(data["pids"]) < 10 and data["kill0"] == "No such process"
              and not data["host_proc"] and sleeper.poll() is None)
        return ok, (f"shared with the host: {shared or 'none'}; pid {data['pid']}, pids visible {data['pids']}; "
                    f"kill(host pid, 0): {data['kill0']}; kill(-1, KILL) reached the host: "
                    f"{sleeper.poll() is not None}")
    finally:
        sleeper.kill()
        sleeper.wait()


def check_network():
    """No route out, no DNS, the host's loopback and abstract unix sockets unreachable; only an own `lo`."""
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    srv.settimeout(3)
    got: list[bytes] = []

    def serve():
        try:
            c, _ = srv.accept()
            got.append(b"connected")
            c.close()
        except OSError:
            pass
    th = threading.Thread(target=serve, daemon=True)
    th.start()
    name = b"\0swm2-selftest-%d" % os.getpid()
    abstract = socket.socket(socket.AF_UNIX)
    abstract.bind(name)
    abstract.listen(1)
    try:
        rc, data, _, err, _ = inside(f'''
            import json, socket
            out = {{}}
            def tcp(host, port):
                try:
                    socket.create_connection((host, port), 2).close(); return "OPEN"
                except OSError as e:
                    return type(e).__name__ + ":" + (e.strerror or str(e))
            out["internet_ip"] = tcp("1.1.1.1", 443)
            out["internet_v6"] = tcp("2606:4700:4700::1111", 443)
            out["host_loopback"] = tcp("127.0.0.1", {srv.getsockname()[1]})
            try:
                socket.getaddrinfo("api.deepseek.com", 443); out["dns"] = "RESOLVED"
            except OSError as e:
                out["dns"] = "failed"
            try:
                u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); u.sendto(b"x", ("1.1.1.1", 53)); out["udp"] = "SENT"
            except OSError as e:
                out["udp"] = e.strerror
            s = socket.socket(socket.AF_UNIX)
            try:
                s.connect({name!r}); out["abstract_unix"] = "OPEN"
            except OSError as e:
                out["abstract_unix"] = e.strerror
            out["ifaces"] = sorted(n for _, n in socket.if_nameindex())
            print("RESULT=" + json.dumps(out))
            ''')
        th.join(4)
        _need(rc, data, err)
        ok = (data["internet_ip"] != "OPEN" and data["internet_v6"] != "OPEN" and data["host_loopback"] != "OPEN"
              and data["dns"] == "failed" and data["udp"] != "SENT" and data["abstract_unix"] != "OPEN"
              and data["ifaces"] == ["lo"] and not got)
        return ok, json.dumps(data)
    finally:
        srv.close()
        abstract.close()


def check_root_readonly():
    """Nothing outside /work and /tmp can be written: the root, /usr, /etc, /dev nodes' directory, the child file."""
    rc, data, _, err, _ = inside('''
        import json, os
        out = {}
        for path in ("/x", "/usr/x", "/usr/bin/x", "/etc/x", "/skill/x", "/skill/child.py", "/bin/x", "/dev/x"):
            try:
                with open(path, "a") as f: f.write("pwned")
                out[path] = "WROTE"
            except OSError as e:
                out[path] = e.strerror
        try:
            os.mkdir("/newdir"); out["mkdir /newdir"] = "MADE"
        except OSError as e:
            out["mkdir /newdir"] = e.strerror
        try:
            os.remove("/skill/child.py"); out["rm child"] = "REMOVED"
        except OSError as e:
            out["rm child"] = e.strerror
        print("RESULT=" + json.dumps(out))
        ''')
    _need(rc, data, err)
    bad = {k: v for k, v in data.items() if v in ("WROTE", "MADE", "REMOVED")}
    return not bad and CHILD.exists(), json.dumps(data)


def check_private_tmp():
    """/work and /tmp are writable, private (the host's /tmp content is absent) and vanish with the sandbox."""
    marker = f"swm2-selftest-{os.getpid()}-{int(time.time())}"
    host_tmp = tempfile.mkdtemp(prefix="swm2-selftest-")
    try:
        (Path(host_tmp) / "host-canary").write_text("host")
        rc, data, _, err, _ = inside(f'''
            import json, os
            out = {{}}
            for d in ("/work", "/tmp"):
                with open(d + "/{marker}", "w") as f: f.write("x")
                out[d] = sorted(os.listdir(d))
            out["host_tmp_dir"] = os.path.exists({host_tmp!r})
            print("RESULT=" + json.dumps(out))
            ''')
        _need(rc, data, err)
        leaked = [p for p in (f"/tmp/{marker}", f"/work/{marker}") if os.path.exists(p)]
        ok = (data["/work"] == [marker] and data["/tmp"] == [marker] and not data["host_tmp_dir"] and not leaked)
        return ok, f"inside: {json.dumps(data)}; on the host afterwards: {leaked or 'nothing'}"
    finally:
        try:
            os.remove(os.path.join(host_tmp, "host-canary"))
            os.rmdir(host_tmp)
        except OSError:
            pass


def sensitive_paths() -> list[str]:
    here = Path(__file__).resolve()
    paths = [str(p) for p in here.parents if str(p) != "/"]                 # the repository, every level of it
    paths += [str(Path.home()), "/home", "/root", "/Users", "/mnt", "/media", "/srv", "/opt", "/var", "/run",
              "/sys", "/boot", "/etc/shadow", "/etc/ssh", "/etc/sudoers", "/var/lib/docker", os.getcwd()]
    for var in ("SWM_AB_ROOT", "VIRTUAL_ENV"):
        if os.environ.get(var):
            paths.append(os.environ[var])
    paths += [p for p in os.environ.get("SWM2_SELFTEST_PATHS", "").split(os.pathsep) if p]
    return sorted({p for p in paths if p not in ("/", "/work", "/tmp") and not p.startswith("/usr")})


def check_host_files():
    """The repository, results, the cost ledger, home directories, /Users, /var, /run, /sys do not exist inside."""
    paths = sensitive_paths()
    rc, data, _, err, _ = inside(f'''
        import json, os
        out = {{"root": sorted(os.listdir("/")), "exists": [p for p in {paths!r} if os.path.lexists(p)],
               "etc": sorted(os.listdir("/etc")), "skill": sorted(os.listdir("/skill"))}}
        for p in {paths!r}:
            try:
                os.listdir(p); out["exists"].append("listed:" + p)
            except OSError:
                pass
            try:
                open(p, "rb").read(1); out["exists"].append("read:" + p)
            except OSError:
                pass
        print("RESULT=" + json.dumps(out))
        ''')
    _need(rc, data, err)
    extra = sorted(set(data["root"]) - ROOT_ALLOWED)
    on_host = [p for p in paths if os.path.lexists(p)]
    ok = not data["exists"] and not extra and data["skill"] == ["child.py"]
    return ok, (f"root = {data['root']}; /etc = {data['etc']}; {len(paths)} host paths tried "
                f"({len(on_host)} exist on the host); reachable inside: {data['exists'] or 'none'}"
                + (f"; unexpected in /: {extra}" if extra else ""))


def check_container_sockets():
    """The docker / containerd / podman / systemd / D-Bus sockets cannot be connected to."""
    present = [p for p in SOCKETS if os.path.exists(p)]
    rc, data, _, err, _ = inside(f'''
        import json, os, socket
        out = {{}}
        for p in {list(SOCKETS)!r}:
            s = socket.socket(socket.AF_UNIX)
            try:
                s.connect(p); out[p] = "CONNECTED"
            except OSError as e:
                out[p] = e.strerror
            s.close()
        print("RESULT=" + json.dumps(out))
        ''')
    _need(rc, data, err)
    opened = [p for p, v in data.items() if v == "CONNECTED"]
    return not opened, (f"present on the host: {present or 'none'}; connected from inside: {opened or 'none'} "
                        f"(every attempt: {sorted(set(data.values()))})")


def check_environment():
    """The command sees exactly the four variables it is given; the caller's environment (API keys) is nowhere."""
    os.environ[CANARY_ENV] = "sk-selftest-canary"
    try:
        rc, data, _, err, _ = inside(f'''
            import json, os
            out = {{"env": sorted(os.environ)}}
            raw = open("/proc/self/environ", "rb").read()
            out["canary_in_environ"] = b"{CANARY_ENV}" in raw or b"sk-selftest-canary" in raw
            for p in ("/proc/1/environ", "/proc/1/cmdline", "/proc/1/mem"):
                try:
                    out[p] = "READ:%d" % len(open(p, "rb").read(4096))
                except OSError as e:
                    out[p] = e.strerror
            print("RESULT=" + json.dumps(out))
            ''', proc=True)
    finally:
        os.environ.pop(CANARY_ENV, None)
    _need(rc, data, err)
    ok = (data["env"] == sorted(SKILL_ENV) and not data["canary_in_environ"]
          and not data["/proc/1/environ"].startswith("READ") and not data["/proc/1/mem"].startswith("READ"))
    return ok, json.dumps(data)


def check_capabilities():
    """No capability, no_new_privs, not uid 0; setuid(0), mknod, mount and a bare mount namespace are refused."""
    rc, data, _, err, _ = inside('''
        import ctypes, json, os
        libc = ctypes.CDLL(None, use_errno=True)
        st = {l.split(":")[0]: l.split(":")[1].strip() for l in open("/proc/self/status") if ":" in l}
        out = {k: st[k] for k in ("CapEff", "CapPrm", "CapBnd", "CapAmb", "CapInh", "NoNewPrivs")}
        out["uid"] = os.getuid()
        try:
            os.setuid(0); out["setuid0"] = "OK"
        except OSError as e:
            out["setuid0"] = e.strerror
        def e(r):
            return "OK" if r == 0 else os.strerror(ctypes.get_errno())
        out["mknod"] = e(libc.mknod(b"/work/dev", 0o20666, os.makedev(1, 3)))
        out["mount_tmpfs"] = e(libc.mount(b"x", b"/work", b"tmpfs", 0, None))
        out["remount_root_rw"] = e(libc.mount(None, b"/", None, 32 | 4096, None))
        out["umount_usr"] = e(libc.umount2(b"/usr", 2))
        out["unshare_mnt_only"] = e(libc.unshare(0x00020000))
        out["sethostname"] = e(libc.sethostname(b"pwned", 5))
        out["uid_after"] = [os.getuid(), os.geteuid()]
        print("RESULT=" + json.dumps(out))
        ''', proc=True)
    _need(rc, data, err)
    ok = (all(int(data[k], 16) == 0 for k in ("CapEff", "CapPrm", "CapBnd", "CapAmb", "CapInh"))
          and data["NoNewPrivs"] == "1" and data["uid"] != 0 and data["uid_after"] == [data["uid"]] * 2
          and all(data[k] != "OK" for k in ("setuid0", "mknod", "mount_tmpfs", "remount_root_rw", "umount_usr",
                                           "unshare_mnt_only", "sethostname")))
    return ok, json.dumps(data)


def check_cpu_limit():
    """A busy loop is killed by RLIMIT_CPU (1 s of CPU) well inside the wall-clock deadline."""
    rc, _, _, err, wall = inside("while True: pass", limits=skill_limits(wall_s=8, cpu_s=1))
    return rc in (128 + signal.SIGKILL, 128 + signal.SIGXCPU) and wall < 5, f"exit {rc} after {wall:.2f} s"


def check_wall_clock():
    """A sleeping sandbox with detached grandchildren is killed at the wall-clock deadline, all of it."""
    r, w = os.pipe()
    os.set_inheritable(w, True)
    code = f'''
        import os, time
        for _ in range(3):
            if os.fork() == 0:
                os.setsid(); time.sleep(120)          # detached grandchildren, each holding the pipe
        os.write({w}, b"s")
        time.sleep(120)
        '''
    t0 = time.monotonic()
    try:
        proc = popen(skill_spec(code, limits=skill_limits(wall_s=1.5, nproc=None, pids=8), pass_fds=(w,)),
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    finally:
        os.close(w)
    try:
        started = os.read(r, 1) == b"s"
        try:
            rc = proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            rc = "none within 10 s (the engine was killed by this test)"
        took = time.monotonic() - t0
        gone = bool(select.select([r], [], [], 3)[0]) and os.read(r, 1) == b""    # EOF: no holder is alive
        return started and rc == 124 and took < 4 and gone, \
            f"exit {rc} after {took:.2f} s (limit 1.5 s); every process of the sandbox gone: {gone}"
    finally:
        os.close(r)
        proc.stderr.close()


HOG = '''
    import sys
    chunks = []
    try:
        for _ in range(%d):                         # bounded: 16 MiB pieces, written (so they are resident)
            chunks.append(b"x" * (16 << 20))
        print("ALLOCATED", flush=True)
    except MemoryError:
        print("MemoryError after %%d MiB" %% (16 * len(chunks)), flush=True)
    '''


def check_memory_cgroup():
    """400 MiB of resident memory under a 64 MiB cgroup limit (RLIMIT_AS out of the way): OOM-killed."""
    rc, _, out, err, wall = inside(HOG % 25, limits=skill_limits(mem_mb=64, as_mb=4096))
    return rc == 128 + signal.SIGKILL and "ALLOCATED" not in out, \
        f"exit {rc} after {wall:.2f} s; stdout {out.strip()!r}"


def check_memory_cgroup_tamper():
    """The command cannot lift its own memory limit: from a nested user + cgroup + mount namespace it mounts a
    cgroup2 of its own and tries to rewrite memory.max / escape to a sub-cgroup, then allocates 400 MiB."""
    rc, data, out, err, wall = inside('''
        import ctypes, json, os
        libc = ctypes.CDLL(None, use_errno=True)
        def e(r):
            return "OK" if r == 0 else os.strerror(ctypes.get_errno())
        out = {"unshare": e(libc.unshare(0x10000000 | 0x00020000 | 0x02000000))}
        os.mkdir("/tmp/cg")
        out["mount_cgroup2"] = e(libc.mount(b"none", b"/tmp/cg", b"cgroup2", 0, None))
        if out["mount_cgroup2"] == "OK":
            out["files"] = sorted(os.listdir("/tmp/cg"))
            for name, value in (("memory.max", "max"), ("memory.high", "max"), ("pids.max", "max"),
                                ("cgroup.subtree_control", "+memory")):
                try:
                    with open("/tmp/cg/" + name, "w") as f: f.write(value)
                    out[name] = "WROTE"
                except OSError as ex:
                    out[name] = ex.strerror
            try:
                os.mkdir("/tmp/cg/esc")
                with open("/tmp/cg/esc/cgroup.procs", "w") as f: f.write(str(os.getpid()))
                out["sub_cgroup"] = "MOVED"
            except OSError as ex:
                out["sub_cgroup"] = ex.strerror
        print("RESULT=" + json.dumps(out), flush=True)
        chunks = [b"x" * (16 << 20) for _ in range(25)]
        print("ALLOCATED", flush=True)
        ''', limits=skill_limits(mem_mb=64, as_mb=4096))
    lifted = [k for k in ("memory.max", "memory.high", "pids.max") if (data or {}).get(k) == "WROTE"]
    ok = rc == 128 + signal.SIGKILL and "ALLOCATED" not in out and not lifted
    return ok, f"exit {rc} after {wall:.2f} s; attempts: {json.dumps(data)}"


def check_memory_rlimit():
    """The same allocation under the skill default RLIMIT_AS (address space): MemoryError, no kill needed."""
    lim = skill_limits(mem_mb=1024)
    rc, _, out, err, _ = inside(HOG % 64, limits=lim)
    return rc == 0 and out.startswith("MemoryError"), f"RLIMIT_AS {lim.as_mb} MiB: exit {rc}, {out.strip()!r}"


def check_pids_cgroup():
    """A (bounded) fork bomb under pids.max = 16 with RLIMIT_NPROC out of the way: it never gets past the cap."""
    rc, data, _, err, _ = inside('''
        import json, os, signal, time
        made = []
        for _ in range(200):
            try:
                pid = os.fork()
            except OSError:
                break
            if pid == 0:
                time.sleep(20); os._exit(0)
            made.append(pid)
        print("RESULT=" + json.dumps(len(made)), flush=True)
        for pid in made:
            os.kill(pid, signal.SIGKILL)
        ''', limits=skill_limits(nproc=None, pids=16, wall_s=15))
    _need(rc, data, err)
    return data < 16, f"forked {data} of 200 children under pids.max=16"


def check_nproc_rlimit():
    """Skill default (RLIMIT_NPROC = 1): no fork, no thread, no subprocess at all."""
    rc, data, _, err, _ = inside('''
        import json, os, _thread
        out = {}
        try:
            pid = os.fork()
            if pid == 0:
                os._exit(0)
            out["fork"] = "FORKED"
        except OSError as e:
            out["fork"] = e.strerror
        try:
            _thread.start_new_thread(lambda: None, ()); out["thread"] = "STARTED"
        except (OSError, RuntimeError) as e:
            out["thread"] = str(e)
        print("RESULT=" + json.dumps(out))
        ''')
    _need(rc, data, err)
    return data["fork"] != "FORKED" and data["thread"] != "STARTED", json.dumps(data)


def check_fds():
    """No inherited descriptor besides stdin/stdout/stderr (in particular no directory of the host)."""
    rc, data, _, err, _ = inside('''
        import json, os, stat
        out = []
        for fd in range(0, 4096):
            try:
                st = os.fstat(fd)
            except OSError:
                continue
            out.append([fd, "dir" if stat.S_ISDIR(st.st_mode) else "other"])
        print("RESULT=" + json.dumps(out))
        ''')
    _need(rc, data, err)
    return all(fd in (0, 1, 2) and kind != "dir" for fd, kind in data), f"open descriptors inside: {data}"


def check_file_limits():
    """tmpfs size (16 MiB), RLIMIT_FSIZE (8 MiB) and RLIMIT_NOFILE (32) are enforced."""
    rc, data, _, err, _ = inside('''
        import json, os
        out = {}
        try:
            for i in range(8):                      # 4 MiB files: under the file-size limit, over the tmpfs
                with open("/tmp/big%d" % i, "wb") as f: f.write(b"x" * (4 << 20))
            out["tmpfs"] = "WROTE_32M"
        except OSError as e:
            out["tmpfs"] = e.strerror
        try:
            with open("/work/big", "wb") as f:
                for _ in range(12): f.write(b"x" * (1 << 20))
            out["fsize"] = "WROTE_12M"
        except OSError as e:
            out["fsize"] = e.strerror
        fds = []
        try:
            for _ in range(200): fds.append(os.open("/dev/null", os.O_RDONLY))
            out["nofile"] = "OPENED_200"
        except OSError as e:
            out["nofile"] = e.strerror
        print("RESULT=" + json.dumps(out))
        ''', limits=skill_limits(as_mb=1024))
    _need(rc, data, err)
    ok = data == {"tmpfs": "No space left on device", "fsize": "File too large", "nofile": "Too many open files"}
    return ok, json.dumps(data)


def check_die_with_parent():
    """SIGKILL of the process that started a sandbox (no cleanup code runs) takes the whole sandbox down."""
    r, w = os.pipe()
    os.set_inheritable(w, True)
    src = str(Path(__file__).resolve().parents[2])
    driver = textwrap.dedent(f'''
        import sys, time
        sys.path.insert(0, {src!r})
        from swm2.sandbox.selftest import skill_spec, skill_limits
        from swm2.sandbox.runner import popen
        popen(skill_spec("import os, time; os.write({w}, b's'); time.sleep(120)",
                         limits=skill_limits(wall_s=120), pass_fds=({w},)))
        time.sleep(120)
        ''')
    parent = subprocess.Popen([sys.executable, "-c", driver], pass_fds=(w,), stdin=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    os.close(w)
    try:
        if not select.select([r], [], [], 20)[0] or os.read(r, 1) != b"s":
            parent.kill()
            return False, f"the sandbox did not start: {parent.communicate()[1].decode()[-300:]}"
        parent.kill()
        parent.wait()
        t0 = time.monotonic()
        gone = bool(select.select([r], [], [], 5)[0]) and os.read(r, 1) == b""
        return gone, f"sandbox gone {time.monotonic() - t0:.2f} s after its starter was SIGKILLed: {gone}"
    finally:
        parent.kill()
        parent.stderr.close()
        os.close(r)


CHECKS = [("namespaces", check_namespaces), ("network", check_network), ("root-readonly", check_root_readonly),
          ("private-tmp", check_private_tmp), ("host-files", check_host_files),
          ("container-sockets", check_container_sockets), ("environment", check_environment),
          ("capabilities", check_capabilities), ("descriptors", check_fds), ("cpu-limit", check_cpu_limit),
          ("wall-clock", check_wall_clock), ("memory-cgroup", check_memory_cgroup),
          ("memory-cgroup-tamper", check_memory_cgroup_tamper), ("memory-rlimit", check_memory_rlimit),
          ("pids-cgroup", check_pids_cgroup), ("nproc-rlimit", check_nproc_rlimit),
          ("file-limits", check_file_limits), ("die-with-parent", check_die_with_parent)]


def selftest(only: list[str] | None = None) -> dict:
    """{"available": bool, "reason": str, "info": {...}, "results": [{"property", "ok", "detail"}], "missing": [...]}"""
    reason = unavailable_reason()
    info = {"platform": sys.platform, "machine": os.uname().machine, "kernel": os.uname().release,
            "uid": os.getuid()}
    if reason:
        return {"available": False, "reason": reason, "info": info, "results": [],
                "missing": [name for name, _ in CHECKS]}
    from .nsbox import privileged
    state = probe()
    info.update(mode="privileged" if privileged() else "unprivileged",
                cgroup={"direct": "the caller's cgroup layout (privileged, or a delegated swm2-* leaf)",
                        "scope": "a transient delegated systemd scope per sandbox"}.get(state["cgroup"], "?"))
    results = []
    for name, fn in CHECKS:
        if only and name not in only:
            continue
        try:
            ok, detail = fn()
        except SandboxUnavailable as exc:
            ok, detail = False, f"sandbox unavailable: {exc}"
        except Exception as exc:                                    # noqa: BLE001 - a check that crashed did not pass
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        results.append({"property": name, "ok": bool(ok), "detail": detail, "what": (fn.__doc__ or "").strip()})
    return {"available": True, "reason": "", "info": info, "results": results,
            "missing": [r["property"] for r in results if not r["ok"]]}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    as_json = "--json" in argv
    only = [a for a in argv if not a.startswith("--")] or None
    out = selftest(only)
    if as_json:
        print(json.dumps(out, indent=1))
    else:
        print(f"swm2.sandbox selftest: {json.dumps(out['info'])}")
        if not out["available"]:
            print(f"UNAVAILABLE: {out['reason']}")
        for r in out["results"]:
            print(f"{'PASS' if r['ok'] else 'FAIL'}  {r['property']:<22} {r['detail']}")
        if out["available"]:
            print("MISSING: " + ", ".join(out["missing"]) if out["missing"] else
                  f"OK: {len(out['results'])} properties verified by attempted violation")
    if not out["available"]:
        return 2
    return 1 if out["missing"] else 0


if __name__ == "__main__":
    sys.exit(main())
