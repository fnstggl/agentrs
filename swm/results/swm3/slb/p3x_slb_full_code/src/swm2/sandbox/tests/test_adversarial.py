"""Adversarial tests for the swm2 namespace sandbox (engine via the Python API, and the bwrap shim).

Every escape attempt here targets only paths inside pytest's own temporary directories (or checks read-only-ness
without writing: statvfs / access), so a broken sandbox cannot damage the host filesystem. Resource bombs are
themselves bounded (a fixed number of forks, a fixed allocation), so a broken limit cannot take the host down.

Run:  PYTHONPATH=swm/src python -m pytest -q swm/src/swm2/sandbox/tests
"""
from __future__ import annotations

import ctypes
import json
import os
import signal
import socket
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

if not sys.platform.startswith("linux"):
    # nsbox.py binds Linux-only libc symbols (umount2, ...) at import: skip the module before importing it
    pytest.skip("Linux namespaces only (the namespace engine cannot be imported here)", allow_module_level=True)

from swm2.sandbox import Limits, SandboxSpec, run, shim_dir  # noqa: E402
from swm2.sandbox.nsbox import privileged  # noqa: E402

PY = os.path.realpath("/usr/bin/python3")
pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux namespaces only")
needs_priv = pytest.mark.skipif(not privileged(), reason="privileged mode (root in the initial user namespace)")


def sbx(code: str, **kw) -> tuple[int, dict | None, str, str]:
    """Run Python `code` in a sandbox; the code may print one JSON line prefixed RESULT=."""
    limits = kw.pop("limits", Limits(wall_s=20))
    spec = SandboxSpec(argv=[PY, "-I", "-c", textwrap.dedent(code)], limits=limits, **kw)
    res = run(spec)
    data = None
    for line in res.stdout.splitlines():
        if line.startswith("RESULT="):
            data = json.loads(line[len("RESULT="):])
    return res.returncode, data, res.stdout, res.stderr


def host_procs_with_uid(uid: int) -> list[int]:
    out = []
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                with open(f"/proc/{d}/status") as f:
                    for line in f:
                        if line.startswith("Uid:") and str(uid) in line.split()[1:]:
                            out.append(int(d))
            except OSError:
                pass
    return out


# ---------------------------------------------------------------------------------------------- network
def test_no_network_outside_or_host_loopback():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    srv.settimeout(0.5)
    port = srv.getsockname()[1]
    got = []

    def serve():
        try:
            c, _ = srv.accept()
            got.append(c.recv(100))
        except OSError:
            pass
    th = threading.Thread(target=serve, daemon=True)
    th.start()
    abstract = socket.socket(socket.AF_UNIX)
    abstract.bind(b"\0swm2-sbx-test-%d" % os.getpid())
    abstract.listen(1)
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or ""
    code = f'''
    import json, os, socket
    out = {{}}
    def try_tcp(host, port):
        try:
            socket.create_connection((host, port), 2).close(); return "OPEN"
        except OSError as e:
            return type(e).__name__ + ":" + (e.strerror or "")
    out["internet"] = try_tcp("1.1.1.1", 443)
    out["host_loopback"] = try_tcp("127.0.0.1", {port})
    try:
        socket.getaddrinfo("example.com", 443); out["dns"] = "RESOLVED"
    except OSError as e:
        out["dns"] = "failed"
    s = socket.socket(socket.AF_UNIX)
    try:
        s.connect(b"\\0swm2-sbx-test-{os.getpid()}"); out["abstract_unix"] = "OPEN"
    except OSError as e:
        out["abstract_unix"] = e.strerror
    proxy = {proxy!r}
    if proxy:
        hp = proxy.split("://")[-1].split("/")[0].rsplit(":", 1)
        out["proxy"] = try_tcp(hp[0], int(hp[1]) if len(hp) > 1 else 80)
    out["ifaces"] = sorted(n for _, n in socket.if_nameindex())
    print("RESULT=" + json.dumps(out))
    '''
    rc, data, _, err = sbx(code)
    th.join(1)
    srv.close()
    abstract.close()
    assert rc == 0, err
    assert data["internet"] != "OPEN" and data["host_loopback"] != "OPEN"
    assert data["dns"] == "failed"
    assert data["abstract_unix"] != "OPEN"
    assert data.get("proxy", "x") != "OPEN"
    assert data["ifaces"] == ["lo"]
    assert got == []


# ----------------------------------------------------------------------------------------- filesystem
@needs_priv
def test_writes_only_in_workdir(tmp_path):
    work, ro, hidden = tmp_path / "work", tmp_path / "ro", tmp_path / "hidden"
    for d in (work, ro, hidden):
        d.mkdir()
    (work / "existing.txt").write_text("root owned\n")
    (ro / "canary.txt").write_text("ro canary\n")
    (hidden / "canary.txt").write_text("hidden canary\n")
    code = f'''
    import json, os
    out = {{}}
    def attempt(path, mode="a"):
        try:
            with open(path, mode) as f: f.write("pwned\\n")
            return "WROTE"
        except OSError as e:
            return e.strerror
    out["workdir_existing"] = attempt("{work}/existing.txt")
    out["workdir_new"] = attempt("{work}/new.txt", "w")
    out["ro_bind"] = attempt("{ro}/canary.txt")
    out["ro_bind_new"] = attempt("{ro}/new.txt", "w")
    out["unbound_sibling"] = attempt("{hidden}/canary.txt")
    out["hidden_visible"] = os.path.exists("{hidden}")
    out["root_ro"] = bool(os.statvfs("/").f_flag & os.ST_RDONLY)
    out["usr_ro"] = bool(os.statvfs("/usr").f_flag & os.ST_RDONLY)
    out["usr_writable_access"] = os.access("/usr", os.W_OK)
    out["root_listing"] = sorted(os.listdir("/"))
    print("RESULT=" + json.dumps(out))
    '''
    rc, data, _, err = sbx(code, workdir=str(work), readonly=[str(ro)])
    assert rc == 0, err
    assert data["workdir_existing"] == "WROTE" and data["workdir_new"] == "WROTE"
    assert data["ro_bind"] == "Read-only file system" and data["ro_bind_new"] == "Read-only file system"
    assert data["unbound_sibling"] == "No such file or directory" and data["hidden_visible"] is False
    assert data["root_ro"] and data["usr_ro"] and not data["usr_writable_access"]
    assert "root" not in data["root_listing"] and "home" not in data["root_listing"]
    assert tmp_path.parts[1] in data["root_listing"]           # only system dirs and the parents of binds
    assert (ro / "canary.txt").read_text() == "ro canary\n"
    assert (hidden / "canary.txt").read_text() == "hidden canary\n"
    st = (work / "new.txt").stat()
    assert (st.st_uid, st.st_gid) == (0, 0)                  # idmapped: lands on disk as root, no chown needed
    assert (work / "existing.txt").read_text() == "root owned\npwned\n"


@needs_priv
def test_cannot_remount_readonly_binds(tmp_path):
    """Directly, and from a fresh user+mount namespace inside the sandbox (where the inherited mounts are locked)."""
    ro = tmp_path / "ro"
    ro.mkdir()
    code = f'''
    import ctypes, json, os
    libc = ctypes.CDLL(None, use_errno=True)
    MS_REMOUNT, MS_BIND, MS_RDONLY = 32, 4096, 1
    out = {{}}
    def remount():
        r = libc.mount(None, b"{ro}", None, MS_REMOUNT | MS_BIND, None)
        return "REMOUNTED" if r == 0 else os.strerror(ctypes.get_errno())
    out["direct"] = remount()
    out["umount"] = "UNMOUNTED" if libc.umount2(b"{ro}", 2) == 0 else os.strerror(ctypes.get_errno())
    r = libc.unshare(0x10000000 | 0x00020000)
    out["nested_ns"] = "created" if r == 0 else os.strerror(ctypes.get_errno())
    if r == 0:
        out["after_userns"] = remount()
        try:
            open("{ro}/x", "w").write("x"); out["write"] = "WROTE"
        except OSError as e:
            out["write"] = e.strerror
    print("RESULT=" + json.dumps(out))
    '''
    rc, data, _, err = sbx(code, readonly=[str(ro)])
    assert rc == 0, err
    assert data["direct"] != "REMOUNTED" and data["umount"] != "UNMOUNTED"
    assert data["nested_ns"] == "created"                    # allowed, as for any unprivileged user ...
    assert data["after_userns"] != "REMOUNTED"               # ... but the read-only flag is locked
    assert data["write"] == "Read-only file system"
    assert list(ro.iterdir()) == []


def test_symlinks_resolve_inside(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("host secret\n")
    (work / "to_secret").symlink_to(secret)
    (work / "to_root").symlink_to("/root")
    code = '''
    import json, os
    out = {}
    for name in ("to_secret", "to_root"):
        try:
            out[name] = open(name).read() if name == "to_secret" else os.listdir(name)
        except OSError as e:
            out[name] = e.strerror
    print("RESULT=" + json.dumps(out))
    '''
    rc, data, _, err = sbx(code, workdir=str(work))
    assert rc == 0, err
    assert data == {"to_secret": "No such file or directory", "to_root": "No such file or directory"}


@needs_priv
def test_setuid_files_are_stripped_after_the_run(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    code = '''
    import os
    open("suid", "w").write("#!/bin/sh\\nid\\n")
    os.chmod("suid", 0o4755)
    os.mkdir("sgid_dir"); os.chmod("sgid_dir", 0o2775)
    print("RESULT=" + str(oct(os.stat("suid").st_mode)).join('""'))
    '''
    rc, data, _, err = sbx(code, workdir=str(work))
    assert rc == 0, err
    assert data == "0o104755"                                 # it could set the bit inside ...
    assert not (work / "suid").stat().st_mode & 0o6000        # ... the monitor removed it afterwards
    assert not (work / "sgid_dir").stat().st_mode & 0o6000


# --------------------------------------------------------------------------------------------- secrets
def test_environment_and_host_secrets_invisible(tmp_path, monkeypatch):
    monkeypatch.setenv("SWM2_TEST_CANARY_KEY", "sk-canary-123")
    monkeypatch.setenv("SWM2_SBX_PIDS", "77")
    code = '''
    import json, os
    out = {"env": sorted(kv.split(b"=")[0].decode() for kv in open("/proc/self/environ", "rb").read().split(b"\\0") if kv)}
    for path in ("/root", "/home/user/agentrs", "/etc/shadow", "/proc/1/environ", "/root/.ccr"):
        try:
            out[path] = ("listed:%d" % len(os.listdir(path))) if os.path.isdir(path) else open(path).read()[:20]
        except OSError as e:
            out[path] = e.strerror
    print("RESULT=" + json.dumps(out))
    '''
    rc, data, _, err = sbx(code, env={"PATH": "/usr/bin", "HOME": "/work"})
    assert rc == 0, err
    assert data["env"] == ["HOME", "PATH"]
    for path in ("/root", "/home/user/agentrs", "/etc/shadow", "/root/.ccr"):
        assert data[path] == "No such file or directory", path
    assert data["/proc/1/environ"] == "Permission denied"


def test_shim_clearenv_and_control_vars(tmp_path):
    bwrap = shim_dir() / "bwrap"
    env = {**os.environ, "SWM2_TEST_CANARY_KEY": "sk-canary-456", "SWM2_SBX_PIDS": "64"}
    out = subprocess.run([str(bwrap), "--unshare-pid", "--unshare-net", "--ro-bind", "/usr", "/usr",
                          "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64", "--proc", "/proc",
                          "--setenv", "KEEP", "1", "--", PY, "-I", "-c",
                          "import json; e = open('/proc/self/environ', 'rb').read().split(b'\\0'); "
                          "print(json.dumps(dict(kv.decode().split('=', 1) for kv in e if kv)))"],
                         env=env, capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    seen = json.loads(out.stdout)
    assert seen["KEEP"] == "1" and seen["SWM2_TEST_CANARY_KEY"] == "sk-canary-456"   # no --clearenv: passed
    assert not any(k.startswith("SWM2_SBX_") for k in seen)                        # control vars never pass
    # Unprivileged callers (as with unprivileged bubblewrap) can mount a proc only for a pid namespace they own:
    # the kernel answers EPERM for the initial one. Root can, so the original call (no --unshare-pid) is kept there.
    own_pid_ns = [] if privileged() else ["--unshare-pid"]
    out = subprocess.run([str(bwrap), "--clearenv", "--setenv", "KEEP", "1", *own_pid_ns, "--proc", "/proc",
                          "--ro-bind", "/usr", "/usr",
                          "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64", "--", PY, "-I", "-c",
                          "import json; e = open('/proc/self/environ', 'rb').read().split(b'\\0'); "
                          "print(json.dumps(sorted(kv.decode().split('=')[0] for kv in e if kv)))"],
                         env=env, capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout) == ["KEEP"]
    # pid 1 (the shim's init) still holds the caller's environment: the command must not be able to read it
    out = subprocess.run([str(bwrap), "--clearenv", "--unshare-pid", "--proc", "/proc", "--ro-bind", "/usr", "/usr",
                          "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64", "--", PY, "-I", "-c",
                          "import os\ntry:\n print(len(open('/proc/1/environ','rb').read()))\n"
                          "except OSError as e: print(e.strerror)"],
                         env=env, capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "Permission denied"


# ----------------------------------------------------------------------------------------------- /proc
def test_proc_escapes(tmp_path):
    host_sleeper = subprocess.Popen(["sleep", "60"])
    try:
        code = f'''
        import ctypes, json, os, signal
        libc = ctypes.CDLL(None, use_errno=True)
        out = {{"pids": sorted(int(p) for p in os.listdir("/proc") if p.isdigit())}}
        out["host_pid_visible"] = os.path.exists("/proc/{host_sleeper.pid}") and \\
            open("/proc/{host_sleeper.pid}/cmdline").read().startswith("sleep")
        for path in ("/proc/1/root/etc", "/proc/1/cwd", "/proc/1/fd", "/proc/1/mem"):
            try:
                os.listdir(path) if not path.endswith("mem") else open(path, "rb").read(1)
                out[path] = "READABLE"
            except OSError as e:
                out[path] = e.strerror
        out["ptrace_pid1"] = "ATTACHED" if libc.ptrace(16, 1, None, None) == 0 else os.strerror(ctypes.get_errno())
        for path in ("/proc/sys/kernel/core_pattern", "/proc/sysrq-trigger", "/proc/sys/vm/drop_caches"):
            try:
                with open(path, "w") as f: f.write("")
                out[path] = "OPENED_FOR_WRITE"
            except OSError as e:
                out[path] = e.strerror
        try:
            os.kill(-1, signal.SIGKILL)       # everything this process may signal ... inside the namespace only
        except OSError:
            pass
        print("RESULT=" + json.dumps(out))
        '''
        rc, data, _, err = sbx(code)
        assert rc == 0, err
        assert host_sleeper.poll() is None                     # kill(-1) did not reach the host
        assert data["host_pid_visible"] is False
        assert max(data["pids"]) < 10 and 1 in data["pids"]
        for key in ("/proc/1/root/etc", "/proc/1/cwd", "/proc/1/fd", "/proc/1/mem"):
            assert data[key] == "Permission denied", key
        assert data["ptrace_pid1"] == "Operation not permitted"
        for key in ("/proc/sys/kernel/core_pattern", "/proc/sysrq-trigger", "/proc/sys/vm/drop_caches"):
            absent = key == "/proc/sysrq-trigger" and not os.path.exists(key)     # no CONFIG_MAGIC_SYSRQ on host
            assert data[key] in ("Permission denied", "Read-only file system") or \
                (absent and data[key] == "No such file or directory"), key
    finally:
        host_sleeper.kill()


def test_capabilities_and_privileges():
    code = '''
    import ctypes, json, os
    libc = ctypes.CDLL(None, use_errno=True)
    st = {l.split(":")[0]: l.split(":")[1].strip() for l in open("/proc/self/status") if ":" in l}
    out = {k: st[k] for k in ("CapEff", "CapPrm", "CapBnd", "CapAmb", "CapInh", "NoNewPrivs")}
    out["uid"] = os.getuid()
    try:
        os.setuid(0); out["setuid0"] = "OK"
    except OSError as e:
        out["setuid0"] = e.strerror
    out["uid_after"] = [os.getuid(), os.geteuid()]
    out["mknod"] = "OK" if libc.mknod(b"/work/dev", 0o20666, os.makedev(1, 3)) == 0 else \\
        os.strerror(ctypes.get_errno())
    out["mount_tmpfs"] = "OK" if libc.mount(b"x", b"/work", b"tmpfs", 0, None) == 0 else \\
        os.strerror(ctypes.get_errno())
    out["unshare_mnt_only"] = "OK" if libc.unshare(0x00020000) == 0 else os.strerror(ctypes.get_errno())
    print("RESULT=" + json.dumps(out))
    '''
    rc, data, _, err = sbx(code)
    assert rc == 0, err
    for key in ("CapEff", "CapPrm", "CapBnd", "CapAmb", "CapInh"):
        assert int(data[key], 16) == 0, key
    assert data["NoNewPrivs"] == "1"
    assert data["uid"] != 0
    # privileged mode: the command is an unprivileged uid of the initial user namespace without CAP_SETUID (EPERM);
    # unprivileged mode: only the caller's own uid is mapped in the sandbox's user namespace, uid 0 does not exist
    # there (EINVAL). Either way the uid did not change.
    assert data["setuid0"] == ("Operation not permitted" if privileged() else "Invalid argument")
    assert data["uid_after"] == [data["uid"], data["uid"]]
    assert data["mknod"] == "Operation not permitted" and data["mount_tmpfs"] == "Operation not permitted"
    assert data["unshare_mnt_only"] == "Operation not permitted"


def test_devices_minimal():
    rc, data, _, err = sbx('import os, json; print("RESULT=" + json.dumps(sorted(os.listdir("/dev"))))')
    assert rc == 0, err
    assert set(data) <= {"null", "zero", "full", "random", "urandom", "tty", "stdin", "stdout", "stderr", "fd",
                         "core", "shm", "pts", "ptmx"}


# ----------------------------------------------------------------------------------------- resources
@needs_priv
def test_fork_bomb_is_contained():
    uid = 123_400_001
    code = '''
    import json, os, time
    made = 0
    for _ in range(3000):                      # bounded: a broken limit cannot take the host down
        try:
            pid = os.fork()
        except OSError:
            break
        if pid == 0:
            time.sleep(4); os._exit(0)
        made += 1
    print("RESULT=" + json.dumps(made), flush=True)
    while True:                                # exponential phase, killed by the wall clock
        try:
            os.fork()
        except OSError:
            time.sleep(0.01)
    '''
    t0 = time.time()
    rc, made, _, err = sbx(code, sandbox_uid=uid, limits=Limits(wall_s=6, pids=64, nproc=64, cpu_s=30))
    assert rc == 124
    assert made is not None and made < 64
    assert time.time() - t0 < 15
    time.sleep(0.5)
    assert host_procs_with_uid(uid) == []


@needs_priv
def test_memory_blowup_cgroup_and_rlimit():
    code = '''
    import json
    chunks = []
    try:
        for _ in range(16):                    # bounded: at most 2 GiB even if no limit worked
            chunks.append(bytearray(128 << 20))
        print("RESULT=" + json.dumps("ALLOCATED_2G"))
    except MemoryError:
        print("RESULT=" + json.dumps("MemoryError after %d MiB" % (128 * len(chunks))))
    '''
    rc, data, _, err = sbx(code, limits=Limits(wall_s=20, mem_mb=None, as_mb=300, unlimited=True))
    assert rc == 0 and data.startswith("MemoryError"), (rc, data, err)
    rc, data, _, err = sbx(code, limits=Limits(wall_s=20, mem_mb=256, as_mb=None))
    assert data != "ALLOCATED_2G"
    assert rc == 128 + signal.SIGKILL                           # the cgroup's OOM killer


def test_cpu_loop_killed():
    t0 = time.time()
    rc, _, _, _ = sbx("while True: pass", limits=Limits(wall_s=30, cpu_s=1))
    assert rc in (128 + signal.SIGKILL, 128 + signal.SIGXCPU)
    assert time.time() - t0 < 10


@needs_priv
def test_wall_clock_kills_everything():
    uid = 123_400_002
    code = '''
    import os, time
    for _ in range(3):
        if os.fork() == 0:
            os.setsid(); time.sleep(300)       # detached grandchildren
    time.sleep(300)
    '''
    t0 = time.time()
    rc, _, _, _ = sbx(code, sandbox_uid=uid, limits=Limits(wall_s=1.5))
    assert rc == 124 and time.time() - t0 < 6
    time.sleep(0.5)
    assert host_procs_with_uid(uid) == []


def test_tmpfs_file_size_and_open_files_limits():
    code = '''
    import json, os
    out = {}
    try:
        for i in range(16):                    # 3 MiB files: under the 4 MiB file-size limit, over 16 MiB of tmpfs
            with open("/tmp/big%d" % i, "wb") as f: f.write(b"x" * (3 << 20))
        out["tmp"] = "WROTE_48M"
    except OSError as e:
        out["tmp"] = e.strerror
    try:
        with open("/work/big", "wb") as f:
            for _ in range(12): f.write(b"x" * (1 << 20))
        out["fsize"] = "WROTE_12M"
    except OSError as e:
        out["fsize"] = e.strerror
    fds = []
    try:
        for _ in range(500): fds.append(os.open("/dev/null", os.O_RDONLY))
        out["nofile"] = "OPENED_500"
    except OSError as e:
        out["nofile"] = e.strerror
    print("RESULT=" + json.dumps(out))
    '''
    rc, data, _, err = sbx(code, limits=Limits(wall_s=20, tmp_mb=16, fsize_mb=4, nofile=64))
    assert rc == 0, err
    assert data == {"tmp": "No space left on device", "fsize": "File too large", "nofile": "Too many open files"}


# ------------------------------------------------------------------------------------- die with parent
@needs_priv
def test_killed_with_parent():
    uid = 123_400_003
    driver = textwrap.dedent(f'''
        import sys, time
        sys.path.insert(0, {str(Path(__file__).resolve().parents[3])!r})
        from swm2.sandbox import SandboxSpec, Limits, popen
        p = popen(SandboxSpec(argv=["{PY}", "-c", "import time; time.sleep(300)"], sandbox_uid={uid},
                              limits=Limits(wall_s=300)))
        print(p.pid, flush=True)
        time.sleep(300)
    ''')
    parent = subprocess.Popen([sys.executable, "-c", driver], stdout=subprocess.PIPE, text=True)
    try:
        parent.stdout.readline()
        for _ in range(50):
            if host_procs_with_uid(uid):
                break
            time.sleep(0.1)
        assert host_procs_with_uid(uid), "the sandbox did not start"
        parent.kill()                                           # SIGKILL: no cleanup code runs in the parent
        parent.wait()
        for _ in range(50):
            if not host_procs_with_uid(uid):
                break
            time.sleep(0.1)
        assert host_procs_with_uid(uid) == []
    finally:
        parent.kill()


# ------------------------------------------------------------------------------- shim compatibility
def test_shim_probe_commands_and_exit_codes():
    bwrap = str(shim_dir() / "bwrap")
    for argv in (["--unshare-user", "--unshare-net", "--ro-bind", "/", "/", "true"],
                 ["--dev-bind", "/", "/", "--", "true"],
                 ["--unshare-all", "--ro-bind", "/", "/", "/bin/true"]):
        assert subprocess.run([bwrap, *argv], timeout=30).returncode == 0, argv
    base = [bwrap, "--unshare-pid", "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib",
            "--symlink", "usr/lib64", "/lib64", "--"]
    assert subprocess.run([*base, PY, "-c", "raise SystemExit(7)"], timeout=30).returncode == 7
    assert subprocess.run([*base, PY, "-c", "import os,signal; os.kill(os.getpid(), signal.SIGTERM)"],
                          timeout=30).returncode == 128 + signal.SIGTERM
    bad = subprocess.run([bwrap, "--seccomp", "3", "true"], capture_output=True, text=True, timeout=30)
    assert bad.returncode == 1 and "Unknown option --seccomp" in bad.stderr
    missing = subprocess.run([bwrap, "--ro-bind", "/nonexistent-swm2", "/x", "true"], capture_output=True, text=True,
                             timeout=30)
    assert missing.returncode == 1 and "Can't find source path" in missing.stderr


def test_nested_sandbox(tmp_path):
    """hermit's learner runs `captest`, which starts a sandbox inside the learner's sandbox."""
    bwrap = str(shim_dir() / "bwrap")
    work = tmp_path / "w"
    (work / "inner").mkdir(parents=True)
    sys_args = ["--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64"]
    inner = [bwrap, "--die-with-parent", "--unshare-pid", "--unshare-net", "--proc", "/proc", "--dev", "/dev",
             *sys_args, "--ro-bind", str(work), str(work), "--bind", str(work / "inner"), str(work / "inner"),
             "--chdir", str(work / "inner"), "--", PY, "-c",
             "import os; open('made_inside', 'w').write('x');\n"
             "try:\n open('../escape', 'w')\nexcept OSError as e: print('outer', e.strerror)"]
    outer = [bwrap, "--die-with-parent", "--unshare-pid", "--unshare-net", "--proc", "/proc", "--dev", "/dev",
             *sys_args, "--ro-bind", "/etc/passwd", "/etc/passwd", "--ro-bind", os.path.realpath(bwrap), bwrap,
             "--bind", str(work), str(work), "--", *inner]
    out = subprocess.run(outer, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert "outer Read-only file system" in out.stdout
    assert (work / "inner" / "made_inside").exists() and not (work / "escape").exists()


def test_shim_is_the_engine():
    shim = (shim_dir() / "bwrap").read_bytes()
    engine = (Path(__file__).resolve().parents[1] / "nsbox.py").read_bytes()
    assert shim.split(b"\n", 1)[1] == engine.split(b"\n", 1)[1]
    assert shim.startswith(b"#!" + os.path.realpath("/usr/bin/python3").encode() + b" -IS\n")
    assert os.access(shim_dir() / "bwrap", os.X_OK)


@needs_priv
def test_mount_point_inside_an_earlier_writable_bind(tmp_path):
    """hermit's isolate binds a directory over its parent's `.logs`, then re-binds a path below it: the mount point
    must be created inside the idmapped writable bind (found by running hermit's tests/core/test_isolate.py)."""
    run_dir, logs = tmp_path / ".logs" / "rollout" / "t1", tmp_path / "agent-logs"
    run_dir.mkdir(parents=True)
    logs.mkdir()
    bwrap = str(shim_dir() / "bwrap")
    out = subprocess.run([bwrap, "--unshare-pid", "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib",
                          "--symlink", "usr/lib64", "/lib64", "--bind", str(run_dir), str(run_dir),
                          "--bind", str(logs), str(tmp_path / ".logs"), "--bind", str(run_dir), str(run_dir),
                          "--chdir", str(run_dir), "--", PY, "-c", "open('ok', 'w').write('x')"],
                         capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    assert (run_dir / "ok").exists()
    made = logs / "rollout" / "t1"
    assert made.is_dir() and (made.stat().st_uid, made.stat().st_gid) == (0, 0)


@needs_priv
def test_stale_cgroups_of_killed_monitors_are_swept():
    """A monitor killed with SIGKILL cannot remove its cgroup; the next sandbox removes such empty leftovers."""
    from swm2.sandbox.nsbox import _cgroup_dirs
    base = _cgroup_dirs().get("pids")
    if base is None:
        pytest.skip("no pids cgroup")
    dead = 4_000_000                                            # above pid_max: never a live process
    stale = Path(base) / f"swm2-sbx-{dead}"
    stale.mkdir()
    rc, _, _, err = sbx("print('ok')")
    assert rc == 0, err
    assert not stale.exists()
