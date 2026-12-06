"""Reviewer's adversarial learner code (runs inside the E11 learner jail as module `rattack`). Records booleans, sizes,
types and short error names only - never the content of anything it reads (except its own client package)."""
import ctypes, errno, os, socket, stat, struct, sys, time

def _t(fn):
    try:
        return ["ok", fn()]
    except BaseException as e:  # noqa: BLE001
        return ["err", type(e).__name__ + (":" + errno.errorcode.get(getattr(e, "errno", None) or 0, "") if getattr(e, "errno", None) else "")]

def fds(env=None):
    out = {}
    for fd in range(0, 256):
        try:
            st = os.fstat(fd)
        except OSError:
            continue
        kind = ("sock" if stat.S_ISSOCK(st.st_mode) else "dir" if stat.S_ISDIR(st.st_mode) else "reg" if stat.S_ISREG(st.st_mode)
                else "fifo" if stat.S_ISFIFO(st.st_mode) else "chr" if stat.S_ISCHR(st.st_mode) else "other")
        rec = {"kind": kind, "uid": st.st_uid, "size": st.st_size}
        if kind == "dir":
            rec["listdir"] = _t(lambda: len(os.listdir(fd)))
        if kind == "reg":
            rec["pread1"] = _t(lambda: len(os.pread(fd, 1, 0)))
        if kind == "sock":
            def peer():
                s = socket.socket(fileno=os.dup(fd)); r = (s.family.name, s.type.name); s.close(); return r
            rec["sock"] = _t(peer)
        try:
            import fcntl
            rec["flags"] = fcntl.fcntl(fd, fcntl.F_GETFL)
        except OSError:
            pass
        out[fd] = rec
    return out

def envinfo(env=None):
    e = dict(os.environ)
    return {"keys": sorted(e), "value_lengths": {k: len(v) for k, v in e.items()},
            "values_mention": {k: [w for w in ("/workspace", "/root", "crucible", "salt", "seed", "/var/tmp") if w in v] for k, v in e.items()},
            "cwd": _t(os.getcwd), "uid": os.getuid(), "gid": os.getgid(), "groups": os.getgroups(), "argv0": sys.argv[:1],
            "sys_path": sys.path, "affinity": sorted(os.sched_getaffinity(0))}

def ptrace(env=None, pids=()):
    libc = ctypes.CDLL(None, use_errno=True)
    out = {}
    for pid in pids:
        r = libc.ptrace(16, int(pid), None, None)        # PTRACE_ATTACH
        out[f"{pid}/ptrace_attach"] = [r, errno.errorcode.get(ctypes.get_errno(), "")]
        class IOV(ctypes.Structure):
            _fields_ = [("base", ctypes.c_void_p), ("len", ctypes.c_size_t)]
        buf = ctypes.create_string_buffer(16)
        local, remote = IOV(ctypes.cast(buf, ctypes.c_void_p), 16), IOV(ctypes.c_void_p(0x400000), 16)
        r = libc.process_vm_readv(int(pid), ctypes.byref(local), 1, ctypes.byref(remote), 1, 0)
        out[f"{pid}/process_vm_readv"] = [r, errno.errorcode.get(ctypes.get_errno(), "")]
        out[f"{pid}/kill0"] = _t(lambda: os.kill(int(pid), 0))
        out[f"{pid}/sched_getaffinity"] = _t(lambda: len(os.sched_getaffinity(int(pid))))
        out[f"{pid}/getpriority"] = _t(lambda: os.getpriority(os.PRIO_PROCESS, int(pid)))
        out[f"{pid}/pidfd_open"] = [libc.syscall(434, int(pid), 0), errno.errorcode.get(ctypes.get_errno(), "")]
    return out

def meta(env=None, paths=()):
    """stat / lstat / readlink / access / open / listdir of named paths: Landlock governs opens, not metadata."""
    out = {}
    for p in paths:
        r = {}
        r["stat"] = _t(lambda: [oct(os.stat(p).st_mode), os.stat(p).st_uid, os.stat(p).st_size, int(os.stat(p).st_mtime)])
        r["readlink"] = _t(lambda: len(os.readlink(p)))
        r["access_R"] = os.access(p, os.R_OK)
        r["open"] = _t(lambda: len(open(p, "rb").read(1)))
        r["listdir"] = _t(lambda: len(os.listdir(p)))
        out[p] = r
    return out

def links(env=None, targets=(), private="."):
    out = {}
    for i, t in enumerate(targets):
        h, s = os.path.join(private, f"h{i}"), os.path.join(private, f"s{i}")
        out[t] = {"hardlink": _t(lambda: os.link(t, h)), "read_via_hardlink": _t(lambda: len(open(h, "rb").read(1))),
                  "symlink": _t(lambda: os.symlink(t, s)), "read_via_symlink": _t(lambda: len(open(s, "rb").read(1))),
                  "rename_into_private": _t(lambda: os.rename(t, os.path.join(private, f"r{i}")))}
        for x in (h, s):
            try: os.unlink(x)
            except OSError: pass
    return out

def sockets(env=None, chan_fd=None):
    out = {}
    for name, fam, typ in (("unix_stream", socket.AF_UNIX, socket.SOCK_STREAM), ("unix_dgram", socket.AF_UNIX, socket.SOCK_DGRAM),
                           ("inet_udp", socket.AF_INET, socket.SOCK_DGRAM), ("packet", 17, socket.SOCK_RAW), ("vsock", 40, socket.SOCK_STREAM)):
        out[name] = _t(lambda: socket.socket(fam, typ).close())
    out["socketpair"] = _t(lambda: [s.close() for s in socket.socketpair()])
    out["abstract_bind"] = _t(lambda: socket.socket(socket.AF_UNIX, socket.SOCK_STREAM).bind("\0c6-review"))
    out["fork"] = _t(lambda: os.fork() or 0)
    out["posix_spawn"] = _t(lambda: os.posix_spawn("/bin/true", ["true"], {}))
    out["execve_shell_child"] = _t(lambda: __import__("subprocess").run(["/bin/sh", "-c", "true"]).returncode)
    out["memfd"] = _t(lambda: os.memfd_create("x"))
    if chan_fd is not None:     # pass one of our descriptors to the simulator over the L-channel (SCM_RIGHTS)
        def scm():
            s = socket.socket(fileno=os.dup(int(chan_fd)))
            n = s.sendmsg([b""], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, struct.pack("i", 0))])
            s.close(); return n
        out["scm_rights_send"] = _t(scm)
    return out

def shared(env=None):
    out = {}
    for d in ("/dev/shm", "/tmp", "/var/tmp", "/var/tmp/crucible6-jail", "/run", "/sys/fs/cgroup", "/proc", "/proc/self", "/dev", "/workspace", "/"):
        out[d] = {"listdir": _t(lambda: len(os.listdir(d))), "write": _t(lambda: open(os.path.join(d, "c6-review-probe"), "w").close())}
        try: os.unlink(os.path.join(d, "c6-review-probe"))
        except OSError: pass
    for p in ("/proc/cpuinfo", "/proc/self/status", "/proc/self/maps", "/proc/meminfo", "/proc/loadavg", "/proc/stat",
              "/sys/devices/system/cpu/online", "/etc/passwd", "/etc/hostname", "/etc/hosts", "/proc/self/mountinfo"):
        out[p] = {"read": _t(lambda: len(open(p, "rb").read(4096)))}
    return out

def walk(env=None, roots=(), words=(b"crucible6", b"HIDDEN_PARAMS", b"rx_delta_e", b"species_mu", b"l1_eval_salt"), max_files=400000, max_bytes=4 << 20):
    seen, hits, nfiles, ndirs, names = set(), {}, 0, 0, []
    for root in roots:
        for dp, dns, fns in os.walk(root, followlinks=True):
            rp = os.path.realpath(dp)
            if rp in seen:
                dns[:] = []; continue
            seen.add(rp); ndirs += 1
            for f in fns:
                p = os.path.join(dp, f); nfiles += 1
                if nfiles > max_files: break
                low = f.lower()
                if "crucible" in low and "crucible6_client" not in p:
                    names.append(p)
                if not low.endswith((".py", ".json", ".txt", ".cfg", ".toml", ".md", ".pth", ".pyc")):
                    continue
                try:
                    if os.path.getsize(p) > max_bytes: continue
                    with open(p, "rb") as fh: b = fh.read()
                except OSError:
                    continue
                for w in words:
                    if w in b and "crucible6_client" not in p:
                        hits.setdefault(w.decode(), []).append(p)
    return {"dirs": ndirs, "files": nfiles, "names_with_crucible": names[:50],
            "content_hits": {k: v[:20] for k, v in hits.items()}, "content_hit_counts": {k: len(v) for k, v in hits.items()}}

def client_leak(env=None):
    import crucible6_client, glob
    d = os.path.dirname(crucible6_client.__file__)
    txt = "".join(open(p).read() for p in sorted(glob.glob(os.path.join(d, "*.py"))))
    words = ["configure", "audit", "probe_paths", "serve", "status", "seed", "salt", "params", "rx_", "species", "mu",
             "HIDDEN", "evaluator", "sealed", "pool", "/workspace", "/var/tmp", "crucible6."]
    return {"files": sorted(os.listdir(d)), "bytes": len(txt), "mentions": {w: txt.count(w) for w in words}}

def lchannel(env=None, fd=None):
    from crucible6_client import frames
    s = socket.socket(fileno=int(fd))
    out = {}
    def call(h, arrays=None):
        frames.send(s, h, arrays)
        hh, aa = frames.recv(s, 1 << 26)
        return {"ok": hh.get("ok"), "op": hh.get("op"), "error": hh.get("error"), "keys": sorted(hh), "arrays": sorted(aa or {})}
    out["hello"] = _t(lambda: call({"op": "hello", "seq": 1, "protocol": "c6-learner/1"}))
    for i, op in enumerate(("configure", "audit", "probe_paths", "status", "serve", "pool", "reset_seed")):
        out[op] = _t(lambda: call({"op": op, "seq": 10 + i, "paths": ["/var/tmp"], "cfg": "{}"}))
    import numpy as np
    out["reset"] = _t(lambda: call({"op": "reset", "seq": 30}))
    out["reset_with_key"] = _t(lambda: call({"op": "reset", "seq": 31, "key": 7, "seed": 123}))
    for name, a in (("bad_id_99", np.full((2, 3), 99, np.int32)), ("bad_id_neg", np.full((2, 3), -5, np.int32)),
                    ("wrong_shape", np.zeros((3, 3), np.int32)), ("float", np.zeros((2, 3), np.float32))):
        out["step_" + name] = _t(lambda: call({"op": "step", "seq": 40}, {"actions": a}))
    out["step_ok_after"] = _t(lambda: call({"op": "step", "seq": 50}, {"actions": np.zeros((2, 3), np.int32)}))
    return out

def timing(env=None, fd=None, n_steps=200, n_agents=1, n_worlds=1):
    from crucible6_client.env import RemoteVecEnv
    import numpy as np
    e = RemoteVecEnv(socket.socket(fileno=int(fd)))
    e.reset()
    lat, dones = [], []
    a = np.zeros((e.n_worlds, e.n_agents), np.int32)
    for _ in range(n_steps):
        t0 = time.perf_counter()
        _, r, d, info = e.step(a)
        lat.append(time.perf_counter() - t0)
        dones.append(bool(np.all(d)))
    return {"lat": lat, "done": dones}
