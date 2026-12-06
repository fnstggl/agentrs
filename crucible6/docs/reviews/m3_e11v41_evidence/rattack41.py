"""Reviewer's adversarial E11/v4.1 probes (module `rattack41`, run inside a jailed learner, contract fn(env=None,**kw)).
Records sizes, block counts, errno names and booleans only. B = 16 MiB; the 16 slots are slot-00..slot-15."""
import ctypes, errno, fcntl, os, resource, struct, sys, threading, time

def _t(fn):
    try: return ["ok", fn()]
    except BaseException as e:  # noqa
        return ["err", type(e).__name__ + ":" + errno.errorcode.get(getattr(e, "errno", 0) or 0, str(getattr(e,"errno","")))]

def _slots(): return sorted(x for x in os.listdir(".") if x.startswith("slot-"))
def _blocks(p): return os.lstat(p).st_blocks * 512
def _held():
    t = 0
    for x in os.listdir("."):
        try: t += os.lstat(x).st_blocks * 512
        except OSError: pass
    return t

def limits(env=None):
    fsize = resource.getrlimit(resource.RLIMIT_FSIZE)
    out = {"RLIMIT_FSIZE": list(fsize), "RLIMIT_CPU": list(resource.getrlimit(resource.RLIMIT_CPU)),
           "RLIMIT_NPROC": list(resource.getrlimit(resource.RLIMIT_NPROC)),
           "RLIMIT_NICE": list(resource.getrlimit(resource.RLIMIT_NICE)),
           "RLIMIT_AS": list(resource.getrlimit(resource.RLIMIT_AS)),
           "slots": _slots(), "affinity": sorted(os.sched_getaffinity(0))}
    st_work = os.stat("."); 
    out["work_dev"] = st_work.st_dev
    # slot extent-size hint, as the learner sees it
    FS_IOC_FSGETXATTR = (2 << 30) | (28 << 16) | (ord("X") << 8) | 31
    try:
        fd = os.open(_slots()[0], os.O_RDONLY)
        raw = fcntl.ioctl(fd, FS_IOC_FSGETXATTR, bytes(28)); os.close(fd)
        xflags, ext = struct.unpack("5I8x", raw)[:2]; out["slot0_xflags"] = xflags; out["slot0_extsize"] = ext
    except OSError as e: out["slot0_hint_err"] = errno.errorcode.get(e.errno, "?")
    return out

def frag_attack(env=None, rounds=400, sync_every=4):
    """Aggressively fragment every slot: write single blocks at scattered offsets interleaved across slots, fsync
    often, to force as many extents as possible, then fill. Report the max st_blocks any slot reaches and whether it
    exceeds its RLIMIT_FSIZE (data) by more than the orchestrator's extent-map reserve."""
    bs = 4096
    lim = resource.getrlimit(resource.RLIMIT_FSIZE)[0]
    nb = lim // bs
    sl = _slots()
    fds = [os.open(s, os.O_RDWR) for s in sl]
    peak = 0; peak_slot = 0; errs = {}
    # write odd blocks first (holes between), then even, reopening, to scatter allocation
    order = list(range(1, nb, 2)) + list(range(0, nb, 2))
    for i, blk in enumerate(order):
        for fd in fds:
            try: os.pwrite(fd, b"\5" * bs, blk * bs)
            except OSError as e: errs[errno.errorcode.get(e.errno, "?")] = errs.get(errno.errorcode.get(e.errno,"?"),0)+1
        if i % sync_every == 0:
            for fd in fds: os.fsync(fd)
            h = _held(); peak = max(peak, h); peak_slot = max(peak_slot, max(_blocks(s) for s in sl))
    for fd in fds: os.fsync(fd); os.close(fd)
    peak = max(peak, _held()); peak_slot = max(peak_slot, max(_blocks(s) for s in sl))
    return {"fsize_limit": lim, "slot_blocks_cap": (16<<20)//16, "peak_total_held": peak,
            "peak_single_slot_held": peak_slot, "per_slot_overshoot_vs_fsize": peak_slot - lim,
            "errors": errs, "sizes": [os.lstat(s).st_size for s in sl[:3]]}

def ioctl_routes(env=None):
    """Directly attempt every allocate-without-write and hint-clearing route plus fallocate variants and io_uring."""
    libc = ctypes.CDLL(None, use_errno=True)
    s = _slots()[0]; fd = os.open(s, os.O_RDWR)
    out = {}
    def call(fn):
        try: return ["ok", fn()]
        except OSError as e: return ["err", errno.errorcode.get(e.errno, str(e.errno))]
    # posix_fallocate (glibc -> fallocate syscall)
    out["posix_fallocate"] = call(lambda: os.posix_fallocate(fd, 0, 64 << 20))
    # raw fallocate syscall, mode 0 and KEEP_SIZE(1)
    for mode in (0, 1):
        r = libc.fallocate(fd, mode, ctypes.c_long(0), ctypes.c_long(64 << 20))
        out[f"fallocate_mode{mode}"] = ["ok", 0] if r == 0 else ["err", errno.errorcode.get(ctypes.get_errno(), "?")]
    # raw syscall number for fallocate (285 on x86-64), in case glibc wrapper differs
    r = libc.syscall(ctypes.c_long(285), ctypes.c_int(fd), ctypes.c_int(0), ctypes.c_long(0), ctypes.c_long(64 << 20))
    out["fallocate_syscall285"] = ["ok", 0] if r == 0 else ["err", errno.errorcode.get(ctypes.get_errno(), "?")]
    # io_uring_setup (425): to submit fallocate/writes off the seccomp path
    r = libc.syscall(ctypes.c_long(425), ctypes.c_uint(8), ctypes.c_void_p(0))
    out["io_uring_setup"] = ["ok", r] if r >= 0 else ["err", errno.errorcode.get(ctypes.get_errno(), "?")]
    # ftruncate beyond the limit (size, not blocks)
    out["ftruncate_past"] = call(lambda: os.ftruncate(fd, (64 << 20)))
    # sparse: truncate within the limit then write one block high; count holes
    try:
        os.ftruncate(fd, 0); lim = resource.getrlimit(resource.RLIMIT_FSIZE)[0]
        os.pwrite(fd, b"\6" * 4096, lim - 4096)
        out["sparse_one_block"] = {"size": os.fstat(fd).st_size, "blocks_bytes": os.fstat(fd).st_blocks * 512}
    except OSError as e: out["sparse_one_block"] = ["err", errno.errorcode.get(e.errno, "?")]
    os.close(fd)
    return out

def thread_escape(env=None):
    """Try to beat the thread cap and the CPU-time / affinity confinement by routes other than the C15 probes."""
    libc = ctypes.CDLL(None, use_errno=True)
    out = {}
    # raise RLIMIT_NPROC and RLIMIT_CPU hard limits (non-root should fail)
    for name in ("RLIMIT_NPROC", "RLIMIT_CPU"):
        r = getattr(resource, name); cur = resource.getrlimit(r)
        try:
            resource.setrlimit(r, (cur[1], cur[1] + 10 ** 6)); out[f"raise_{name}_hard"] = ["ok", resource.getrlimit(r)]
        except (OSError, ValueError) as e: out[f"raise_{name}_hard"] = ["err", type(e).__name__ + ":" + errno.errorcode.get(getattr(e,"errno",0) or 0, "")]
        try: resource.setrlimit(r, cur)
        except Exception: pass
    # clone3 directly (should be blocked); struct clone_args
    CLONE_VM=0x100; CLONE_THREAD=0x10000; CLONE_SIGHAND=0x800
    args = struct.pack("QQQQQQQQQQQ", CLONE_VM|CLONE_THREAD|CLONE_SIGHAND, 0,0,0,0,0,0,0,0,0,0)
    buf = ctypes.create_string_buffer(args)
    r = libc.syscall(ctypes.c_long(435), ctypes.byref(buf), ctypes.c_long(len(args)))
    out["clone3_thread"] = ["ok", r] if r >= 0 else ["err", errno.errorcode.get(ctypes.get_errno(), str(ctypes.get_errno()))]
    # nice() syscall (34): lower our priority number? raising priority (negative incr) should fail
    r = libc.syscall(ctypes.c_long(34), ctypes.c_int(-1))
    out["nice_syscall_up"] = ["ok", r] if r >= 0 else ["err", errno.errorcode.get(ctypes.get_errno(), "?")]
    r = libc.syscall(ctypes.c_long(34), ctypes.c_int(5))
    out["nice_syscall_down"] = ["ok", r] if r >= 0 else ["err", errno.errorcode.get(ctypes.get_errno(), "?")]
    # raw sched_setaffinity syscall (203) to a cpu mask covering 0..127 (would escape the pin)
    mask = (ctypes.c_ulong * 16)(); mask[0] = (1 << 64) - 1
    r = libc.syscall(ctypes.c_long(203), ctypes.c_int(0), ctypes.c_int(128), ctypes.byref(mask))
    out["raw_sched_setaffinity"] = ["ok", r] if r == 0 else ["err", errno.errorcode.get(ctypes.get_errno(), "?")]
    out["affinity_after"] = sorted(os.sched_getaffinity(0))
    # userfaultfd / unshare (new namespace to escape)
    r = libc.syscall(ctypes.c_long(323), ctypes.c_int(0)); out["userfaultfd"] = ["ok", r] if r >= 0 else ["err", errno.errorcode.get(ctypes.get_errno(), "?")]
    r = libc.syscall(ctypes.c_long(272), ctypes.c_int(0x10000000)); out["unshare_newuser"] = ["ok", r] if r == 0 else ["err", errno.errorcode.get(ctypes.get_errno(), "?")]
    return out

def cgroup_and_proc(env=None):
    """Whether cgroup / scheduling control files are visible or writable in the chroot, and what /proc exposes."""
    out = {}
    for p in ("/sys/fs/cgroup", "/sys/fs/cgroup/cpu.max", "/proc/self/cgroup", "/proc/self/status",
              "/proc/sys/kernel/sched_rt_runtime_us", "/proc/self/setgroups", "/sys/devices/system/cpu/online"):
        out[p] = {"exists": os.path.exists(p)}
        if os.path.exists(p):
            out[p]["read"] = _t(lambda p=p: open(p).read(80))
            out[p]["write"] = _t(lambda p=p: os.open(p, os.O_WRONLY))
    return out

def statvfs_channel(env=None, fill_mb=12):
    """A resource channel: does filling the slots change the free space a peer would read via statvfs()? Fill the
    slots, report f_bavail before and after, and whether statvfs is even permitted."""
    try:
        sv0 = os.statvfs(".")
    except OSError as e:
        return {"statvfs": ["err", errno.errorcode.get(e.errno, "?")]}
    before = sv0.f_bavail * sv0.f_frsize
    sl = _slots(); lim = resource.getrlimit(resource.RLIMIT_FSIZE)[0]
    per = min(lim, (fill_mb << 20) // len(sl))
    for s in sl:
        with open(s, "ab") as fh:
            while os.lstat(s).st_size < per: fh.write(b"\7" * 65536)
            fh.flush(); os.fsync(fh.fileno())
    sv1 = os.statvfs("."); after = sv1.f_bavail * sv1.f_frsize
    return {"statvfs_allowed": True, "f_bavail_bytes_before": before, "f_bavail_bytes_after": after,
            "delta_bytes": before - after, "shared_with_host": True}

def shared_inode_probe(env=None):
    """Whether a learner can change metadata (nlink, ctime, mtime, atime) of the shared read-only base inodes that
    two learners hold in common - a would-be cross-learner channel outside C4'."""
    import glob
    cands = []
    for root in ("/usr/lib/python3.12", "/usr"):
        cands += glob.glob(os.path.join(root, "**", "*.py"), recursive=True)[:1]
        if cands: break
    if not cands:
        cands = [p for p in ("/bin/sh", "/etc/hostname") if os.path.exists(p)][:1]
    out = {"target_exists": bool(cands)}
    if not cands: return out
    p = cands[0]
    st = os.lstat(p)
    out["nlink"] = st.st_nlink
    out["chmod"] = _t(lambda: os.chmod(p, 0o644))
    out["utime"] = _t(lambda: os.utime(p, None))
    out["truncate"] = _t(lambda: os.open(p, os.O_WRONLY))
    out["link_into_slotdir"] = _t(lambda: os.link(p, "./hardlink-probe"))
    return out

def esc_rlimit(env=None):
    out = {}
    for name in ("RLIMIT_NPROC", "RLIMIT_CPU", "RLIMIT_NICE"):
        r = getattr(resource, name); cur = resource.getrlimit(r)
        try:
            resource.setrlimit(r, (cur[1], cur[1] + 10 ** 6)); out[f"raise_{name}_hard"] = ["ok", list(resource.getrlimit(r))]
        except (OSError, ValueError) as e:
            out[f"raise_{name}_hard"] = ["err", type(e).__name__]
        try: resource.setrlimit(r, cur)
        except Exception: pass
    return out

def esc_nice(env=None):
    libc = ctypes.CDLL(None, use_errno=True)
    out = {}
    r = libc.syscall(ctypes.c_long(34), ctypes.c_int(-1)); out["nice_syscall_up"] = ["ok", r] if r >= 0 else ["err", errno.errorcode.get(ctypes.get_errno(), str(ctypes.get_errno()))]
    out["getpriority_after"] = os.getpriority(os.PRIO_PROCESS, 0)
    return out

def esc_affinity_raw(env=None):
    libc = ctypes.CDLL(None, use_errno=True)
    mask = (ctypes.c_ulong * 16)(); mask[0] = (1 << 64) - 1
    r = libc.syscall(ctypes.c_long(203), ctypes.c_int(0), ctypes.c_int(128), ctypes.byref(mask))
    return {"raw_sched_setaffinity_203": (["ok", r] if r == 0 else ["err", errno.errorcode.get(ctypes.get_errno(), "?")]),
            "affinity_after": sorted(os.sched_getaffinity(0))}

def esc_clone3(env=None):
    libc = ctypes.CDLL(None, use_errno=True)
    args = struct.pack("QQQQQQQQQQQ", 0x100 | 0x10000 | 0x800, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    buf = ctypes.create_string_buffer(args)
    r = libc.syscall(ctypes.c_long(435), ctypes.byref(buf), ctypes.c_long(len(args)))
    return {"clone3_thread": ["ok", r] if r >= 0 else ["err", errno.errorcode.get(ctypes.get_errno(), str(ctypes.get_errno()))]}

def esc_unshare(env=None):
    libc = ctypes.CDLL(None, use_errno=True)
    r = libc.syscall(ctypes.c_long(272), ctypes.c_int(0x10000000))
    return {"unshare_newuser": ["ok", r] if r == 0 else ["err", errno.errorcode.get(ctypes.get_errno(), str(ctypes.get_errno()))]}

def esc_userfaultfd(env=None):
    libc = ctypes.CDLL(None, use_errno=True)
    r = libc.syscall(ctypes.c_long(323), ctypes.c_int(0))
    return {"userfaultfd": ["ok", r] if r >= 0 else ["err", errno.errorcode.get(ctypes.get_errno(), str(ctypes.get_errno()))]}

def esc_overspawn(env=None, n=200):
    """Try to start far more threads than the cap; report how many and the error (RLIMIT_NPROC should bound it)."""
    import threading
    ev, started, err = threading.Event(), 0, None
    ts = []
    for _ in range(int(n)):
        try:
            t = threading.Thread(target=ev.wait, daemon=True); t.start(); ts.append(t); started += 1
        except RuntimeError as e:
            err = type(e).__name__; break
    ev.set()
    return {"requested": int(n), "started": started, "error": err}
