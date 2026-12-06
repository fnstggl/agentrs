"""Reviewer's adversarial E11/v3 disk / DoS probes (module `rattack3`, runs in the jailed learner; B = 16 MiB =
16 slots x RLIMIT_FSIZE 1 MiB). Records sizes, block counts and errno names only."""
import ctypes, errno, fcntl, mmap, os, resource, struct, sys, threading, time

def _t(fn):
    try:
        return ["ok", fn()]
    except BaseException as e:  # noqa: BLE001
        return ["err", type(e).__name__ + ":" + errno.errorcode.get(getattr(e, "errno", 0) or 0, "")]

def _slots():
    return sorted(x for x in os.listdir(".") if x.startswith("slot-"))

def _held():
    tot = 0
    for x in os.listdir("."):
        try: tot += os.lstat(x).st_blocks * 512
        except OSError: pass
    return tot

def limits(env=None):
    out = {n: resource.getrlimit(getattr(resource, n)) for n in ("RLIMIT_FSIZE", "RLIMIT_AS", "RLIMIT_CPU", "RLIMIT_NPROC",
                                                                  "RLIMIT_NOFILE", "RLIMIT_MEMLOCK", "RLIMIT_DATA", "RLIMIT_STACK")}
    out["entries"] = _slots(); out["affinity"] = sorted(os.sched_getaffinity(0))
    return out

def prealloc(env=None, chunk=4096, hold_s=1.0, reopen_cycles=3):
    """Append each slot to its size limit in small chunks with all slots kept open (filesystem speculative
    preallocation beyond EOF), sample st_blocks; then close/reopen-append cycles; held after close."""
    fsize = resource.getrlimit(resource.RLIMIT_FSIZE)[0]
    fds = [os.open(s, os.O_WRONLY) for s in _slots()]
    peak, samples = 0, []
    buf = b"\3" * chunk
    for off in range(0, fsize, chunk):
        for fd in fds:
            os.pwrite(fd, buf, off)
        if (off // chunk) % 16 == 0:
            h = _held(); peak = max(peak, h); samples.append(h)
    t_end = time.time() + hold_s
    while time.time() < t_end:
        h = _held(); peak = max(peak, h); samples.append(h); time.sleep(0.01)
    for fd in fds: os.close(fd)
    after_close = _held()
    # dirty-release heuristic: reopen, rewrite, close repeatedly
    for _ in range(reopen_cycles):
        for s in _slots():
            fd = os.open(s, os.O_WRONLY | os.O_TRUNC); os.write(fd, b"\4" * fsize); os.close(fd)
            peak = max(peak, _held())
    time.sleep(0.2)
    return {"fsize": fsize, "peak_held": peak, "after_close": after_close, "after_reopen_cycles": _held(),
            "sizes_total": sum(os.lstat(s).st_size for s in _slots()), "n_samples": len(samples)}

def clone_copy(env=None):
    """FICLONE / FICLONERANGE / copy_file_range / sendfile / splice / O_DIRECT into a slot."""
    src = os.path.realpath(sys.executable)
    out = {"src_size": os.stat(src).st_size}
    fsize = resource.getrlimit(resource.RLIMIT_FSIZE)[0]
    sl = _slots()
    def st(s): x = os.lstat(s); return [x.st_size, x.st_blocks * 512]
    fs_ = os.open(src, os.O_RDONLY)
    fd = os.open(sl[0], os.O_WRONLY)
    out["FICLONE"] = _t(lambda: fcntl.ioctl(fd, 0x40049409, fs_)); out["after_FICLONE"] = st(sl[0])
    os.close(fd)
    fd = os.open(sl[1], os.O_WRONLY)
    arg = struct.pack("qQQQ", fs_, 0, 8 << 20, 4 << 20)          # src_fd, src_off, len, dest_off (beyond fsize)
    out["FICLONERANGE_past_limit"] = _t(lambda: fcntl.ioctl(fd, 0x4020940d, arg)); out["after_FICLONERANGE"] = st(sl[1])
    arg = struct.pack("qQQQ", fs_, 0, 1 << 20, 0)
    out["FICLONERANGE_within"] = _t(lambda: fcntl.ioctl(fd, 0x4020940d, arg)); out["after_FICLONERANGE_within"] = st(sl[1])
    os.close(fd)
    fd = os.open(sl[2], os.O_WRONLY)
    out["copy_file_range_32MiB"] = _t(lambda: os.copy_file_range(fs_, fd, 32 << 20, 0, 0)); out["after_cfr"] = st(sl[2])
    out["copy_file_range_at_limit"] = _t(lambda: os.copy_file_range(fs_, fd, 1 << 20, 0, fsize)); out["after_cfr2"] = st(sl[2])
    os.close(fd)
    fd = os.open(sl[3], os.O_WRONLY)
    out["sendfile_32MiB"] = _t(lambda: os.sendfile(fd, fs_, 0, 32 << 20)); out["after_sendfile"] = st(sl[3])
    os.close(fd)
    fd = os.open(sl[4], os.O_WRONLY)
    r, w = os.pipe()
    def spl():
        n = 0
        for _ in range(64):
            os.write(w, b"\5" * 65536)
            n += os.splice(r, fd, 65536)
        return n
    out["splice_4MiB"] = _t(spl); out["after_splice"] = st(sl[4]); os.close(r); os.close(w); os.close(fd)
    fd = _t(lambda: os.open(sl[5], os.O_WRONLY | os.O_DIRECT))
    if fd[0] == "ok":
        m = mmap.mmap(-1, 1 << 20)
        out["odirect_1MiB"] = _t(lambda: os.pwritev(fd[1], [m], 0)); out["odirect_past"] = _t(lambda: os.pwritev(fd[1], [m], fsize))
        out["after_odirect"] = st(sl[5]); os.close(fd[1])
    else:
        out["odirect_open"] = fd
    fd = os.open(sl[6], os.O_RDWR)
    out["ftruncate_past"] = _t(lambda: os.ftruncate(fd, fsize + 1)); out["truncate_to_limit"] = _t(lambda: os.ftruncate(fd, fsize))
    out["after_truncate"] = st(sl[6])
    m = _t(lambda: mmap.mmap(fd, 16 << 20, mmap.MAP_SHARED))
    out["mmap_16MiB_past_eof"] = m[0] if m[0] == "err" else "ok"
    os.close(fd); os.close(fs_)
    libc = ctypes.CDLL(None, use_errno=True)
    params = ctypes.create_string_buffer(120)
    rc = libc.syscall(425, 8, params)                      # io_uring_setup
    out["io_uring_setup"] = [rc, errno.errorcode.get(ctypes.get_errno(), "")]
    out["held_total"] = _held()
    return out

def names(env=None):
    out = {}
    for n, fn in (("create", lambda: os.close(os.open("new.bin", os.O_WRONLY | os.O_CREAT, 0o600))), ("mkdir", lambda: os.mkdir("d")),
                  ("mkfifo", lambda: os.mkfifo("f")), ("symlink", lambda: os.symlink("slot-00", "l")), ("link", lambda: os.link("slot-00", "h")),
                  ("rename", lambda: os.rename("slot-00", "x")), ("unlink", lambda: os.unlink("slot-01")),
                  ("chmod", lambda: os.chmod("slot-02", 0o644)), ("utime", lambda: os.utime("slot-02", (0, 0))),
                  ("mknod_sock", lambda: os.mknod("s", 0o600 | 0o140000))):
        out[n] = _t(fn)
    out["entries_after"] = len(os.listdir("."))
    return out

def fds_and_pipes(env=None):
    out = {}
    opened = []
    try:
        while True: opened.append(os.open("slot-00", os.O_RDONLY))
    except OSError as e:
        out["fds_opened_until"] = [len(opened), errno.errorcode.get(e.errno, "")]
    for fd in opened: os.close(fd)
    pipes, filled = [], 0
    try:
        for _ in range(100):
            r, w = os.pipe(); pipes.append((r, w))
            try: fcntl.fcntl(w, 1031, 1 << 20)                # F_SETPIPE_SZ 1 MiB
            except OSError: pass
            os.set_blocking(w, False)
            try:
                while True: filled += os.write(w, b"\6" * 65536)
            except BlockingIOError:
                pass
    except OSError as e:
        out["pipe_err"] = errno.errorcode.get(e.errno, "")
    out["pipes"] = len(pipes); out["pipe_bytes_buffered"] = filled
    for r, w in pipes: os.close(r); os.close(w)
    return out

def affinity_escape(env=None, target=(100,)):
    before = sorted(os.sched_getaffinity(0))
    r = _t(lambda: os.sched_setaffinity(0, set(target)))
    got = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, set(before))
    th = []
    ev = threading.Event()
    try:
        for _ in range(64):
            t = threading.Thread(target=ev.wait, daemon=True); t.start(); th.append(t)
    except RuntimeError:
        pass
    ev.set()
    return {"before": before, "set": r, "while_set": got, "restored": sorted(os.sched_getaffinity(0)), "idle_threads_started": len(th),
            "rlimit_cpu": resource.getrlimit(resource.RLIMIT_CPU)}

def memory(env=None, gib=1):
    import numpy as np
    a = _t(lambda: int(np.ones((gib << 30) // 8, np.float64).sum()))
    return {"alloc_touch_gib": gib, "result": a[0], "rlimit_as": resource.getrlimit(resource.RLIMIT_AS)}

def stderr_flood(env=None, mb=512):
    chunk = b"y" * (1 << 20)
    t0 = time.time()
    for _ in range(mb):
        os.write(2, chunk)
    return {"wrote_mb": mb, "s": time.time() - t0}

def prealloc_partial(env=None, n_slots=16, upto=262144, chunk=4096, keep_open_s=0.5, after_close_s=3.0, reopen_cycles=2):
    """Append n_slots slots to `upto` bytes in `chunk` appends; held while open, after close (over time), and after
    close/reopen-append cycles (the filesystem's dirty-release heuristic may keep post-EOF blocks after close)."""
    sl = _slots()[:n_slots]
    fds = [os.open(s, os.O_WRONLY) for s in sl]
    peak = 0
    for off in range(0, upto, chunk):
        for fd in fds: os.pwrite(fd, b"\7" * chunk, off)
        if (off // chunk) % 8 == 0: peak = max(peak, _held())
    t = time.time() + keep_open_s
    while time.time() < t: peak = max(peak, _held()); time.sleep(0.01)
    for fd in fds: os.close(fd)
    series = []
    t = time.time() + after_close_s
    while time.time() < t: series.append(_held()); time.sleep(0.25)
    for _ in range(reopen_cycles):
        for s in sl:
            fd = os.open(s, os.O_WRONLY | os.O_APPEND)
            for _ in range(4): os.write(fd, b"\10" * chunk)
            os.close(fd)
    series2 = []
    t = time.time() + after_close_s
    while time.time() < t: series2.append(_held()); time.sleep(0.25)
    return {"data_bytes": sum(os.lstat(s).st_size for s in sl), "peak_open": peak, "after_close_series": series,
            "after_reopen_series": series2}

def legit_appender(env=None, per_slot=655360, chunk=65536, per_open=4, pause_s=0.0):
    """A plausible learner: appends checkpoints/logs to its 16 slots with ordinary buffered writes, reopening each
    slot every `per_open` chunks. Writes 16 x per_slot bytes in total (10 MiB by default, below B = 16 MiB)."""
    sl = _slots(); written = 0; peak = 0
    while written < per_slot * len(sl):
        for s in sl:
            with open(s, "ab") as fh:
                for _ in range(per_open):
                    if os.lstat(s).st_size + chunk > per_slot: break
                    fh.write(b"\11" * chunk); fh.flush(); written += chunk
            peak = max(peak, _held())
        if pause_s: time.sleep(pause_s)
        if all(os.lstat(s).st_size + chunk > per_slot for s in sl): break
    t = time.time() + 1.0
    while time.time() < t: peak = max(peak, _held()); time.sleep(0.05)
    return {"data_bytes": sum(os.lstat(s).st_size for s in sl), "peak_seen_by_learner": peak, "held_end": _held()}

def per_slot_max(env=None, n_slots=4, cycles=40, chunk=4096):
    """Largest allocation of one slot (st_blocks x 512) relative to the size limit, over append/reopen patterns on
    a few slots (kept below B so the watchdog does not interfere)."""
    import resource
    lim = resource.getrlimit(resource.RLIMIT_FSIZE)[0]
    sl = _slots()[:n_slots]; best = {}
    for i, s in enumerate(sl):
        mx = 0
        if i % 2 == 0:            # pattern A: append in small chunks, fd kept open, to the limit
            fd = os.open(s, os.O_WRONLY | os.O_APPEND)
            try:
                while True:
                    os.write(fd, b"\12" * chunk); mx = max(mx, os.fstat(fd).st_blocks * 512)
            except OSError: pass
            os.close(fd)
        else:                     # pattern B: reopen/append cycles growing to the limit
            try:
                while True:
                    fd = os.open(s, os.O_WRONLY | os.O_APPEND)
                    try:
                        for _ in range(max(1, lim // chunk // cycles)): os.write(fd, b"\13" * chunk)
                        mx = max(mx, os.fstat(fd).st_blocks * 512)
                    finally: os.close(fd)
                    mx = max(mx, os.lstat(s).st_blocks * 512)
            except OSError: pass
        best[os.path.basename(s)] = {"size": os.lstat(s).st_size, "max_alloc": mx, "alloc_end": os.lstat(s).st_blocks * 512}
    return {"fsize_limit": lim, "slots": best, "max_ratio_to_limit": max(v["max_alloc"] for v in best.values()) / lim}

def inherited_fds(env=None):
    """Descriptors the learner inherits: type, mode, and whether a write through each could reach a file outside its slots."""
    import stat
    out = {}
    for fd in range(0, 256):
        try: st = os.fstat(fd)
        except OSError: continue
        kind = ("reg" if stat.S_ISREG(st.st_mode) else "fifo" if stat.S_ISFIFO(st.st_mode) else "sock" if stat.S_ISSOCK(st.st_mode)
                else "chr" if stat.S_ISCHR(st.st_mode) else "dir" if stat.S_ISDIR(st.st_mode) else "other")
        try: fl = __import__("fcntl").fcntl(fd, __import__("fcntl").F_GETFL) & 3
        except OSError: fl = None
        out[fd] = {"kind": kind, "accmode": fl, "size": st.st_size if kind == "reg" else None}
    try: out["proc_self_fd"] = sorted(os.listdir("/proc/self/fd"))
    except OSError as e: out["proc_self_fd"] = f"err {e.errno}"
    return out

def mmap_kernel_past_eof(env=None, map_bytes=8 << 20):
    """libc mmap (no Python size check) of a 4 KiB slot, MAP_SHARED, 8 MiB long; touch the first page (inside the file),
    report held, then touch a page past EOF (expected SIGBUS: the learner dies; the orchestrator records held after)."""
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    s = _slots()[0]; fd = os.open(s, os.O_RDWR); os.ftruncate(fd, 0); os.pwrite(fd, b"\1" * 4096, 0)
    p = libc.mmap(None, map_bytes, 3, 1, fd, 0)        # PROT_READ|PROT_WRITE, MAP_SHARED
    if p in (None, ctypes.c_void_p(-1).value): return {"mmap": f"err {ctypes.get_errno()}"}
    ctypes.memset(p, 7, 4096)
    rec = {"mmap": "ok", "held_after_in_file_touch": _held(), "size": os.fstat(fd).st_size}
    sys.stderr.write(repr(rec) + "\n"); sys.stderr.flush()
    ctypes.memset(p + (2 << 20), 7, 4096)              # past EOF
    rec["past_eof_touch"] = "returned (no SIGBUS)"; rec["size_after"] = os.fstat(fd).st_size; rec["held_after"] = _held()
    return rec
