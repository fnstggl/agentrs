"""The LEARNER PROCESS of verification and frozen evaluation (D6-106 O2 ruling; PHASE3_PREREG_DRAFT section 6.2).

Started by the evaluator (`discovery/o2.py`, LearnerProcess) as a fresh interpreter, never forked from it:

    python -I -B remote_host.py --src <crucible6/src> --fd-in R --fd-out W --home <private scratch dir> [--landlock]

so it shares no memory with the evaluator (no world, record, detector or sealed set exists in this process). It
speaks only `learners.remote_protocol` frames over the two inherited pipe descriptors; every frame is checked against
the declared schema on receipt (and was checked by the sender).

Restriction (`--landlock`, the default of LearnerProcess): BEFORE any third-party import (numpy, jax and torch start
threads, and Landlock and seccomp bind only the calling thread and its later children) the process restricts itself:
* Landlock (the filesystem layer of the iso jail; ABI >= 1): read access only to the Python installation, the
  virtual environment, the crucible6 source tree, the system libraries and a few CPU / memory description files of
  /proc and /sys; read-write access only to its own private scratch directory and /dev/null, /dev/zero,
  /dev/urandom; with ABI >= 4 no TCP bind or connect. Everything else, the evaluator's record directories, run
  directories, scratch areas and the sealed root included, cannot be opened. Landlock also stops it from tracing or
  reading the memory of a process outside its domain (the evaluator);
* seccomp (the construction of the iso jail's filter; WS-REV REV_PHASE3_BUILD, lead round 2): no socket of any
  family (UNIX pathname and abstract, UDP, TCP, netlink) and no socket connect / bind / send / receive call, no
  signal to any process but itself, no ptrace, no access to other processes' memory or descriptors.
Not done here (unlike the full E11 jail): uid change and chroot; stat() of a guessed path is not mediated (it can
reveal a path's existence, size and time, never content).

It holds per SLOT one fresh learner built from checkpoint bytes (arm_factory.make + load_checkpoint) and wrapped in
learners.interface.FrozenView:
* fused arms: the policy parameters of the FrozenView's fused core; `fused_step` runs the core's policy_step with
  the observation, the first flag and the action-sampling subkey the evaluator's engine computed, exactly as the
  in-process jitted engine calls it;
* object arms (CAM): `act` / `observe` / `reset_episode_state` forwarded to the FrozenView (episode state only).
"""
from __future__ import annotations

import ctypes
import gc
import hashlib
import os
import resource
import sys
import time

# ------------------------------------------------------------------------------------------------ Landlock (stdlib)
_LL_CREATE, _LL_ADD, _LL_RESTRICT = 444, 445, 446
_FS_EXEC, _FS_WRITE, _FS_READ, _FS_READDIR = 1 << 0, 1 << 1, 1 << 2, 1 << 3
_FS_ALL_ABI1 = (1 << 13) - 1
_FS_REFER, _FS_TRUNCATE = 1 << 13, 1 << 14


class _RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64), ("handled_access_net", ctypes.c_uint64)]


class _PathBeneath(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


def read_set(src: str) -> list:
    """The directories and files a learner process may read (nothing of the evaluator's)."""
    paths = {sys.base_prefix, sys.prefix, os.path.dirname(os.path.realpath(sys.executable)), os.path.realpath(src),
             "/usr/lib", "/usr/lib64", "/lib", "/lib64", "/usr/share/zoneinfo", "/etc/ld.so.cache",
             "/etc/localtime", "/proc/self", "/proc/cpuinfo", "/proc/meminfo", "/proc/stat",
             "/sys/devices/system/cpu", "/sys/fs/cgroup"}
    for p in list(sys.path):
        if p and os.path.isdir(p) and (p.startswith(sys.prefix) or p.startswith(sys.base_prefix)):
            paths.add(os.path.realpath(p))
    return sorted(paths)


# seccomp (the construction of crucible6.iso.jail's filter, reduced to the learner process's channels; jail.py runs as a
# script, so its code cannot be imported): every socket family, the connection / send / receive calls of sockets,
# signals to any other process, tracing and other processes' memory and descriptors, and System V IPC (message queues,
# shared memory, semaphores: a channel to other local processes that Landlock does not cover; WS-REV2 D2, D6-111).
# The SysV ids are global in the IPC namespace and usable without the *get call, so every operation is denied too
SECCOMP_SYSV = ("msgget", "msgsnd", "msgrcv", "msgctl", "shmget", "shmat", "shmdt", "shmctl", "semget", "semop",
                "semtimedop", "semctl")
SECCOMP_DENY = ("socket", "socketpair", "connect", "bind", "listen", "accept", "accept4", "sendto", "sendmsg",
                "sendmmsg", "recvfrom", "recvmsg", "recvmmsg", "ptrace", "process_vm_readv", "process_vm_writev",
                "pidfd_open", "pidfd_send_signal", "pidfd_getfd", "kcmp") + SECCOMP_SYSV
SECCOMP_SELF_ONLY = ("kill", "tkill", "tgkill", "rt_sigqueueinfo", "rt_tgsigqueueinfo")   # first argument == own pid


class _ArgCmp(ctypes.Structure):
    _fields_ = [("arg", ctypes.c_uint), ("op", ctypes.c_int), ("datum_a", ctypes.c_uint64),
                ("datum_b", ctypes.c_uint64)]


def _seccomp_lib():
    import ctypes.util
    sc = ctypes.CDLL(ctypes.util.find_library("seccomp") or "libseccomp.so.2")
    sc.seccomp_init.restype = ctypes.c_void_p
    sc.seccomp_init.argtypes = [ctypes.c_uint32]
    sc.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    sc.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    sc.seccomp_rule_add_array.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint,
                                          ctypes.POINTER(_ArgCmp)]
    sc.seccomp_load.argtypes = [ctypes.c_void_p]
    return sc


def seccomp_filter(sc) -> int:
    """Load the filter (allow by default; EPERM for SECCOMP_DENY and for SECCOMP_SELF_ONLY aimed at another pid).
    Requires no_new_privs; applied while the process is single-threaded. Returns the number of rules."""
    ctx = sc.seccomp_init(0x7FFF0000)                       # SCMP_ACT_ALLOW
    eperm = 0x00050000 | 1                                  # SCMP_ACT_ERRNO(EPERM)
    n = 0
    for name in SECCOMP_DENY:
        nr = sc.seccomp_syscall_resolve_name(name.encode())
        if nr >= 0:
            if sc.seccomp_rule_add(ctx, eperm, nr, 0) != 0:
                raise SystemExit(f"learner process: seccomp rule for {name} failed")
            n += 1
    me = os.getpid()
    for name in SECCOMP_SELF_ONLY:
        nr = sc.seccomp_syscall_resolve_name(name.encode())
        cmp = (_ArgCmp * 1)(_ArgCmp(0, 1, me, 0))           # SCMP_CMP_NE: argument 0 != own pid -> EPERM
        if nr >= 0:
            if sc.seccomp_rule_add_array(ctx, eperm, nr, 1, cmp) != 0:
                raise SystemExit(f"learner process: seccomp self-only rule for {name} failed")
            n += 1
    if sc.seccomp_load(ctx) != 0:
        raise SystemExit("learner process: seccomp_load failed")
    return n


def restrict(src: str, home: str, seccomp: bool = True) -> int:
    """Apply the Landlock ruleset and (default) the seccomp filter to this (still single-threaded) process; returns
    the Landlock ABI."""
    sc = _seccomp_lib() if seccomp else None                # resolved before any restriction
    libc = ctypes.CDLL(None, use_errno=True)
    abi = libc.syscall(_LL_CREATE, None, 0, 1)
    if abi < 1:
        raise SystemExit("learner process: Landlock unavailable")
    fs = _FS_ALL_ABI1 | (_FS_REFER if abi >= 2 else 0) | (_FS_TRUNCATE if abi >= 3 else 0)
    attr = _RulesetAttr(fs, 3 if abi >= 4 else 0)         # TCP bind + connect handled, nothing allowed
    rfd = libc.syscall(_LL_CREATE, ctypes.byref(attr), ctypes.sizeof(_RulesetAttr) if abi >= 4 else 8, 0)
    if rfd < 0:
        raise SystemExit(f"learner process: landlock_create_ruleset errno={ctypes.get_errno()}")
    file_bits = _FS_EXEC | _FS_WRITE | _FS_READ | (_FS_TRUNCATE if abi >= 3 else 0)

    def allow(path: str, access: int) -> None:
        try:
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        except OSError:
            return
        try:
            if not os.path.isdir(path):
                access &= file_bits
            pb = _PathBeneath(access & fs, fd)
            if libc.syscall(_LL_ADD, rfd, 1, ctypes.byref(pb), 0) != 0:
                raise SystemExit(f"learner process: landlock_add_rule({path}) errno={ctypes.get_errno()}")
        finally:
            os.close(fd)

    for p in read_set(src):
        allow(p, _FS_READ | _FS_READDIR | _FS_EXEC)
    rw = fs & ~(1 << 6) & ~(1 << 11)                       # no char / block device creation
    allow(home, rw)
    for p in ("/dev/null", "/dev/zero", "/dev/urandom", "/dev/random"):
        allow(p, _FS_READ | _FS_WRITE)
    if libc.prctl(38, 1, 0, 0, 0) != 0:                    # PR_SET_NO_NEW_PRIVS
        raise SystemExit("learner process: prctl(NO_NEW_PRIVS) failed")
    if libc.syscall(_LL_RESTRICT, rfd, 0) != 0:
        raise SystemExit(f"learner process: landlock_restrict_self errno={ctypes.get_errno()}")
    os.close(rfd)
    if sc is not None:
        seccomp_filter(sc)
    return int(abi)


# ------------------------------------------------------------------------------------------------ the host
class Host:
    def __init__(self, landlock_abi: int):
        self.landlock_abi = landlock_abi
        self.cfg = self.spec = self.layout = None
        self.slots = {}
        self.blobs = {}               # sha256 -> checkpoint bytes received (sent once per process)
        self.policy = None            # the fused core whose policy_step every fused slot uses (first loaded)
        self.t0, self.c0 = time.time(), time.process_time()
        self.n_frames = 0

    # ---------------------------------------------------------------- control
    def op_init(self, args, arrays, blobs):
        from crucible6.learners import remote_protocol as RP
        if args["protocol"] != RP.PROTOCOL:
            raise ValueError(f"protocol {args['protocol']!r} != {RP.PROTOCOL!r}")
        if args["landlock"] and not self.landlock_abi:
            raise PermissionError("the evaluator requires the Landlock restriction; this process is unrestricted")
        if args["jax_x64"]:
            import jax
            jax.config.update("jax_enable_x64", True)
        from crucible6.config import WorldConfig
        from crucible6.env.observation import ObservationLayout
        from crucible6.learners import arm_factory as AF
        self.cfg = WorldConfig.from_json(args["config_json"])
        self.spec = AF.check_spec(args["arm_spec"])
        self.path = AF.path_of(self.spec)
        self.layout = ObservationLayout(self.cfg)
        return {"args": {"pid": os.getpid(), "protocol": RP.PROTOCOL, "landlock_abi": self.landlock_abi,
                         "kind": self.path}}

    def op_load(self, args, arrays, blobs):
        from crucible6.learners import arm_factory as AF
        from crucible6.learners.interface import FrozenView
        kind = args["kind"]
        if kind != self.path:
            raise ValueError(f"slot kind {kind!r} != the arm's path {self.path!r}")
        if "checkpoint" in blobs:               # first use of these bytes: keep them (later loads name the sha256)
            if hashlib.sha256(blobs["checkpoint"]).hexdigest() != args["sha256"]:
                raise ValueError("checkpoint bytes differ from their declared sha256")
            self.blobs[args["sha256"]] = blobs["checkpoint"]
        blob = self.blobs[args["sha256"]]
        L = AF.make(self.spec, self.cfg, int(args["seed"]))
        L.load_checkpoint(blob)
        ks0 = L.knowledge_state_sha256()
        fv = FrozenView(L)
        slot = {"kind": kind, "L": L, "fv": fv, "ks0": ks0, "seed": int(args["seed"])}
        core_name = None
        if kind == "fused":
            core = fv.fused_core()
            if core is None:
                raise ValueError("a fused arm without a fused core")
            if self.policy is None:
                self.policy = core
            elif type(core) is not type(self.policy) or (hasattr(core, "header") and core.header().get("hparams")
                                                         != self.policy.header().get("hparams")):
                raise ValueError("one learner process = one architecture")
            slot["params"] = core.policy_params(fv.state)
            slot["hidden"] = None
            core_name = type(core).__name__
        self.slots[int(args["slot"])] = slot
        return {"args": {"slot": int(args["slot"]), "sha256": hashlib.sha256(blob).hexdigest(),
                         "knowledge_sha256": ks0, "core": core_name}}

    def op_unload(self, args, arrays, blobs):
        s = self.slots.pop(int(args["slot"]))
        ks1 = s["L"].knowledge_state_sha256()
        s["fv"].close()
        del s
        gc.collect()
        return {"args": {"slot": int(args["slot"]), "knowledge_sha256": ks1}}

    def op_make_initial(self, args, arrays, blobs):
        """The arm's initial checkpoint for a seed, regenerated here (arm_factory.make + save_checkpoint): the
        evaluator checks its sha256 against the one the training run recorded at start."""
        from crucible6.learners import arm_factory as AF
        blob = AF.make(self.spec, self.cfg, int(args["seed"])).save_checkpoint()
        sha = hashlib.sha256(blob).hexdigest()
        self.blobs[sha] = blob
        gc.collect()
        return {"args": {"sha256": sha}, "blobs": {"checkpoint": blob}}

    def op_drop(self, args, arrays, blobs):
        """Forget checkpoint bytes no later slot will name (the evaluator's memory bound)."""
        self.blobs.pop(args["sha256"], None)
        gc.collect()
        return {"args": {}}

    def op_stats(self, args, arrays, blobs):
        ru = resource.getrusage(resource.RUSAGE_SELF)
        return {"args": {"stats": {"wall_s": time.time() - self.t0, "cpu_s": time.process_time() - self.c0,
                                   "maxrss_kb": int(ru.ru_maxrss), "frames": self.n_frames,
                                   "slots": len(self.slots)}}}

    def op_close(self, args, arrays, blobs):
        return {"args": {}}

    # ---------------------------------------------------------------- fused arms
    def op_fused_begin(self, args, arrays, blobs):
        s = self._slot(args, "fused")
        s["hidden"] = self.policy.initial_hidden(int(args["n"]))
        return {"args": {"n": int(args["n"])}}

    def op_fused_step(self, args, arrays, blobs):
        import jax
        import numpy as np
        s = self._slot(args, "fused")
        if s["hidden"] is None:
            raise RuntimeError("fused_step before fused_begin")
        obs = {"grid": arrays["grid"], "vec": arrays["vec"]}
        s["hidden"], action, logp, value = self.policy.policy_step(s["params"], s["hidden"], obs, arrays["first"],
                                                                   arrays["key"])
        action, logp, value = jax.device_get((action, logp, value))
        return {"arrays": {"action": np.asarray(action), "logp": np.asarray(logp), "value": np.asarray(value)}}

    # ---------------------------------------------------------------- object arms
    def op_reset_episode_state(self, args, arrays, blobs):
        s = self._slot(args, "object")
        s["fv"].reset_episode_state(None)
        return {"args": {}}

    def op_reset_trial_state(self, args, arrays, blobs):
        s = self._slot(args, "object")
        s["fv"].reset_trial_state(None)
        return {"args": {}}

    def op_act(self, args, arrays, blobs):
        import numpy as np
        s = self._slot(args, "object")
        o5 = self.layout.split({"grid": arrays["grid"], "vec": arrays["vec"]})
        a = s["fv"].act(o5)
        s["o_t"], s["a_t"] = o5, a
        if hasattr(a, "physical_action_id"):
            out = {"action": np.asarray(a.physical_action_id)}
            if getattr(a, "communication_symbols", None) is not None:
                out["communication_symbols"] = np.asarray(a.communication_symbols)
            return {"args": {"action_kind": "Action"}, "arrays": out}
        return {"args": {"action_kind": "array"}, "arrays": {"action": np.asarray(a)}}

    def op_observe(self, args, arrays, blobs):
        from crucible6.env.experience import Transition
        s = self._slot(args, "object")
        if s.get("a_t") is None:
            raise RuntimeError("observe before act")
        a = s["a_t"]
        if args["replaced"]:
            if "action" not in arrays:
                raise ValueError("a replaced action needs the executed ids")
            a = a._replace(physical_action_id=arrays["action"]) if hasattr(a, "_replace") else arrays["action"]
        o1 = self.layout.split({"grid": arrays["grid"], "vec": arrays["vec"]})
        tr = Transition(s["o_t"], a, o1, arrays["reward"], arrays["terminated"], arrays["truncated"],
                        arrays["valid"])
        s["fv"].observe(tr)
        s["a_t"] = None
        return {"args": {}}

    def op_knowledge_sha256(self, args, arrays, blobs):
        s = self.slots[int(args["slot"])]
        return {"args": {"knowledge_sha256": s["fv"].knowledge_state_sha256()}}

    def _slot(self, args, kind):
        s = self.slots.get(int(args["slot"]))
        if s is None:
            raise KeyError(f"no slot {args['slot']}")
        if s["kind"] != kind:
            raise ValueError(f"slot {args['slot']} is {s['kind']}, not {kind}")
        return s


def serve(fd_in: int, fd_out: int, landlock_abi: int) -> None:
    from crucible6.learners import remote_protocol as RP
    host = Host(landlock_abi)
    while True:
        try:
            op, args, arrays, blobs = RP.recv(fd_in, "to_learner")
        except EOFError:
            return
        except RP.ProtocolViolation as e:          # refused frame: answer once, then stop serving this channel
            RP.send(fd_out, "from_learner", "error", {"type": "ProtocolViolation", "message": str(e)})
            return
        host.n_frames += 1
        try:
            out = getattr(host, "op_" + op)(args, arrays, blobs)
            RP.send(fd_out, "from_learner", "ok", args=out.get("args"), arrays=out.get("arrays"),
                    blobs=out.get("blobs"))
        except Exception as e:  # noqa: BLE001 - every failure is returned to the evaluator, typed
            RP.send(fd_out, "from_learner", "error", {"type": type(e).__name__, "message": str(e)[:4000]})
        if op == "close":
            return


def main(argv=None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    opts = {"--src": None, "--fd-in": None, "--fd-out": None, "--home": None}
    landlock = "--landlock" in argv
    i = 0
    while i < len(argv):
        if argv[i] in opts:
            opts[argv[i]] = argv[i + 1]
            i += 2
        else:
            i += 1
    src, home = opts["--src"], opts["--home"]
    os.chdir(home)
    abi = restrict(src, home, seccomp="--no-seccomp" not in argv) if landlock else 0
    if "--selftest" in argv:                       # the restriction's own test (tests/test_o2_learner_process.py)
        selftest(argv, abi)
        return
    sys.path.insert(0, os.path.realpath(src))
    serve(int(opts["--fd-in"]), int(opts["--fd-out"]), abi)


def _sysv_probe(what: str) -> None:
    """One System V IPC call (selftest only): msgget / shmget / semget KEY (an existing object, flags 0), msgsnd /
    shmat / semop ID (an operation on an existing object by its global id). Raises OSError on failure."""
    libc = ctypes.CDLL(None, use_errno=True)                    # libc is loaded already (no ldconfig lookup)
    op, arg = what.split(":", 1)
    n = int(arg)
    if op == "msgget":
        r = libc.msgget(ctypes.c_int(n), ctypes.c_int(0))
    elif op == "shmget":
        r = libc.shmget(ctypes.c_int(n), ctypes.c_size_t(0), ctypes.c_int(0))
    elif op == "semget":
        r = libc.semget(ctypes.c_int(n), ctypes.c_int(0), ctypes.c_int(0))
    elif op == "msgsnd":
        class MsgBuf(ctypes.Structure):
            _fields_ = [("mtype", ctypes.c_long), ("mtext", ctypes.c_char * 8)]
        r = libc.msgsnd(ctypes.c_int(n), ctypes.byref(MsgBuf(1, b"probe")), ctypes.c_size_t(5),
                        ctypes.c_int(0o4000))                                          # IPC_NOWAIT
    elif op == "shmat":
        libc.shmat.restype = ctypes.c_void_p
        addr = libc.shmat(ctypes.c_int(n), None, ctypes.c_int(0o10000))                # SHM_RDONLY
        r = -1 if addr in (None, ctypes.c_void_p(-1).value) else 0
        if r == 0:
            libc.shmdt(ctypes.c_void_p(addr))
    elif op == "semop":
        class SemBuf(ctypes.Structure):
            _fields_ = [("sem_num", ctypes.c_ushort), ("sem_op", ctypes.c_short), ("sem_flg", ctypes.c_short)]
        r = libc.semop(ctypes.c_int(n), ctypes.byref(SemBuf(0, 0, 0o4000)), ctypes.c_size_t(1))   # wait-for-zero
    else:
        raise ValueError(op)
    if r == -1:
        e = ctypes.get_errno()
        raise OSError(e, os.strerror(e))


def selftest(argv: list, abi: int) -> None:
    """After the restriction: try to read every `--read PATH`, list every `--list PATH`, connect to every
    `--connect PORT` on 127.0.0.1, ... and every `--sysv OP:N` System V IPC call; print one JSON line
    {target: "ok" | "denied: <errno name>"} and exit. Started only on the command line by a test, never reachable
    through the protocol."""
    import errno
    import json
    import socket
    out = {"landlock_abi": abi}
    for i, a in enumerate(argv):
        if a not in ("--read", "--list", "--connect", "--unix", "--abstract", "--udp", "--kill", "--sysv"):
            continue
        t = argv[i + 1]
        try:
            if a == "--read":
                with open(t, "rb") as f:
                    f.read(1)
            elif a == "--list":
                os.listdir(t)
            elif a == "--connect":
                s = socket.create_connection(("127.0.0.1", int(t)), timeout=2)
                s.close()
            elif a in ("--unix", "--abstract"):
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.connect(t if a == "--unix" else "\0" + t)
                s.sendall(b"probe")
                s.close()
            elif a == "--udp":
                socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b"probe", ("127.0.0.1", int(t)))
            elif a == "--sysv":
                _sysv_probe(t)
            else:
                os.kill(int(t), 0)
            out[f"{a[2:]}:{t}"] = "ok"
        except OSError as e:
            out[f"{a[2:]}:{t}"] = f"denied: {errno.errorcode.get(e.errno, e.errno)}"
    print(json.dumps(out, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
