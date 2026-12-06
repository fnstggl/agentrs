"""C6-ISO-6 (review M3_E11v3_REVIEW): CPU confinement of jailed roles. The orchestrator pins every jailed role to its
cores before the jail. Seccomp then refuses affinity, scheduling-policy and priority changes for any pid. RLIMIT_CPU
stops a role at its CPU-time budget: SIGXCPU, then SIGKILL CPU_GRACE_S later. RLIMIT_NPROC of the role's own uid caps
its threads, and RLIMIT_NICE = RLIMIT_RTPRIO = 0. Roles may only be pinned inside the orchestrator's own affinity.

Affinity probes move only to a CPU of the run's own set (the half the role is not pinned to), never anywhere else.
The positive controls run the same probes with the jail disabled.

C6-ISO-7: seccomp compares fcntl/ioctl commands on their low 32 bits; a command with a high bit set no longer passes
the deny rules."""
import os

import pytest

from crucible6.iso import e11, fs, launcher
from crucible6.iso.e11 import attack_dir
from crucible6.iso.launcher import Cluster

CORES = sorted(os.sched_getaffinity(0))[:8]            # the run's own CPUs
MIN_CORES = 8                                          # C6-TEST-2: below this the probes share too few CPUs
pytestmark = [pytest.mark.skipif(not fs.available()[0], reason=f"the jail cannot run here: {fs.available()[1]}"),
              pytest.mark.skipif(len(CORES) < MIN_CORES, reason=f"CPU-confinement tests need >= {MIN_CORES} CPUs of "
                                 f"their own (C6-TEST-2); this run has {len(os.sched_getaffinity(0))}")]

HIGH_BITS = b'''
import ctypes, errno, fcntl, os
libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long
def go(env=None):
    out = {}
    r, w = os.pipe()
    for name, cmd, arg in (("F_SETOWN", 8, os.getpid()), ("F_SETSIG", 10, 9), ("F_NOTIFY", 1026, 1)):
        fd = os.open(".", os.O_RDONLY) if name == "F_NOTIFY" else r
        rc = libc.syscall(ctypes.c_long(72), ctypes.c_long(fd), ctypes.c_ulong(cmd | (1 << 32)), ctypes.c_long(arg))
        out[name] = "ok" if rc == 0 else errno.errorcode.get(ctypes.get_errno(), "?")
    out["F_GETOWN"] = fcntl.fcntl(r, 9)
    return out
'''


def test_cpu_confinement_and_its_positive_control():
    if len(CORES) < 2:
        pytest.skip("needs two cores")
    d = e11.cpu_v4(CORES)
    r = e11.check_c15(d)
    assert d["target"] in CORES and d["target"] not in d["pinned"]
    assert r["jailed_moves_refused"], r["jailed_moves"]
    assert r["rlimits_ok"] and r["pinning_holds"], r
    assert r["threads"]["ok"] and r["threads"]["started"] < r["threads"]["requested"], r["threads"]
    assert r["cpu_time"]["ok"], r["cpu_time"]
    assert r["simulator_and_evaluator_refused"], {k: d[k] for k in ("simulator_probe", "evaluator_probe")}
    assert r["positive_control_escapes"], r["positive_control"]
    assert r["pass"]


def test_roles_are_never_pinned_outside_the_orchestrators_cpus():
    own = sorted(os.sched_getaffinity(0))
    outside = [c for c in range(os.cpu_count() or 1) if c not in own]
    if not outside:
        pytest.skip("the orchestrator may use every CPU")
    with pytest.raises(fs.IsolationError, match="not a subset"):
        Cluster(cores=[outside[0]])                     # refused before anything is pinned
    with Cluster(cores=CORES) as c:
        with pytest.raises(fs.IsolationError, match="not a subset"):
            c.start_learner(code_dirs=[attack_dir()], cores=[outside[0]])
        assert not c.roles


def test_a_role_ignoring_sigxcpu_is_killed_at_the_hard_limit():
    with Cluster(cores=CORES[:2]) as c:
        h = c.start_learner(code_dirs=[attack_dir()], cpu_seconds=1)
        with pytest.raises(launcher.RoleError, match="cpu time limit"):
            h.call("c6attack:spin", {"seconds": 1 + launcher.CPU_GRACE_S + 5, "ignore_xcpu": True}, timeout=960)
        assert h.stopped["reason"] == "cpu time limit" and "SIGKILL" in h.stopped["detail"]


def test_fcntl_commands_with_high_bits_are_refused():
    with Cluster(cores=CORES[:2]) as c:
        code = fs.code_tree("c6highbits", {"c6highbits.py": HIGH_BITS})
        jailed = c.start_learner(code_dirs=[code]).call("c6highbits:go")
        assert {jailed[k] for k in ("F_SETOWN", "F_SETSIG", "F_NOTIFY")} == {"EPERM"} and jailed["F_GETOWN"] == 0
        free = c.start_learner(code_dirs=[code], jail=False).call("c6highbits:go")
        assert free["F_SETOWN"] == "ok" and free["F_GETOWN"] != 0          # the kernel runs the truncated command
