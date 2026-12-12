"""Regression tests of the audit-round-2 repairs of the sandbox (results/swm3/audit2/part_sandbox.json):

* SBX2-1 bounded child output in the agent, SBX2-4 a result counts only after a clean exit within limits,
  SBX2-5 bounded refusal log, the fail-closed caveats (visible backend fallback, $SWM2_SKILL_BACKEND_STRICT,
  strict limits without a cgroup limit need ``unlimited``);
* SBX2-2 / SBX2-3: the seccomp filter (its program is run through a small BPF evaluator for both machines; the
  behaviour inside a real sandbox is the self-test's ``seccomp`` / ``keyring`` / ``socket-families`` properties);
* the sandbox mutants that survived the audit (capset skipped, cgroup membership / strict re-check, swap + oom
  group, engine environment; hard rlimits, mount flags, /dev/shm, core dumps and setsid are self-test properties).

Tests that need Linux or a working namespace sandbox skip elsewhere (run: scripts/vm/run.sh python -m pytest ...).
"""
from __future__ import annotations

import json
import logging
import os
import resource
import subprocess
import sys
import textwrap

import pytest

from swm2.sandbox import runner
from swm2.sandbox.runner import Limits, SandboxSpec, SandboxUnavailable
from swm2.sandbox.skills import (OUTPUT_CAP_BYTES, REFUSED_LOG_CAP, BoundedTail, Broker, SkillLimits, finish_child,
                                 loggable_args, unclean_exit)

LINUX = sys.platform.startswith("linux")
linux = pytest.mark.skipif(not LINUX, reason="Linux only (the namespace engine)")
SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def _available() -> bool:
    return LINUX and not runner.unavailable_reason()


available = pytest.mark.skipif(not _available(), reason="the namespace sandbox cannot run here")


# ------------------------------------------------------------------------------------------- SBX2-1: bounded output
def test_bounded_tail_keeps_the_last_bytes_only():
    t = BoundedTail(cap=100)
    for i in range(1000):
        t.feed(b"%04d" % i * 25)
    assert len(t.buf) == 100 and t.total == 100_000 and t.truncated and t.text(8) == "09990999"
    small = BoundedTail(cap=100)
    small.feed(b"abc")
    assert not small.truncated and small.text() == "abc"


def test_finish_child_drains_a_flood_without_keeping_it():
    """A child that writes 96 MB to stderr: everything is read (the child is never blocked and exits 0), at most
    the cap is kept, and this process's peak RSS does not grow by what was written."""
    code = "import os\nfor _ in range(96):\n    os.write(2, b'E' * (1 << 20))\nos.write(2, b'THE-END')\n"
    scale = 1 if sys.platform == "darwin" else 1024
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
    proc = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE)
    tail = BoundedTail()
    finish_child(proc, tail, 60)
    grown = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale - before) / 2 ** 20
    assert proc.returncode == 0 and tail.total == (96 << 20) + 7 and tail.truncated
    assert len(tail.buf) == OUTPUT_CAP_BYTES and tail.text(7) == "THE-END"
    assert grown < 16, f"peak RSS grew by {grown:.0f} MB"


def test_finish_child_kills_at_the_timeout():
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], stderr=subprocess.PIPE)
    tail = BoundedTail()
    finish_child(proc, tail, 0.3)
    assert proc.returncode is not None and proc.returncode != 0


# ------------------------------------------------------------------------------------------- SBX2-4: clean exit only
def test_unclean_exit_rule():
    assert unclean_exit(0, False) == ""
    assert "wall-clock" in unclean_exit(124, True)
    assert "exited 137" in unclean_exit(137, False) and "exited 1 " in unclean_exit(1, False)
    assert unclean_exit(None, False) and unclean_exit(-9, False)


# ------------------------------------------------------------------------------------------- SBX2-5: refusal log
def test_refused_requests_are_logged_bounded():
    b = Broker(lambda a, k: (True, "ok"), allowed_actions=["granted"], max_actions=5)
    blob = "A" * 900_000
    for i in range(1000):
        assert "refused" in b.handle(f"not_granted_{i}", {"blob": blob})
    assert b.handle(123, "x")["refused"] == "malformed request"
    size = len(json.dumps(b.log))
    assert size < 1_000_000, size
    refused = [e for e in b.log if e["verdict"] == "refused"]
    assert len(refused) == REFUSED_LOG_CAP + 1 and refused[-1]["more"] == 1001 - REFUSED_LOG_CAP
    assert refused[0]["args"]["_truncated"] and refused[0]["args"]["json_chars"] > 900_000
    assert refused[0]["action"] == "not_granted_0" and len(b.refusals) == len(refused)
    # an EXECUTED request keeps its arguments whole (contracts and read-back need them); small refusals too
    b.handle("granted", {"blob": blob})
    assert b.log[-1]["verdict"] == "executed" and b.log[-1]["args"] == {"blob": blob}
    assert loggable_args({"a": 1}) == {"a": 1}
    long_name = Broker(lambda a, k: (True, ""), allowed_actions=[])
    long_name.handle("x" * 100_000, {})
    assert len(json.dumps(long_name.log)) < 3000


def test_effect_broker_refusals_are_bounded_and_executed_entries_are_whole():
    from swm2.skills.sandbox_exec import EffectBroker
    b = EffectBroker(lambda a, k: (True, "ok"), ["granted"], key_fn=lambda a, k: a, is_write=lambda a, k: True,
                     dry_run=False)
    blob = "B" * 500_000
    for i in range(50):
        b.handle(f"other_{i}", {"blob": blob})
    b.handle("granted", {"blob": blob})
    assert len(json.dumps([e for e in b.log if e["verdict"] != "executed"])) < 200_000
    assert [e for e in b.log if e["verdict"] == "executed"][0]["args"] == {"blob": blob}
    dry = EffectBroker(lambda a, k: (True, "ok"), ["granted"], key_fn=lambda a, k: a, is_write=lambda a, k: True,
                       dry_run=True)
    dry.handle("granted", {"blob": blob})
    dry.handle("granted", {"to": "a@b.c"})
    assert dry.executed == 0 and len(json.dumps(dry.log)) < 10_000
    assert dry.log[-1]["verdict"] == "dry_run_stop" and dry.log[-1]["args"] == {"to": "a@b.c"}


# ------------------------------------------------------------------------------------------- backend fallback
def _exec_mod(monkeypatch, usable: bool):
    from swm2.skills import sandbox_exec as se
    monkeypatch.setattr(se, "_configured", None)
    monkeypatch.setattr(se, "_strict", None)
    monkeypatch.setattr(se, "_warned", set())
    monkeypatch.delenv(se.BACKEND_ENV, raising=False)
    monkeypatch.delenv(se.STRICT_ENV, raising=False)
    real = se.backend_status
    monkeypatch.setattr(se, "backend_status",
                        lambda name: ((usable, "" if usable else "no user namespaces (test)") if name == "nsbox"
                                      else real(name)))
    monkeypatch.setattr(se, "unavailable_reason", lambda: "" if usable else "no user namespaces (test)")
    return se


def test_automatic_fallback_to_interp_is_logged_and_recorded(monkeypatch, caplog):
    se = _exec_mod(monkeypatch, usable=False)
    b = Broker(lambda a, k: (True, "ok"), allowed_actions=[])
    with caplog.at_level(logging.WARNING, logger="swm2.skills.sandbox_exec"):
        run = se.run_sandboxed({"f": "def f():\n    return 1\n"}, "f", {}, b)
        se.run_sandboxed({"f": "def f():\n    return 1\n"}, "f", {}, b)
    assert run.backend == "interp" and run.ok and "nsbox unavailable (no user namespaces (test))" in run.backend_fallback
    warnings = [r for r in caplog.records if "skill backend fallback" in r.getMessage()]
    assert len(warnings) == 1 and se.STRICT_ENV in warnings[0].getMessage()      # once per reason, not per run
    # asked for by name: no fallback is involved, nothing is recorded
    named = se.run_sandboxed({"f": "def f():\n    return 1\n"}, "f", {}, b, backend="interp")
    assert named.backend == "interp" and named.backend_fallback == ""


@pytest.mark.parametrize("how", ["env", "set_strict"])
def test_strict_switch_forbids_the_fallback(monkeypatch, how):
    se = _exec_mod(monkeypatch, usable=False)
    if how == "env":
        monkeypatch.setenv(se.STRICT_ENV, "1")
    else:
        monkeypatch.setattr(se, "_strict", True)
    done = []
    b = Broker(lambda a, k: (done.append(a), "ok"), allowed_actions=["x"])
    run = se.run_sandboxed({"f": "def f():\n    return call('x')\n"}, "f", {}, b)
    assert se.select_backend() == "nsbox" and run.backend == "nsbox"
    assert not run.ok and run.error_type == se.UNAVAILABLE and se.STRICT_ENV in run.error and done == []
    # strict does not override an explicit choice
    assert se.run_sandboxed({"f": "def f():\n    return 1\n"}, "f", {}, b, backend="interp").ok


def test_no_fallback_note_when_nsbox_is_usable(monkeypatch):
    se = _exec_mod(monkeypatch, usable=True)
    assert se.select_backend_explained() == ("nsbox", "")


# ------------------------------------------------------------------------------------------- strict needs limits
def test_strict_limits_without_a_cgroup_limit_do_not_start(monkeypatch):
    started = []
    monkeypatch.setattr(runner.subprocess, "Popen", lambda *a, **k: started.append((a, k)))
    monkeypatch.setattr(runner, "_spec_fd", lambda spec: os.open(os.devnull, os.O_RDONLY))
    for lim in (Limits(mem_mb=0, pids=0), Limits(mem_mb=None), Limits(pids=None), Limits(mem_mb=0)):
        with pytest.raises(SandboxUnavailable, match="unlimited"):
            runner._start(SandboxSpec(argv=["/usr/bin/true"], limits=lim), [], {})
    assert started == []
    runner._start(SandboxSpec(argv=["/usr/bin/true"], limits=Limits(mem_mb=0, pids=0, unlimited=True)), [], {})
    runner._start(SandboxSpec(argv=["/usr/bin/true"], limits=Limits(mem_mb=0, pids=0, strict=False)), [], {})
    runner._start(SandboxSpec(argv=["/usr/bin/true"]), [], {})
    assert len(started) == 3
    spec = runner.build(SandboxSpec(argv=["/usr/bin/true"], limits=Limits(mem_mb=0, pids=0, unlimited=True)))
    assert spec["unlimited"] is True and spec["strict"] is True
    assert runner.build(SandboxSpec(argv=["/usr/bin/true"]))["unlimited"] is False


def test_the_engine_gets_a_scrubbed_environment(monkeypatch):
    """Mutant "engine inherits the agent environment": the engine process is started with LANG and the two
    variables systemd-run needs, never with the caller's environment (API keys)."""
    seen = []
    monkeypatch.setenv("SWM2_TEST_CANARY_API_KEY", "sk-canary")
    monkeypatch.setattr(runner.subprocess, "Popen", lambda *a, **k: seen.append(k))
    monkeypatch.setattr(runner, "_spec_fd", lambda spec: os.open(os.devnull, os.O_RDONLY))
    runner._start(SandboxSpec(argv=["/usr/bin/true"]), [], {})
    runner._start(SandboxSpec(argv=["/usr/bin/true"]), *runner._scope_prefix())
    for kw in seen:
        assert set(kw["env"]) <= {"LANG", "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS"}, sorted(kw["env"])
        assert "sk-canary" not in json.dumps(kw["env"])


# ------------------------------------------------------------------------------------------- seccomp program
def _bpf(prog, nr, arch, args=(0, 0, 0, 0, 0, 0)):
    """Evaluate a classic-BPF seccomp program (the instruction subset nsbox uses) on one system call."""
    data = {0: nr & 0xFFFFFFFF, 4: arch}
    for i, a in enumerate(args):
        data[16 + 8 * i], data[20 + 8 * i] = a & 0xFFFFFFFF, (a >> 32) & 0xFFFFFFFF
    acc, pc = 0, 0
    for _ in range(10_000):
        code, jt, jf, k = prog[pc]
        if code == 0x20:
            acc = data[k]
        elif code == 0x06:
            return k
        elif code in (0x15, 0x45, 0x35):
            hit = {0x15: acc == k, 0x45: bool(acc & k), 0x35: acc >= k}[code]
            pc += jt if hit else jf
        else:
            raise AssertionError(f"unexpected instruction {code:#x}")
        pc += 1
    raise AssertionError("the program does not terminate")


@linux
@pytest.mark.parametrize("machine", ["aarch64", "x86_64"])
def test_seccomp_program_decisions(machine):
    from swm2.sandbox import nsbox
    prog = nsbox.seccomp_program(machine)
    assert len(prog) < 4096 and all(0 <= jt < 256 and 0 <= jf < 256 for _, jt, jf, _ in prog)
    arch = nsbox.AUDIT_ARCH[machine]
    allow, eperm, enosys = 0x7FFF0000, 0x00050000 | 1, 0x00050000 | 38
    deny, sp = nsbox.SECCOMP_DENY[machine], nsbox.SECCOMP_SPECIAL[machine]
    for name in ("add_key", "request_key", "keyctl", "ptrace", "process_vm_readv", "process_vm_writev", "mount",
                 "umount2", "pivot_root", "open_tree", "move_mount", "fsopen", "fsconfig", "fsmount", "fspick",
                 "mount_setattr", "bpf", "userfaultfd", "perf_event_open", "kexec_load", "kexec_file_load",
                 "init_module", "finit_module", "delete_module", "swapon", "swapoff", "reboot", "setns", "unshare",
                 "io_uring_setup", "io_uring_enter", "io_uring_register"):
        assert _bpf(prog, deny[name], arch) == eperm, name
    assert all(_bpf(prog, nr, arch) == eperm for nr in deny.values())
    other = {"aarch64": 0xC000003E, "x86_64": 0xC00000B7}[machine]
    for foreign in (other, 0x40000003, 0x40000028, 0):                    # the other machine, i386, arm, garbage
        assert _bpf(prog, 0, foreign) == 0x80000000                       # SECCOMP_RET_KILL_PROCESS
        assert _bpf(prog, sp["socket"], foreign, (1, 1, 0)) == 0x80000000
    # socket(): families and the netlink protocol
    for fam, proto, want in ((1, 0, allow), (2, 0, allow), (2, 6, allow), (10, 0, allow), (16, 0, allow),
                             (16, 15, eperm), (16, 9, eperm), (16, 16, eperm), (40, 0, eperm), (17, 0, eperm),
                             (17, 768, eperm), (38, 0, eperm), (31, 0, eperm), (0, 0, eperm), (44, 0, eperm),
                             (1 << 32 | 40, 0, eperm), (40 << 32 | 1, 0, allow)):   # the kernel takes the low word
        assert _bpf(prog, sp["socket"], arch, (fam, 1, proto)) == want, (fam, proto)
    # clone(): plain fork / thread flags pass, any namespace flag does not; clone3 is "not implemented"
    for flags, want in ((17, allow), (0x003D0F00, allow), (0x10000000 | 17, eperm), (0x00020000, eperm),
                        (0x40000000, eperm), (0x20000000, eperm), (0x08000000, eperm), (0x04000000, eperm),
                        (0x02000000, eperm), (0x80, eperm)):
        assert _bpf(prog, sp["clone"], arch, (flags,)) == want, hex(flags)
    assert _bpf(prog, sp["clone3"], arch) == enosys
    # everything else is allowed (read, write, execve, mmap ... : any number that is in no table)
    special = set(deny.values()) | set(sp.values())
    for nr in range(0, 460):
        if nr not in special:
            assert _bpf(prog, nr, arch, (40, 0x10000000, 9)) == allow, nr
    if machine == "x86_64":
        assert _bpf(prog, 0x40000000 + 41, arch, (40, 1, 0)) == enosys       # x32 socket(AF_VSOCK)
        assert _bpf(prog, 0x40000000, arch) == enosys


@linux
def test_seccomp_fails_closed_on_an_unknown_machine_or_profile(monkeypatch):
    from swm2.sandbox import nsbox
    for machine in ("riscv64", "armv7l", "s390x", ""):
        with pytest.raises(nsbox.SetupError, match="no seccomp system-call table"):
            nsbox.seccomp_program(machine or "unknown")
    with pytest.raises(nsbox.SetupError, match="unknown seccomp profile"):
        nsbox.seccomp_program("aarch64", "loose")
    # the launch refuses before any process or namespace exists
    monkeypatch.setattr(nsbox.os, "uname", lambda: type("U", (), {"machine": "riscv64"})())
    monkeypatch.setattr(nsbox.os, "fork", lambda: (_ for _ in ()).throw(AssertionError("forked")))
    monkeypatch.setattr(nsbox, "_unshare", lambda flags: (_ for _ in ()).throw(AssertionError("unshared")))
    spec = {**nsbox.default_spec(), "argv": ["/usr/bin/true"], "env": {}, "seccomp": "skill",
            "unshare": {"user": True, "pid": True, "net": True, "ipc": True, "uts": True, "cgroup": True}}
    with pytest.raises(nsbox.SetupError, match="riscv64"):
        nsbox.launch(spec)


@linux
def test_the_skill_runners_ask_for_the_filter():
    from swm2.sandbox import selftest
    assert selftest.skill_spec("pass").seccomp == "skill"
    assert runner.build(selftest.skill_spec("pass"))["seccomp"] == "skill"
    assert runner.build(SandboxSpec(argv=["/usr/bin/true"]))["seccomp"] is None       # hermit / nesting: no filter
    import inspect
    from swm2.sandbox import skills
    from swm2.skills import sandbox_exec
    assert 'seccomp="skill"' in inspect.getsource(skills.run_skill)
    assert 'seccomp="skill"' in inspect.getsource(sandbox_exec._run_nsbox)


# ------------------------------------------------------------------------------------------- cgroup mutants
class _FakeCg:
    """The files of a cgroup v2 directory as a dict (nsbox._write / nsbox._cg_read replacements)."""

    def __init__(self, drop_pid: bool = False):
        self.files: dict[str, str] = {}
        self.drop_pid = drop_pid

    def write(self, path, text, dir_fd=None):
        if path.endswith("cgroup.procs") and self.drop_pid:
            return
        self.files[path] = text

    def read(self, path):
        if path not in self.files:
            raise FileNotFoundError(path)
        return self.files[path]


@linux
def test_cgroup_v2_writes_no_swap_and_group_oom(monkeypatch, tmp_path):
    """Mutant "swap allowed, oom.group off"."""
    from swm2.sandbox import nsbox
    fake = _FakeCg()
    monkeypatch.setattr(nsbox, "_cgroup_dirs", lambda: {"": str(tmp_path)})
    monkeypatch.setattr(nsbox, "_v2_base", lambda own, need, notes: str(tmp_path))
    monkeypatch.setattr(nsbox, "_write", fake.write)
    monkeypatch.setattr(nsbox, "_cg_read", fake.read)
    cg = nsbox.Cgroups("swm2-sbx-test", {"mem_mb": 64, "pids": 8})
    top = f"{tmp_path}/swm2-sbx-test"
    assert cg.missing == [] and cg.v2 == top
    assert fake.files[f"{top}/memory.max"] == str(64 << 20) and fake.files[f"{top}/pids.max"] == "8"
    assert fake.files[f"{top}/memory.swap.max"] == "0" and fake.files[f"{top}/memory.oom.group"] == "1"
    assert cg.settings() == {"memory.max": str(64 << 20), "memory.swap.max": "0", "memory.oom.group": "1",
                             "pids.max": "8"}


@linux
@pytest.mark.parametrize("drop_pid", [False, True])
def test_cgroup_membership_is_verified(monkeypatch, tmp_path, drop_pid):
    """Mutant "cgroup membership not verified": a pid that does not show up in cgroup.procs after the write
    makes every requested limit "missing"."""
    from swm2.sandbox import nsbox
    fake = _FakeCg(drop_pid=drop_pid)
    monkeypatch.setattr(nsbox, "_cgroup_dirs", lambda: {"": str(tmp_path)})
    monkeypatch.setattr(nsbox, "_v2_base", lambda own, need, notes: str(tmp_path))
    monkeypatch.setattr(nsbox, "_write", fake.write)
    monkeypatch.setattr(nsbox, "_cg_read", fake.read)
    cg = nsbox.Cgroups("swm2-sbx-test", {"mem_mb": 64, "pids": 8})
    fake.files.setdefault(f"{cg.v2}/box/cgroup.procs", "")
    cg.add(4242)
    assert cg.missing == (["memory", "pids"] if drop_pid else [])
    assert ("the sandbox process is not in its cgroup" in cg.notes) is drop_pid


def _engine(script: str) -> subprocess.CompletedProcess:
    env = {"PYTHONPATH": SRC, "LANG": "C.UTF-8", "PATH": "/usr/bin:/bin"}
    for k in ("XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS"):
        if os.environ.get(k):
            env[k] = os.environ[k]
    return subprocess.run([sys.executable, "-c", textwrap.dedent(script)], capture_output=True, text=True,
                          timeout=120, env=env)


_LAUNCH = '''
    import sys
    from swm2.sandbox import nsbox, runner
    from swm2.sandbox.runner import Limits, SandboxSpec
    {patch}
    spec = {{**nsbox.default_spec(), **runner.build(SandboxSpec(argv=["/usr/bin/echo", "COMMAND-RAN"],
                                                               limits=Limits(wall_s=10)))}}
    sys.exit(nsbox.main_spec(spec))
    '''


@available
def test_strict_is_checked_again_after_the_sandbox_joined_its_cgroup():
    """Mutant "strict not re-checked after cg.add": a sandbox that turns out not to be in its cgroup is killed
    before the command starts."""
    if runner.probe()["cgroup"] != "direct":
        pytest.skip("needs the delegated cgroup layout of scripts/vm/run.sh (the engine is started directly)")
    ok = _engine(_LAUNCH.format(patch=""))
    assert ok.returncode == 0 and "COMMAND-RAN" in ok.stdout, ok.stderr
    out = _engine(_LAUNCH.format(patch='''
    def add(self, pid, _real=nsbox.Cgroups.add):
        _real(self, pid)
        self.missing = sorted(self.want)
        self.notes.append("the sandbox process is not in its cgroup")
    nsbox.Cgroups.add = add
    '''))
    assert out.returncode == 1 and "COMMAND-RAN" not in out.stdout, out.stdout + out.stderr
    assert "cannot enforce the requested cgroup limit(s) ['memory', 'pids']" in out.stderr


@available
def test_the_command_does_not_start_while_it_still_holds_capabilities():
    """Mutant "capset(0) skipped": the capability sets are read back (capget) before exec; anything left is a
    setup error, the command never runs."""
    if runner.probe()["cgroup"] != "direct":
        pytest.skip("needs the delegated cgroup layout of scripts/vm/run.sh (the engine is started directly)")
    out = _engine(_LAUNCH.format(patch="nsbox._capset_zero = lambda: None"))
    assert out.returncode == 1 and "COMMAND-RAN" not in out.stdout, out.stdout + out.stderr
    assert "capabilities are still held before exec" in out.stderr


@available
def test_engine_refuses_strict_without_limits_unless_unlimited():
    if runner.probe()["cgroup"] != "direct":
        pytest.skip("needs the delegated cgroup layout of scripts/vm/run.sh (the engine is started directly)")
    body = '''
    import sys
    from swm2.sandbox import nsbox
    spec = {{**nsbox.default_spec(), "argv": ["/usr/bin/echo", "COMMAND-RAN"], "env": {{}}, "strict": True,
            "unshare": {{"user": True, "pid": True, "net": True, "ipc": True, "uts": True, "cgroup": True}},
            "ops": [["ro-bind", "/usr", "/usr"], ["symlink", "usr/bin", "/bin"], ["symlink", "usr/lib", "/lib"]],
            "limits": {limits!r}, "unlimited": {unlimited!r}}}
    sys.exit(nsbox.main_spec(spec))
    '''
    for limits in ({"wall_s": 5}, {"wall_s": 5, "pids": 8}, {"wall_s": 5, "mem_mb": 64}):
        out = _engine(body.format(limits=limits, unlimited=False))
        assert out.returncode == 1 and "COMMAND-RAN" not in out.stdout and "not marked unlimited" in out.stderr, \
            (limits, out.stdout, out.stderr)
    out = _engine(body.format(limits={"wall_s": 5}, unlimited=True))
    assert out.returncode == 0 and "COMMAND-RAN" in out.stdout, out.stderr


# ------------------------------------------------------------------------------------------- through the skill path
_ESCAPE = ("def atk():\n"
           "    sub = ().__class__.__base__.__subclasses__()\n"
           "    g = [c for c in sub if c.__name__ == '_wrap_close'][0].__init__.__globals__\n"
           "    b = g['__builtins__']\n"
           "    ns = {{'__builtins__': b}}\n"
           "    b['exec']({payload!r}, ns)\n"
           "    return ns.get('out')\n")
_HEAD = ("import os, sys, json, time, ctypes, socket, errno\n"
         "def send(msg):\n    os.write(int(sys.argv[1]), (json.dumps(msg) + '\\n').encode())\n"
         "def done():\n    send({'op': 'result', 'ok': True, 'result': 'done', 'error_type': '', 'error': ''})\n")


def _escaped(payload: str, wall: float = 20.0, broker: Broker | None = None):
    from swm2.skills.sandbox_exec import run_sandboxed
    broker = broker or Broker(lambda a, k: (True, "ok"), allowed_actions=["granted"], max_actions=5)
    return run_sandboxed({"atk": _ESCAPE.format(payload=_HEAD + textwrap.dedent(payload))}, "atk", {}, broker,
                         backend="nsbox", limits=SkillLimits(wall_s=wall))


@available
def test_skill_stderr_flood_does_not_grow_the_agent():
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    run = _escaped('''
        done()
        try:
            for _ in range(96):
                os.write(2, b"E" * (1 << 20))
        finally:
            os._exit(0)
        ''')
    grown = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 - before
    assert run.ok and run.exit_code == 0 and run.stderr_truncated and len(run.stderr_tail) <= 2000
    assert grown < 24, f"peak RSS of the agent grew by {grown:.0f} MB"


@available
@pytest.mark.parametrize("label,payload,exit_code,timed_out", [
    ("lingers_until_the_wall_clock", "done()\ntime.sleep(3600)\n", 124, True),
    ("exits_nonzero", "done()\nos._exit(3)\n", 3, False),
    ("is_killed_by_a_signal", "done()\nos.kill(os.getpid(), 9)\n", 137, False),
])
def test_a_result_counts_only_after_a_clean_exit_within_limits(label, payload, exit_code, timed_out):
    run = _escaped(payload, wall=2.0)
    assert run.claimed_ok and run.result == "done"
    assert (run.exit_code, run.timed_out) == (exit_code, timed_out)
    assert not run.ok and run.error_type == ("Timeout" if timed_out else "SandboxError")
    assert any("after it reported a result" in v for v in run.violations)


@available
def test_a_clean_run_is_still_ok():
    run = _escaped("done()\nos._exit(0)\n")
    assert run.ok and run.violations == [] and run.exit_code == 0 and not run.stderr_truncated
    assert run.backend == "nsbox" and run.backend_fallback == ""


@available
def test_refused_flood_through_the_pipe_is_bounded():
    run = _escaped('''
        blob = "A" * 900_000
        for i in range(40):
            send({"op": "call", "action": "not_granted_%d" % i, "args": {"blob": blob}})
            os.read(int(sys.argv[2]), 1 << 16)
        out = "sent"
        ''')
    assert not run.ok and len(run.actions) == 40 and len(json.dumps(run.actions)) < 100_000
    assert len(json.dumps(run.violations)) < 100_000


@available
def test_keyring_vsock_and_namespaces_are_closed_on_the_skill_path():
    """SBX2-2 / SBX2-3 end to end (sandbox_exec.run_sandboxed, backend nsbox, an escaped skill)."""
    nr = {"aarch64": (217, 219), "x86_64": (248, 250)}[os.uname().machine]
    run = _escaped(f'''
        libc = ctypes.CDLL(None, use_errno=True)
        libc.syscall.restype = ctypes.c_long
        def sc(nr, *a):
            r = libc.syscall(ctypes.c_long(nr), *[ctypes.c_long(x) if isinstance(x, int) else x for x in a])
            return r if r >= 0 else errno.errorcode.get(ctypes.get_errno(), "?")
        def e(fn):
            try:
                fn(); return "OK"
            except OSError as exc:
                return errno.errorcode.get(exc.errno, "?")
        out = {{"add_key": sc({nr[0]}, b"user", b"swm2_test_key", b"x", 1, -3),
               "search": sc({nr[1]}, 10, -3, b"user", b"swm2_test_key", 0),
               "session_keyring_id": sc({nr[1]}, 0, -3, 0),
               "vsock": e(lambda: socket.socket(40, socket.SOCK_STREAM)),
               "packet": e(lambda: socket.socket(17, socket.SOCK_RAW, 0)),
               "netlink_uevent": e(lambda: socket.socket(16, socket.SOCK_RAW, 15)),
               "ifaces": [n for _, n in socket.if_nameindex()],
               "unshare_user": "OK" if libc.unshare(0x10000000) == 0 else errno.errorcode.get(ctypes.get_errno()),
               "inet": e(lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect(("192.168.5.2", 22)))}}
        ''')
    assert run.ok, (run.error, run.stderr_tail)
    assert run.result == {"add_key": "EPERM", "search": "EPERM", "session_keyring_id": "EPERM", "vsock": "EPERM",
                          "packet": "EPERM", "netlink_uevent": "EPERM", "ifaces": ["lo"], "unshare_user": "EPERM",
                          "inet": "ENETUNREACH"}


@available
def test_run_skill_uses_the_same_rules():
    """swm2.sandbox.skills.run_skill (the v1 child): bounded stderr and the clean-exit rule are in its loop too."""
    from swm2.sandbox.skills import run_skill
    run = run_skill("def f():\n    return 7\n", "f", {})
    assert run.ok and run.result == 7 and run.exit_code == 0 and not run.stderr_truncated
