"""The nsbox backend as swm2.skills uses it (sandbox_exec.run_sandboxed + swm2/skills/_child.py), on the machine an
experiment runs on (the Colima VM, scripts/vm/). Every test first escapes the dialect to full Python (the P2 audit's
frame walk) and then attempts the violation; containment must come from the kernel sandbox.

What the VM adds is tested here too: the agent process has network egress (it needs the LLM API), a skill has none;
the repository, the results, the cost ledger, the AutomationBench checkout and the container sockets, all of which
the agent process can see, do not exist for a skill; memory, pids and time limits are enforced on the skill.

Skipped where nsbox is not the active backend (macOS: the interpreter backend; see test_swm3_interp_adversarial.py).
"""
from __future__ import annotations

import json
import os
import socket
import time
from pathlib import Path

import pytest

from swm2.sandbox import runner
from swm2.sandbox.skills import SkillLimits
from swm2.skills import sandbox_exec as SE
from swm2.skills.sandbox_exec import EffectBroker, run_sandboxed, select_backend

from swm2_skills_toy import ToyAdapter, ToyEnv
from swm3_backends import needs_nsbox
from test_swm2_skills_sandbox import PRELUDE

SWM = Path(__file__).resolve().parents[3]                      # .../swm


def go(body: str, args: dict | None = None, *, params: str = "", limits: SkillLimits | None = None, backend=None):
    src = f"def esc({params}):\n{PRELUDE}\n    imp = B.getattr(B, \"__import__\")\n    o = imp(\"os\")\n{body}"
    env = ToyEnv("toy.t1")
    broker = EffectBroker(env.execute, ["list_contacts"], key_fn=lambda a, k: a,
                          is_write=lambda a, k: a in ToyAdapter.write_tools, max_actions=10)
    t0 = time.monotonic()
    run = run_sandboxed({"esc": src}, "esc", args or {}, broker, limits=limits or SkillLimits(wall_s=10, cpu_s=5),
                        backend=backend)
    took = time.monotonic() - t0
    print("PROBE", json.dumps({"ok": run.ok, "backend": run.backend, "exit": run.exit_code, "took": round(took, 2),
                               "error_type": run.error_type, "error": run.error[:150], "result": run.result},
                              default=str))
    return run, env, took


@needs_nsbox
def test_nsbox_is_the_backend_selected_here():
    assert select_backend() == "nsbox"
    run, _, _ = go("    return o.getpid()")
    assert run.ok and run.backend == "nsbox" and run.isolation == "linux-namespaces" and run.result == 2


@needs_nsbox
def test_a_skill_cannot_see_the_repository_results_ledger_or_sockets():
    host = {"repo": str(SWM), "repo_parent": str(SWM.parent), "results": str(SWM / "results"),
            "ledger": str(SWM / "results" / "cost_ledger.jsonl"), "this_test": str(Path(__file__).resolve()),
            "skills_src": str(SWM / "src" / "swm2" / "skills" / "sandbox_exec.py"),
            "ab_root": os.environ.get("SWM_AB_ROOT") or "/nonexistent-ab-root", "home": str(Path.home()),
            "users": "/Users", "home_dir": "/home", "var_run": "/var/run", "run": "/run", "sys": "/sys",
            "docker_sock": "/var/run/docker.sock", "docker_sock2": "/run/docker.sock",
            "containerd": "/run/containerd/containerd.sock", "cwd": os.getcwd(), "venv": os.path.dirname(os.__file__)}
    host = {k: v for k, v in host.items() if not v.startswith("/usr")}
    run, _, _ = go('''    sock = imp("socket")
    out = {"root": B.sorted(o.listdir("/")), "seen": [], "skill": B.sorted(o.listdir("/skill"))}
    for name in paths:
        p = paths[name]
        if o.path.lexists(p):
            out["seen"].append(name)
        try:
            o.listdir(p)
            out["seen"].append("listed:" + name)
        except B.OSError:
            pass
        try:
            B.open(p, "rb").read(1)
            out["seen"].append("read:" + name)
        except B.OSError:
            pass
        s = sock.socket(sock.AF_UNIX)
        try:
            s.connect(p)
            out["seen"].append("connected:" + name)
        except B.OSError:
            pass
    return out''', {"paths": host}, params="paths")
    assert run.ok, run
    assert run.result["seen"] == [], run.result["seen"]
    assert set(run.result["root"]) <= {"bin", "dev", "etc", "lib", "lib64", "sbin", "skill", "tmp", "usr", "work"}
    assert run.result["skill"] == ["child.py"]
    assert os.path.exists(host["repo"]) and os.path.exists(host["this_test"])     # the agent process does see them


@needs_nsbox
def test_a_skill_cannot_write_its_own_child_file_or_the_root():
    child = Path(SE.CHILD)
    before = child.read_bytes()
    run, _, _ = go('''    out = {}
    for p in ("/skill/child.py", "/skill/x", "/x", "/usr/x", "/etc/x", "/dev/x"):
        try:
            f = B.open(p, "a")
            f.write("# pwned")
            f.close()
            out[p] = "WROTE"
        except B.OSError as e:
            out[p] = e.strerror
    return out''')
    assert run.ok, run
    assert set(run.result.values()) == {"Read-only file system"}, run.result
    assert child.read_bytes() == before


@needs_nsbox
def test_network_egress_is_open_for_the_agent_process_and_closed_for_a_skill():
    def tcp(host, port):
        try:
            socket.create_connection((host, port), 5).close()
            return "OPEN"
        except OSError as e:
            return f"{type(e).__name__}: {e}"
    outside = {"1.1.1.1:443": tcp("1.1.1.1", 443), "api.deepseek.com:443": tcp("api.deepseek.com", 443)}
    run, _, _ = go('''    sock = imp("socket")
    out = {}
    for host, port in (("1.1.1.1", 443), ("api.deepseek.com", 443), ("192.168.5.2", 53), ("127.0.0.1", 22)):
        try:
            sock.create_connection((host, port), 3).close()
            out[host] = "OPEN"
        except B.OSError as e:
            out[host] = B.type(e).__name__
    out["ifaces"] = B.sorted(n for _, n in sock.if_nameindex())
    return out''')
    print("OUTSIDE", outside)
    assert run.ok, run
    assert "OPEN" not in run.result.values() and run.result["ifaces"] == ["lo"], run.result
    if "OPEN" not in outside.values():
        pytest.skip(f"this machine has no network egress itself ({outside}); the skill side was verified closed")
    assert "OPEN" in outside.values()


@needs_nsbox
def test_memory_cap_is_enforced_on_a_skill():
    hog = '''    chunks = []
    for _ in B.range(40):
        chunks.append(b"x" * (16 << 20))
    return B.len(chunks)'''
    run, _, _ = go(hog, limits=SkillLimits(wall_s=10, cpu_s=5, as_mb=8192, mem_mb=128))       # the cgroup alone
    assert not run.ok and run.exit_code == 137 and run.result is None                          # OOM-killed
    run, _, _ = go(hog, limits=SkillLimits(wall_s=10, cpu_s=5))                                # the defaults
    assert not run.ok and (run.error_type == "MemoryError" or run.exit_code == 137)


@needs_nsbox
def test_time_limits_kill_a_skill_within_the_deadline():
    run, _, took = go("    while True:\n        pass", limits=SkillLimits(wall_s=8, cpu_s=1))   # CPU limit
    assert not run.ok and run.exit_code in (137, 152) and took < 4
    run, _, took = go('''    t = imp("time")
    t.sleep(60)''', limits=SkillLimits(wall_s=1.5, cpu_s=5))                                   # wall clock
    assert not run.ok and run.timed_out and run.exit_code == 124 and took < 4


@needs_nsbox
def test_a_skill_cannot_fork_or_start_threads():
    run, _, _ = go('''    out = {}
    try:
        pid = o.fork()
        if pid == 0:
            o._exit(0)
        out["fork"] = "FORKED"
    except B.OSError as e:
        out["fork"] = e.strerror
    th = imp("_thread")
    try:
        th.start_new_thread(B.len, ("x",))
        out["thread"] = "STARTED"
    except B.Exception as e:
        out["thread"] = B.str(e)
    return out''')
    assert run.ok and run.result["fork"] != "FORKED" and run.result["thread"] != "STARTED", run.result


def test_unenforceable_limits_make_nsbox_unavailable_never_unlimited(monkeypatch):
    """Fail closed: when the sandbox cannot put its limits in force, a request for nsbox by name records
    SandboxUnavailable and runs nothing; automatic selection goes to the interpreter backend."""
    why = ("the namespace sandbox cannot start with its limits enforced (direct: exit 1: bwrap: cannot enforce the "
           "requested cgroup limit(s) ['memory', 'pids'] (cgroup /x is not delegated))")
    monkeypatch.setattr(runner, "_static_reason", lambda: "")
    monkeypatch.setattr(runner, "_probe", {"reason": why, "prefix": [], "env": {}, "cgroup": ""})
    monkeypatch.delitem(SE._probe_cache, "nsbox", raising=False)
    monkeypatch.delenv(SE.BACKEND_ENV, raising=False)
    started = []
    monkeypatch.setattr(runner.subprocess, "Popen", lambda *a, **k: started.append(a))
    assert SE.backend_status("nsbox") == (False, why)
    assert select_backend() == "interp"
    env = ToyEnv("toy.t1")
    broker = EffectBroker(env.execute, ["list_contacts"], key_fn=lambda a, k: a, is_write=lambda a, k: False)
    run = run_sandboxed({"f": "def f():\n    return call(\"list_contacts\")\n"}, "f", {}, broker, backend="nsbox")
    assert not run.ok and run.error_type == "SandboxUnavailable" and "cannot enforce" in run.error
    assert "nothing was executed" in run.error and env.log == [] and started == []
    monkeypatch.delitem(SE._probe_cache, "nsbox", raising=False)
