"""The start-up self-test (swm2.sandbox.selftest) and the fail-closed rule for limits that cannot be enforced.

* every property of the self-test holds here (each check attempts the violation inside a skill-configured sandbox);
* strict mode (the Python API's default): a memory / pids limit that no cgroup can enforce is a setup error before
  anything runs, the runner then reports the sandbox unavailable, and nothing is executed without the limit;
* the cgroup v2 placement rules of nsbox._v2_base (delegated subtree: privileged or not).
"""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

if not sys.platform.startswith("linux"):
    pytest.skip("Linux namespaces only (the namespace engine cannot be imported here)", allow_module_level=True)

from swm2.sandbox import nsbox, runner, selftest  # noqa: E402
from swm2.sandbox.runner import Limits, SandboxSpec, SandboxUnavailable  # noqa: E402

available = pytest.mark.skipif(bool(runner.unavailable_reason()),
                               reason=f"namespace sandbox unavailable: {runner.unavailable_reason()}")


@available
def test_every_isolation_property_holds():
    out = selftest.selftest()
    for r in out["results"]:
        print(("PASS  " if r["ok"] else "FAIL  ") + r["property"] + "  " + r["detail"][:300])
    assert out["available"] and out["missing"] == [], out["missing"]
    assert [r["property"] for r in out["results"]] == [name for name, _ in selftest.CHECKS]


@available
def test_selftest_cli_exit_status():
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    ok = subprocess.run([sys.executable, "-m", "swm2.sandbox.selftest", "environment", "host-files"],
                        capture_output=True, text=True, env=env, timeout=120)
    assert ok.returncode == 0 and "OK: 2 properties verified" in ok.stdout, ok.stdout + ok.stderr


def test_selftest_names_the_missing_property(monkeypatch, capsys):
    """A property that does not hold makes the self-test exit 1 and name it."""
    monkeypatch.setattr(selftest, "unavailable_reason", lambda: "")
    monkeypatch.setattr(selftest, "probe", lambda: {"cgroup": "direct"})
    monkeypatch.setattr(selftest, "CHECKS", [("network", lambda: (True, "closed")),
                                             ("memory-cgroup", lambda: (False, "exit 0; stdout 'ALLOCATED'")),
                                             ("wall-clock", lambda: 1 / 0)])
    assert selftest.main([]) == 1
    out = capsys.readouterr().out
    assert "MISSING: memory-cgroup, wall-clock" in out and "FAIL  memory-cgroup" in out and "PASS  network" in out
    monkeypatch.setattr(selftest, "unavailable_reason", lambda: "no user namespaces (test)")
    assert selftest.main([]) == 2
    assert "UNAVAILABLE: no user namespaces (test)" in capsys.readouterr().out


def _spec(**limits) -> dict:
    return {**nsbox.default_spec(), "argv": ["/usr/bin/true"], "env": {}, "strict": True,
            "unshare": {"user": True, "pid": True, "net": True, "ipc": True, "uts": True, "cgroup": True},
            "limits": limits}


def test_strict_launch_refuses_when_no_cgroup_can_enforce_the_limit(monkeypatch, tmp_path):
    """No delegated cgroup (here: the process's "cgroup" is a plain directory): the launch stops before any
    namespace or process is created."""
    monkeypatch.setattr(nsbox, "_cgroup_dirs", lambda: {"": str(tmp_path)})
    forked = []
    monkeypatch.setattr(nsbox.os, "fork", lambda: forked.append(1) or (_ for _ in ()).throw(AssertionError("forked")))
    for limits, named in (({"mem_mb": 64}, "['memory']"), ({"pids": 8}, "['pids']"),
                          ({"mem_mb": 64, "pids": 8}, "['memory', 'pids']")):
        with pytest.raises(nsbox.SetupError, match="cannot enforce the requested cgroup limit") as exc:
            nsbox.launch(_spec(**limits))
        assert named in str(exc.value) and "refusing to start" in str(exc.value)
    assert forked == [] and list(tmp_path.iterdir()) == []
    monkeypatch.setattr(nsbox, "_cgroup_dirs", lambda: (_ for _ in ()).throw(OSError("no /proc/self/cgroup")))
    with pytest.raises(nsbox.SetupError, match="cannot enforce"):
        nsbox.launch(_spec(mem_mb=64))


def test_cgroup_bookkeeping_without_cgroups(monkeypatch, tmp_path):
    monkeypatch.setattr(nsbox, "_cgroup_dirs", lambda: {"": str(tmp_path)})
    cg = nsbox.Cgroups("swm2-sbx-test", {"mem_mb": 64, "pids": 8, "cpu_s": 1})
    assert cg.missing == ["memory", "pids"] and cg.v2 is None and "not delegated" in cg.notes[0]
    cg = nsbox.Cgroups("swm2-sbx-test", {"cpu_s": 1, "wall_s": 2})          # no cgroup limit asked for: nothing missing
    assert cg.missing == [] and cg.notes == []


def test_runner_is_unavailable_when_the_probe_fails(monkeypatch):
    """popen / run raise SandboxUnavailable (nothing is started) when the probe sandbox could not start with its
    limits in force; the reason says why."""
    why = ("the namespace sandbox cannot start with its limits enforced (direct: exit 1: bwrap: cannot enforce the "
           "requested cgroup limit(s) ['memory', 'pids'])")
    monkeypatch.setattr(runner, "_probe", {"reason": why, "prefix": [], "env": {}, "cgroup": ""})
    started = []
    monkeypatch.setattr(runner.subprocess, "Popen", lambda *a, **k: started.append(a))
    assert runner.unavailable_reason() == why
    with pytest.raises(SandboxUnavailable, match="cannot enforce"):
        runner.popen(SandboxSpec(argv=["/usr/bin/true"]))
    with pytest.raises(SandboxUnavailable):
        runner.run(SandboxSpec(argv=["/usr/bin/true"]))
    assert started == []


def test_build_is_strict_by_default():
    assert runner.build(SandboxSpec(argv=["/usr/bin/true"]))["strict"] is True
    assert runner.build(SandboxSpec(argv=["/usr/bin/true"], limits=Limits(strict=False)))["strict"] is False
    assert nsbox.parse_bwrap(["true"], env={})["strict"] is False                  # the bwrap shim: best effort ...
    assert nsbox.parse_bwrap(["true"], env={"SWM2_SBX_STRICT": "1"})["strict"] is True      # ... unless asked


@available
def test_engine_alone_without_a_delegated_cgroup_exits_1():
    """The engine started directly from a cgroup that is not a delegated swm2-* leaf (a login session, a plain
    pytest run) must not run the command when it cannot enforce the memory limit; from a delegated layout
    (scripts/vm/run.sh, or root) it must."""
    fd = runner._spec_fd(runner.build(SandboxSpec(argv=["/usr/bin/true"], limits=Limits(wall_s=10, mem_mb=64))))
    try:
        out = subprocess.run([runner.ENGINE_PYTHON, "-IS", str(runner.NSBOX), "--spec-fd", str(fd)], pass_fds=(fd,),
                             env={"LANG": "C.UTF-8"}, capture_output=True, text=True, timeout=60)
    finally:
        os.close(fd)
    if runner.probe()["cgroup"] == "direct":
        assert out.returncode == 0, out.stderr
    else:
        assert out.returncode == 1 and "cannot enforce the requested cgroup limit(s) ['memory', 'pids']" in out.stderr
