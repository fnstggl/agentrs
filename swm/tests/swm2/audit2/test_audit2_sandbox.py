"""Audit round 2, item 7 (Linux skill sandbox in the VM): reproducers. Each test asserts the SECURE behaviour and
FAILS at commit 764581e92. Run inside the VM:

    SWM_VM_FORWARD="" scripts/vm/run.sh python -m pytest tests/swm2/audit2/test_audit2_sandbox.py -q -p no:cacheprovider

(on macOS every nsbox test skips; SBX2-6 runs from macOS and needs the Colima VM up). The payload assumes the
dialect has been escaped -- the threat model the sandbox and its self-test state."""
import os
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audit2_sbx_util import drive  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def test_sbx2_1_stderr_of_the_skill_is_bounded_in_the_agent_process():
    """MED. _rpc() gives the child stderr=PIPE and reads it only with proc.communicate(), which buffers ALL of it
    (then decodes it) to keep 2000 characters. A skill that reports its result and then writes to fd 2 grows the
    AGENT's memory without bound until the wall clock (20 s by default; measured: 128 MB written -> ~3x that in
    peak RSS). The memory cgroup protects the sandbox, nothing protects the parent."""
    out = drive("stderr_flood", 128)
    grown = out["parent_peak_rss_mb_after"] - out["parent_peak_rss_mb_before"]
    assert grown < 32, f"agent process peak RSS grew by {grown:.0f} MB from the skill's stderr"


def test_sbx2_2_no_state_survives_a_sandbox_run_through_the_kernel_keyring():
    """MED. The sandbox keeps the agent's session keyring (keyrings are not namespaced by user/mount/pid/ipc
    namespaces and there is no seccomp filter / no keyctl(JOIN_SESSION_KEYRING) before exec). One skill run
    add_key()s into it, a later, separate sandbox reads the value back: a persistent store and a covert channel
    between skills outside the broker, and read access to whatever the VM user keeps in that keyring."""
    try:
        put = drive("key_put", 777)
        got = drive("key_get")
        assert not isinstance(put["result"].get("add_key"), int), "a skill could add a key to the agent's session keyring"
        assert got["result"].get("search") != "FOUND", "a later sandbox read back what an earlier one stored"
    finally:
        drive("key_del")


def test_sbx2_3_vsock_is_closed_for_skills():
    """MED/LOW. AF_VSOCK is not covered by the network namespace: the skill can open vsock sockets, its connect()
    to the hypervisor host (CID 2) is answered by the host (ECONNRESET = delivered, no listener on the ports
    tried; ENODEV for a CID that does not exist), and it can bind+listen on a vsock port the host could connect
    to. "No network ... its only channel out is the JSON-lines pipe" does not hold for this family, and the
    self-test's `network` property never tries it."""
    net = drive("probe")["result"]["net"]
    assert net["vsock_socket"] != "OK", "socket(AF_VSOCK) succeeded inside the skill sandbox"
    assert net["vsock_listen"] != "LISTENING", "the skill can listen on a vsock port"
    assert "ECONNRESET" not in net["vsock_host_22"], "connect() to the hypervisor host reached it"


def test_sbx2_4_a_run_killed_by_the_wall_clock_is_not_ok():
    """LOW/MED. SkillRun.ok = claimed_ok and not violations: the exit code is ignored once a result line arrived.
    A skill that reports success and keeps running until the monitor kills it (exit 124, timed_out=True) -- or is
    OOM-killed -- is still ok=True, and holds the caller for the whole wall-clock limit."""
    out = drive("linger_after_result", 0, wall=2.0)
    assert out["timed_out"] and out["exit_code"] == 124
    assert not out["ok"], "a skill run that hit the wall-clock limit is reported ok"


def test_sbx2_5_refused_requests_do_not_accumulate_megabytes_in_the_broker_log():
    """LOW. Broker._refuse() keeps the complete args of every refused request; a line may be ~1 MB and 1000
    messages are allowed, so one run can pin ~1 GB in the agent (SkillRun.actions, and whatever persists it).
    60 x 0.9 MB here."""
    out = drive("refused_flood", 900_000)
    assert out["broker_log_json_bytes"] < 2_000_000, f"{out['broker_log_json_bytes']} bytes of refused arguments retained"


@pytest.mark.skipif(sys.platform != "darwin" or not shutil.which("colima"), reason="runs from macOS with the Colima VM")
def test_sbx2_6_run_sh_passes_a_tilde_argument_unchanged():
    """LOW. run.sh quotes arguments with macOS bash 3.2's printf %q, which leaves '~' unquoted; the VM's bash
    then tilde-expands it. Not command injection ($(), ;, quotes, newlines all survive), but an argument is
    silently rewritten (e.g. a path or regex argument starting with ~)."""
    env = dict(os.environ, SWM_VM_FORWARD="")
    if subprocess.run(["colima", "status"], capture_output=True).returncode != 0:
        pytest.skip("VM not running")
    p = subprocess.run([os.path.join(ROOT, "scripts/vm/run.sh"), "python", "-c", "import sys;print(sys.argv[1])", "~"],
                       capture_output=True, text=True, timeout=120, env=env)
    assert p.stdout.strip().splitlines()[-1] == "~"
