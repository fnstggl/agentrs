"""Audit round 2, item 7: properties the self-test does not cover that were attacked and HELD (these pass).
Run inside the VM (see test_audit2_sandbox.py)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audit2_sbx_util import drive  # noqa: E402


@pytest.fixture(scope="module")
def probe():
    return drive("probe")["result"]


def test_no_host_tree_no_procfs(probe):
    assert probe["root"] == ["bin", "dev", "etc", "lib", "sbin", "skill", "tmp", "usr", "work"]
    assert not any(probe["exists"][p] for p in ("/proc", "/sys", "/Users", "/home", "/run", "/var", "/mnt", "/dev/vsock"))


def test_only_stdio_and_the_two_broker_pipes_are_open(probe):
    kinds = probe["fds"]
    assert set(kinds) <= {"0", "1", "2", "3", "4", "5", "6"} and "dir" not in kinds.values() and "reg" not in kinds.values()
    assert sum(1 for k in kinds.values() if k == "fifo") == 3            # stderr + the two broker pipes


def test_ip_network_closed_including_gateway_linklocal_v6_dns(probe):
    net = probe["net"]
    for k in ("v4_gateway_22", "v4_host_lima", "v4_linklocal_meta", "v6_global", "v6_linklocal", "udp_dns_gateway"):
        assert "ENETUNREACH" in str(net[k]), (k, net[k])
    assert net["raw_icmp"] == "ERR:EPERM" and net["packet"] == "ERR:EPERM" and net["ifaces"] == ["lo"]
    assert str(net["getaddrinfo"]).startswith("ERR")


def test_nested_user_namespace_gains_nothing(probe):
    ns = probe["nested"]
    assert ns["fork_before"]["made"] == 0 and ns["fork_after_userns"]["made"] == 0      # RLIMIT_NPROC holds
    for k in ("mount_proc", "mount_sysfs", "mount_devtmpfs", "mount_9p", "remount_child_rw", "remount_usr_rw"):
        assert ns[k] == "ERR:EPERM", (k, ns[k])
    assert all(v == "ERR:EPERM" for k, v in ns.items() if k.startswith("mount_virtiofs:"))
    assert ns["open_child_for_write"] == "ERR:EROFS" and ns["create_in_usr"] == "ERR:EROFS"
    assert not ns.get("cgroup_memory_max_visible") and not ns.get("cgroup_pids_max_visible")
    assert "ENETUNREACH" in ns["v4_gateway_after"] and ns["root_after"] == probe["root"]


def test_no_ptrace_or_memory_read_of_the_sandbox_init(probe):
    assert probe["proc"]["ptrace_attach_pid1"] == "ERR:EPERM" and probe["proc"]["process_vm_readv_pid1"] == "ERR:EPERM"


def test_frozen_or_forged_runs_do_not_execute_actions():
    out = drive("forge_calls_after_result")
    assert out["executed"] == [] and out["broker_log_entries"] == 0
