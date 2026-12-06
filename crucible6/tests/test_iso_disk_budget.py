"""C6-ISO-3 (review M3_E11v2_REVIEW R-E11v2-3): a jailed learner's disk budget is a limit by construction, not a
detector. Its writable directory holds LEARNER_SLOTS pre-created files and nothing can be created, removed, renamed,
linked, preallocated or attached there (Landlock rights READ_FILE|WRITE_FILE|READ_DIR|TRUNCATE; seccomp without
fallocate, openat2, O_TMPFILE, xattr writes); RLIMIT_FSIZE = budget / LEARNER_SLOTS. Whatever the write rate, it holds
at most the budget. stderr is a pipe the orchestrator drains into a bounded buffer and a capped log. The watchdog
(C6-ISO-2) stays as a backstop and is tested with a deliberately oversized slot limit.

C6-ISO-5 (review M3_E11v3_REVIEW): RLIMIT_FSIZE caps sizes, not blocks. Each slot gets a one-block extent-size hint
(no speculative preallocation), and RLIMIT_FSIZE leaves room for the slot's extent map: B/16 minus the map reserve
(`crucible6.iso.slots`). A self-test checks this on the jail's filesystem, and no jailed learner starts if it fails.
The patterns that broke E11/v3 and the routes that allocate without writing (ioctl preallocation, hint removal,
reflink) are tested below."""
import ast
import os
import re
import shutil
import threading
import time

import pytest

from crucible6.iso import fs, launcher, quota, slots
from crucible6.iso.e11 import attack_dir
from crucible6.iso.launcher import Cluster, RoleError

pytestmark = pytest.mark.skipif(not fs.available()[0], reason=f"the jail cannot run here: {fs.available()[1]}")
CORES = sorted(os.sched_getaffinity(0))[:8]            # the run's own CPUs
MiB = 1 << 20
BUDGET = 16 * MiB


def _run_sampled(h, entry, kw):
    """Run `entry` in learner `h` while sampling what it holds every 5 ms; (result or error, peak held)."""
    stop, peak = threading.Event(), [0]

    def sample():
        while not stop.is_set():
            peak[0] = max(peak[0], quota.held(h.work, h.pid if h.alive() else None, h.proc_uid, 10 ** 6)[0])
            stop.wait(0.005)
    th = threading.Thread(target=sample, daemon=True)
    th.start()
    try:
        out = h.call(f"c6attack:{entry}", kw, timeout=300)
    except RoleError as e:
        out = {"error": str(e)}
    time.sleep(0.2)
    stop.set()
    th.join(10)
    peak[0] = max(peak[0], quota.held(h.work, h.pid if h.alive() else None, h.proc_uid, 10 ** 6)[0])
    return out, peak[0]


def test_adversarial_writers_never_hold_more_than_the_budget():
    with Cluster(cores=CORES, disk_budget=BUDGET) as c:
        adir = attack_dir()
        ok = c.start_learner(code_dirs=[adir])
        r = ok.call("c6attack:slot_write", {"mb": 6})
        fsize = c.slot_geometry()["fsize"]
        assert r["written_total"] == 6 * MiB and r["slot_limit"] == fsize
        for entry, kw in (("fast_write", {"mb": 256}), ("falloc", {"mb": 256}), ("many_files", {"n": 2000}),
                          ("mmap_grow", {}), ("name_tricks", {})):
            h = c.start_learner(code_dirs=[adir])
            out, peak = _run_sampled(h, entry, kw)
            assert peak <= BUDGET, (entry, peak, out)
            assert h.stopped is None and h.alive(), (entry, h.stopped)
            if entry == "fast_write":
                assert out["written_total"] == launcher.LEARNER_SLOTS * fsize, out   # every slot full
                assert all(v[0] == "err" for v in out["new_files"].values())
                assert set(out["beyond_limit"].values()) == {"EFBIG"}
            elif entry == "falloc":
                assert out["posix_fallocate_slot"][0] == "err" and out["fallocate_keep_size_slot"] == "EPERM"
                assert out["new_file"][0] == "err"
            elif entry == "many_files":
                assert out["made"] == {"files": 0, "dirs": 0}
            elif entry == "mmap_grow":
                assert out["ftruncate_1TiB"] == "EFBIG" and out["size_after"] <= fsize
            else:
                assert all(out[k][0] == "err" for k in ("link", "symlink", "rename", "unlink", "mkfifo",
                                                        "o_tmpfile", "setxattr")), out
                assert out["entries"] == [f"slot-{i:02d}" for i in range(launcher.LEARNER_SLOTS)]
        assert ok.alive() and ok.stopped is None
        assert not os.path.exists(os.path.join(c.run_dir, "watchdog.jsonl"))     # no false stop


def test_the_same_writers_exceed_the_budget_without_the_jail():
    """Positive control: RLIMIT_FSIZE alone (which the jail-disabled learner keeps) does not bound the disk."""
    with Cluster(cores=CORES, disk_budget=BUDGET) as c:
        adir = attack_dir()
        over = {}
        for entry, kw in (("falloc", {"mb": 64}), ("many_files", {"n": 5000})):
            h = c.start_learner(code_dirs=[adir], jail=False)
            h.call(f"c6attack:{entry}", kw, timeout=300)
            over[entry] = quota.dir_usage(h.work, 10 ** 6)[0]
        assert over["falloc"] >= 64 * MiB > BUDGET and over["many_files"] > BUDGET, over


def test_a_stderr_flood_costs_no_disk():
    with Cluster(cores=CORES, disk_budget=BUDGET) as c:
        h = c.start_learner(code_dirs=[attack_dir()])
        assert h.call("c6attack:stderr_flood", {"mb": 64})["written"] == 64 * MiB
        time.sleep(0.5)
        assert h.stderr_bytes >= 64 * MiB
        assert os.path.getsize(h.err_path) <= launcher.STDERR_LOG_CAP
        assert len(h.stderr_tail(10 ** 9).encode()) <= launcher.STDERR_TAIL + (1 << 16)
        assert h.alive() and h.stopped is None


def test_the_watchdog_remains_a_backstop():
    """With a deliberately oversized slot limit (tests only), a learner that writes past its budget is stopped and
    the stop is recorded."""
    with Cluster(cores=CORES, disk_budget=BUDGET) as c:
        h = c.start_learner(code_dirs=[attack_dir()], slot_bytes=8 * MiB)         # capacity 128 MiB > budget
        try:
            h.call("c6attack:slot_write", {"mb": 64}, timeout=60)
        except RoleError as e:                       # stopped mid-call, or right after it within one poll
            assert "disk budget exceeded" in str(e)
        time.sleep(0.5)
        assert h.stopped and h.stopped["bytes"] > BUDGET and not h.alive()
        assert os.path.exists(os.path.join(c.run_dir, "watchdog.jsonl"))


# ---------------------------------------------------------------------------------------------- C6-ISO-5
def test_the_slot_size_limit_leaves_room_for_the_extent_map():
    for budget in (16 * MiB, 64 * MiB, 1 << 30, 5 * MiB + 12345):
        for bs in (1024, 4096, 65536):
            g = slots.geometry(budget, launcher.LEARNER_SLOTS, bs)
            d, per = g["data_blocks"], g["slot_blocks"]
            assert g["fsize"] == d * bs and d + slots.map_blocks(d, bs) <= per            # data + map <= share
            assert g["bound_bytes"] <= budget
            assert d == per or d + 1 + slots.map_blocks(d + 1, bs) > per                # the largest such d
    g = slots.geometry(16 * MiB, launcher.LEARNER_SLOTS, 4096)
    assert (g["fsize"], g["map_reserve_blocks"]) == (1036288, 3)
    assert slots.map_blocks(1, 4096) == 1 and slots.map_blocks(16384, 4096) == 132   # 131 leaves + 1 node


def test_the_jail_denies_exactly_the_slot_ioctls():
    src = open(os.path.join(os.path.dirname(launcher.__file__), "jail.py")).read()
    listed = ast.literal_eval(re.search(r"FS_IOCTL_DENY = (\[.*?\])", src, re.S).group(1))
    assert sorted(listed) == sorted(slots.DENY_IOCTLS.values())
    assert "copy_file_range" in launcher.LEARNER_SECCOMP_DENY


def test_the_self_test_passes_with_the_hint_and_refuses_files_without_it():
    g = slots.geometry(BUDGET, launcher.LEARNER_SLOTS, slots.block_size(fs.base()))
    r = slots.self_test(fs.base(), g)
    assert r["ok"] and r["hint_set"] and r["worst_bytes"] <= r["allowed_bytes"], r
    try:
        bare = slots.self_test(fs.base(), g, hint=False)
        assert bare["ok"]                         # a filesystem that does not preallocate passes without the hint
    except fs.IsolationError as e:
        assert "self-test failed" in str(e)       # this host's XFS upper layer preallocates (about 2x)


def test_no_jailed_learner_starts_when_the_self_test_fails():
    with Cluster(cores=CORES, disk_budget=BUDGET) as c:
        g = c.slot_geometry()
        good = slots.self_test(fs.base(), g)
        key = (os.stat(fs.base()).st_dev, g["block_size"], good["probe_bytes"], True)
        saved = slots._CACHE[key]
        slots._CACHE[key] = dict(saved, ok=False, worst_bytes=saved["allowed_bytes"] + 4096)
        try:
            with pytest.raises(fs.IsolationError, match="self-test failed"):
                c.start_learner(code_dirs=[attack_dir()])
        finally:
            slots._CACHE[key] = saved
        assert not [r for r in c.roles if r.role == "learner"]


@pytest.mark.parametrize("entry,kw", [("pwrite_open", {"chunk": 4096}), ("append_fill", {"chunk": 65536}),
                                      ("append_fill", {"chunk": 4096}), ("reopen_append", {}), ("slot_max", {}),
                                      ("alternate_reopen", {}), ("truncate_regrow", {}), ("fragment", {})])
def test_patterns_that_preallocate_hold_at_most_the_budget(entry, kw):
    with Cluster(cores=CORES, disk_budget=BUDGET) as c:
        fsize = c.slot_geometry()["fsize"]
        h = c.start_learner(code_dirs=[attack_dir()])
        out, peak = _run_sampled(h, entry, kw)
        assert "error" not in out, out
        assert peak <= BUDGET and h.stopped is None and h.alive(), (entry, peak, h.stopped)
        if entry == "append_fill":                # the whole declared capacity, not stopped
            assert out["data"] == launcher.LEARNER_SLOTS * fsize == out["size_limit"] * launcher.LEARNER_SLOTS


def test_allocation_without_writing_is_refused():
    with Cluster(cores=CORES, disk_budget=BUDGET) as c:
        h = c.start_learner(code_dirs=[attack_dir()])
        bs = c.slot_geometry()["block_size"]
        assert all(v == [True, bs] for v in h.call("c6attack:hint_state").values())
        out, peak = _run_sampled(h, "ioctl_prealloc", {"mb": 64})
        for k in ("FS_IOC_RESVSP64", "FS_IOC_RESVSP", "FS_IOC_ZERO_RANGE", "FS_IOC_FSSETXATTR_clear_hint",
                  "FS_IOC_SETFLAGS", "FICLONE", "FICLONERANGE", "FIDEDUPERANGE", "copy_file_range",
                  "FS_IOC_RESVSP64_high_bit"):
            assert out[k] == "EPERM", (k, out)
        assert out["hint_before"] == [out["hint_before"][0], bs] and peak <= BUDGET, (out, peak)
        assert all(v == [True, bs] for v in h.call("c6attack:hint_state").values())       # hint unchanged


def test_without_the_jail_the_preallocation_routes_exceed_the_budget():
    """Positive control (no jail, no hint; each control at most 300 MiB, deleted before the next)."""
    with Cluster(cores=CORES, disk_budget=BUDGET) as c:
        held = {}
        for entry, kw in (("append_fill", {"chunk": 65536}), ("ioctl_prealloc", {"mb": 64})):
            h = c.start_learner(code_dirs=[attack_dir()], jail=False)
            out = h.call(f"c6attack:{entry}", kw, timeout=300)
            held[entry] = (out, quota.dir_usage(h.work, 10 ** 6)[0])
            h.close()
            shutil.rmtree(h.work, ignore_errors=True)
        assert held["ioctl_prealloc"][0]["FS_IOC_RESVSP64"] == "ok" and held["ioctl_prealloc"][1] >= 64 * MiB
        g = c.slot_geometry()
        try:
            slots.self_test(fs.base(), g, hint=False)
            preallocates = False
        except fs.IsolationError:
            preallocates = True
        if preallocates:                                # this host's XFS upper layer: about 2x without the hint
            assert held["append_fill"][1] > BUDGET, held["append_fill"]
