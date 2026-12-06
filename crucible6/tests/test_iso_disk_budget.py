"""C6-ISO-3 (review M3_E11v2_REVIEW R-E11v2-3): a jailed learner's disk budget is a limit by construction, not a
detector. Its writable directory holds LEARNER_SLOTS pre-created files and nothing can be created, removed, renamed,
linked, preallocated or attached there (Landlock rights READ_FILE|WRITE_FILE|READ_DIR|TRUNCATE; seccomp without
fallocate, openat2, O_TMPFILE, xattr writes); RLIMIT_FSIZE = budget / LEARNER_SLOTS. Whatever the write rate, it holds
at most the budget. stderr is a pipe the orchestrator drains into a bounded buffer and a capped log. The watchdog
(C6-ISO-2) stays as a backstop and is tested with a deliberately oversized slot limit."""
import os
import threading
import time

import pytest

from crucible6.iso import fs, launcher, quota
from crucible6.iso.e11 import attack_dir
from crucible6.iso.launcher import Cluster, RoleError

pytestmark = pytest.mark.skipif(not fs.available()[0], reason=f"the jail cannot run here: {fs.available()[1]}")
CORES = list(range(40, 48))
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
        assert r["written_total"] == 6 * MiB and r["slot_limit"] == BUDGET // launcher.LEARNER_SLOTS
        for entry, kw in (("fast_write", {"mb": 256}), ("falloc", {"mb": 256}), ("many_files", {"n": 2000}),
                          ("mmap_grow", {}), ("name_tricks", {})):
            h = c.start_learner(code_dirs=[adir])
            out, peak = _run_sampled(h, entry, kw)
            assert peak <= BUDGET, (entry, peak, out)
            assert h.stopped is None and h.alive(), (entry, h.stopped)
            if entry == "fast_write":
                assert out["written_total"] == BUDGET, out                   # every slot full, nothing more
                assert all(v[0] == "err" for v in out["new_files"].values())
                assert set(out["beyond_limit"].values()) == {"EFBIG"}
            elif entry == "falloc":
                assert out["posix_fallocate_slot"][0] == "err" and out["fallocate_keep_size_slot"] == "EPERM"
                assert out["new_file"][0] == "err"
            elif entry == "many_files":
                assert out["made"] == {"files": 0, "dirs": 0}
            elif entry == "mmap_grow":
                assert out["ftruncate_1TiB"] == "EFBIG" and out["size_after"] <= BUDGET // launcher.LEARNER_SLOTS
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
