"""Review M3_E11v3_REVIEW (C6-ISO-5): the E11/v3 bound "held <= 16 x floor(B/16) <= B at every instant" assumes a
slot cannot hold blocks beyond its size once fallocate is denied. On a filesystem with speculative end-of-file
preallocation (the overlay upper filesystem of this host behaves like XFS) ordinary appends allocate up to about
twice the size: a learner that appends to its 16 slots up to RLIMIT_FSIZE holds about 2 x B and the watchdog stops it
(measured 29-31 MiB at B = 16 MiB), although it never wrote more than its declared capacity.

`test_appending_learner_holds_at_most_the_budget` states the property the mechanism claims. Where the jail's
filesystem preallocates beyond EOF it is an expected failure with strict=True, so the fix (e.g. an extent-size hint
on every slot, or RLIMIT_FSIZE = B/32) turns it into an unexpected pass that must be acknowledged by removing the
marker. On a filesystem without speculative preallocation it runs as a plain test.

C6-ISO-5 fix (WS-O, c6/iso4): every slot has a one-block extent-size hint, and RLIMIT_FSIZE leaves room for the slot's
extent map (`crucible6.iso.slots`). The marker is removed. Two edits to the test, both stated here:
- the learner's declared capacity is 16 x RLIMIT_FSIZE (the comment on that assertion), which is now B minus the
  extent-map reserve (3 blocks per slot at B = 16 MiB) instead of B itself;
- the cores are the run's own CPUs (the launcher now refuses cores outside the orchestrator's affinity).
`_fs_preallocates` still reports whether the filesystem preallocates without the hint: here it does."""
import os
import tempfile
import threading
import time

import pytest

from crucible6.iso import fs, launcher, quota
from crucible6.iso.launcher import Cluster, RoleError

pytestmark = pytest.mark.skipif(not fs.available()[0], reason=f"the jail cannot run here: {fs.available()[1]}")
CORES = sorted(os.sched_getaffinity(0))[:8]            # the run's own CPUs
MiB = 1 << 20
BUDGET = 16 * MiB

LEARNER = b'''
import os
def append_fill(env=None, chunk=65536):
    """Ordinary appends, round robin over the 16 slots (open, append one chunk, close), up to the size limit: a
    learner filling its declared capacity, e.g. 16 append-only logs or checkpoint streams."""
    slots = sorted(x for x in os.listdir(".") if x.startswith("slot-"))
    full = set()
    while len(full) < len(slots):
        for s in slots:
            if s in full:
                continue
            try:
                with open(s, "ab") as fh:
                    fh.write(b"\\1" * chunk)
            except OSError:
                full.add(s)
    return {"data": sum(os.lstat(s).st_size for s in slots)}
'''


def _fs_preallocates(limit: int = MiB, chunk: int = 65536) -> bool:
    """True when appends on the jail's filesystem allocate blocks beyond the file size (speculative preallocation)."""
    os.makedirs(fs.BASE, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=fs.BASE, prefix="review-prealloc-") as d:
        p = os.path.join(d, "f")
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            mx = 0
            while os.fstat(fd).st_size < limit:
                os.write(fd, b"\1" * chunk)
                mx = max(mx, os.fstat(fd).st_blocks * 512)
        finally:
            os.close(fd)
    return mx > limit


PREALLOC = fs.available()[0] and _fs_preallocates()


def test_appending_learner_holds_at_most_the_budget():
    with Cluster(cores=CORES, disk_budget=BUDGET) as c:
        fsize = c.slot_geometry()["fsize"]                       # RLIMIT_FSIZE of each slot
        h = c.start_learner(code_dirs=[fs.code_tree("review_prealloc", {"review_prealloc.py": LEARNER})])
        stop, peak = threading.Event(), [0]

        def sample():
            while not stop.is_set():
                peak[0] = max(peak[0], quota.held(h.work, h.pid if h.alive() else None, h.proc_uid, 10 ** 6)[0])
                stop.wait(0.005)
        th = threading.Thread(target=sample, daemon=True)
        th.start()
        try:
            out = h.call("review_prealloc:append_fill", {}, timeout=300)
        except RoleError as e:
            out = {"error": str(e)}
        time.sleep(0.2)
        stop.set()
        th.join(10)
        assert h.stopped is None, h.stopped                      # a learner using its declared capacity is not stopped
        assert out.get("data") == launcher.LEARNER_SLOTS * fsize, out   # 16 slots x RLIMIT_FSIZE, nothing more
        assert peak[0] <= launcher.LEARNER_SLOTS * (BUDGET // launcher.LEARNER_SLOTS), peak[0]
