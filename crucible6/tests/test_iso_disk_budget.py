"""C6-ISO-2 (review R-E11-2): the orchestrator holds every jailed learner to a disk budget. A learner that writes past
it - in named files, or in files it unlinks and keeps open - is stopped and the stop is recorded; a learner under it
is not."""
import json
import os
import time

import pytest

from crucible6.iso import fs
from crucible6.iso.e11 import attack_dir
from crucible6.iso.launcher import Cluster, RoleError

pytestmark = pytest.mark.skipif(not fs.available()[0], reason=f"the jail cannot run here: {fs.available()[1]}")
CORES = [96, 97, 98, 99]
MiB = 1 << 20


def test_a_learner_over_its_disk_budget_is_stopped_and_one_under_it_is_not():
    budget = 16 * MiB
    with Cluster(cores=CORES, disk_budget=budget) as c:
        adir = attack_dir()
        ok = c.start_learner(code_dirs=[adir])
        r = ok.call("c6attack:fill", {"mb": 6})
        assert r["wrote_mb"] == 6 and ok.alive() and ok.stopped is None
        assert ok.call("c6attack:ping")["alive"]
        time.sleep(0.5)                                          # a few watchdog polls
        assert ok.watchdog.peak >= 6 * MiB and ok.alive()

        for deleted in (False, True):
            hog = c.start_learner(code_dirs=[adir])
            with pytest.raises(RoleError, match="disk budget exceeded"):
                hog.call("c6attack:fill", {"mb": 96, "deleted": deleted}, timeout=120)
            st = hog.stopped
            assert st and st["bytes"] > budget and st["uid"] == hog.proc_uid, st
            assert st["bytes"] < budget + 8 * MiB, st              # stopped within a few polls of the budget
            assert not hog.alive() and os.listdir(hog.work) == []
        assert ok.alive()                                        # the learner under its budget is untouched
        with open(os.path.join(c.run_dir, "watchdog.jsonl")) as fh:
            events = [json.loads(line) for line in fh]
        assert len(events) == 2 and all(e["reason"] == "disk budget exceeded" for e in events), events


def test_a_single_file_cannot_outgrow_the_budget_between_polls():
    with Cluster(cores=CORES, disk_budget=4 * MiB) as c:
        ln = c.start_learner(code_dirs=[attack_dir()])
        with pytest.raises(RoleError, match="File too large|EFBIG|disk budget"):
            ln.call("c6attack:fill", {"mb": 8, "chunk_mb": 8}, timeout=60)


def test_a_deleted_file_kept_alive_by_a_mapping_alone_stops_the_learner():
    with Cluster(cores=CORES, disk_budget=64 * MiB) as c:
        ln = c.start_learner(code_dirs=[attack_dir()])
        with pytest.raises(RoleError, match="memory mapping"):
            ln.call("c6attack:mapped_deleted", {"mb": 2, "hold_s": 5}, timeout=60)
        assert ln.stopped and not ln.alive()
