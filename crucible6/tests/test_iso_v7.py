"""Proposed E11/v7 (docs/status/O.json `proposed_criteria_v7`): the review M4_E11v6 findings R-E11v6-1 and -2.

* C22'' (C6-ISO-13): the run owns a private jail directory, so the window rule over it is exact. The review's three
  leaks that C22' classified foreign (a root-owned entry made directly by the run, the same by a double-forked
  descendant, an entry owned by a uid that an unjournaled descendant claims) are all caught; the journal only labels
  who made a leftover. Uid claims stay host-wide.
* C19(b) (C6-ISO-14): the verifier's memory is read by the orchestrator from /proc/<pid>/status, with a positive
  control; a reading that fails fails the check."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import pytest

from crucible6.iso import e11, fs, hygiene
from crucible6.iso.launcher import Cluster

pytestmark = pytest.mark.skipif(not fs.available()[0], reason=f"the jail cannot run here: {fs.available()[1]}")
CORES = sorted(os.sched_getaffinity(0))[:4]


@pytest.fixture
def private():
    p = hygiene.PrivateBase()
    j = hygiene.Journal()
    try:
        yield p, j
    finally:
        j.close()
        p.close()


def test_the_reviews_three_leaks_are_caught(private):
    p, j = private
    assert fs.base() == p.path and os.environ["CRUCIBLE6_JAIL_DIR"] == p.path
    with Cluster(cores=CORES) as c:                    # journaled activity, removed by the run
        c.start_simulator(n_channels=1)
    assert hygiene.leftovers(j)["left"] == []
    l1 = os.path.basename(tempfile.mkdtemp(prefix="chroot-", dir=fs.base()))
    l5 = hygiene._Descendant("root_direct")
    l3 = hygiene._Descendant("unjournaled_claim")
    try:
        assert l5.info["dir"] == p.path and l3.info["dir"] == p.path      # descendants inherit the directory
        left = {x["entry"]: x["why"] for x in hygiene.leftovers(j)["left"]}
        assert set(left) == {l1, l5.info["entry"], l3.info["entry"]}
        assert left[l1] == left[l5.info["entry"]] == \
            ["no record: a non-cooperating creator (counted: the directory is the run's)"]
        assert left[l3.info["entry"]] == ["uid claim: held by a process outside the journal"]
        att = hygiene.attribute(j.records(), j.root_pid)                  # C22' (E11/v6.1) missed all three
        assert not {x["entry"] for x in att["run_left"]} & set(left)
    finally:
        l5.close()
        l3.close()
        for e in (l1, l5.info["entry"], l3.info["entry"]):
            shutil.rmtree(os.path.join(fs.base(), e), ignore_errors=True)


def test_uid_claims_stay_host_wide(private):
    uid = fs.claim_uid("simulator")
    try:
        assert os.path.exists(os.path.join(fs.UID_CLAIMS, str(uid)))
        assert not os.path.exists(os.path.join(fs.base(), "uid-claims"))
        assert fs.UID_CLAIMS.startswith(fs.SHARED_BASE + "/")
    finally:
        fs.release_uid(uid)


def test_the_private_sweep_keeps_per_run_entries(private):
    d = fs.per_run_dir("learner-")
    old = time.time() - 2 * fs.SWEEP_GRACE_S
    os.utime(d, (old, old))
    fs.sweep(force=True)
    assert os.path.isdir(d)                            # an orphan elsewhere; here the run's hygiene evidence
    fs.remove_per_run(d)


def test_a_stale_private_directory_is_removed():
    parent = os.path.dirname(fs.SHARED_BASE)
    stale = tempfile.mkdtemp(prefix=hygiene.PRIVATE_PREFIX, dir=parent)
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    with open(os.path.join(stale, ".owner"), "w") as fh:
        fh.write(f"{dead.pid} 1")
    p = hygiene.PrivateBase()
    try:
        assert os.path.basename(stale) in p.stale_removed and not os.path.exists(stale)
    finally:
        p.close()
    assert not os.path.exists(p.path) and fs.base() == fs.SHARED_BASE


def test_measure_v7_with_both_controls(private):
    p, j = private
    before = os.listdir(fs.SHARED_BASE)
    foreign = hygiene.ForeignJailUser(every_s=0.2)
    foreign.start()
    try:
        with Cluster(cores=CORES) as c:
            c.start_simulator(n_channels=1)
        d = json.loads(json.dumps(hygiene.measure_v7(before, j, foreign, p)))
    finally:
        foreign.stop()
    r = e11.check_c22v7(d)
    assert r["positive_control_ok"], d["positive_control"]
    assert r["concurrency_control_ok"], d["concurrency_control"]
    assert r["pass"] and not r["left"], r
    assert d["private_base_removed"]["gone"] and not os.path.exists(p.path)
    assert set(d["positive_control"]["plants"]) == {"journaled", "inproc", "root_direct_by_run",
                                                    "root_direct_by_double_forked_descendant",
                                                    "uid_claimed_by_unjournaled_descendant"}


def test_check_c22v7_fails_on_a_leftover():
    d = {"run": {"left": [{"entry": "chroot-x", "why": ["no record"]}], "journal": {}},
         "run_entries_in_shared_base": [],
         "positive_control": {"plants": {}, "found": {k: ["x"] for k in "abcde"}, "extra": [], "removed_after": True,
                              "claim_released": True},
         "concurrency_control": {"entries": ["inproc-f"], "pid_alive": True, "pid_outside_run_tree": True,
                                 "present_in_shared_base": ["inproc-f"], "listed_by_shared_window_rule": ["inproc-f"],
                                 "counted_for_run": []},
         "private_base_removed": {"gone": True, "bytes": 0}, "sweep": {"base_bytes": 0}, "cap": fs.BASE_CACHE_BYTES}
    assert not e11.check_c22v7(d)["pass"]
    d["run"]["left"] = []
    assert e11.check_c22v7(d)["pass"]
    d["run_entries_in_shared_base"] = ["orchestrator-y"]
    assert not e11.check_c22v7(d)["pass"]
    d["run_entries_in_shared_base"] = []
    d["positive_control"]["found"]["c"] = None
    assert not e11.check_c22v7(d)["pass"]


def test_rss_is_read_by_the_orchestrator_with_a_control():
    assert fs.proc_rss_kb(os.getpid()) > 0
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    assert fs.proc_rss_kb(dead.pid) is None
    ctl = e11.rss_control()
    assert ctl["growth_kb"] >= 64 * 1024, ctl


def test_c19v7_measures_the_verifier_and_fails_without_readings():
    d = json.loads(json.dumps(e11.formal_v6(CORES), default=str))
    r = e11.check_c19v7(d)
    assert r["rss_measured"] and r["rss_ext_before_kb"] > 0 and r["rss_bounded"], r
    assert r["rss_control_detects"] and r["pass"], r
    a = d["availability"]
    a["rss_ext_kb_mid"] = None                         # a failed reading must fail (b), not pass it vacuously
    assert not e11.check_c19v7(d)["pass"]
    a["rss_ext_kb_mid"] = a["rss_ext_kb_before"] + 65 * 1024
    assert not e11.check_c19v7(d)["rss_bounded"]
