"""Proposed E11/v6.1 C22' (docs/status/O.json `proposed_criteria_v6_1`): jail-directory hygiene attributed to the run.

E11/v6 C22 failed at 134aaae8a on entries of another session's concurrent test suite. These tests show the run
journal, the attribution rules, the positive control (one plant per rule) and the concurrency control (an unrelated
process keeping per-run entries in the shared directory), as development runs."""
import json
import os
import shutil
import tempfile

import pytest

from crucible6.iso import e11, fs, hygiene
from crucible6.iso.launcher import Cluster, role_env

pytestmark = pytest.mark.skipif(not fs.available()[0], reason=f"the jail cannot run here: {fs.available()[1]}")
CORES = sorted(os.sched_getaffinity(0))[:4]


@pytest.fixture
def journal():
    j = hygiene.Journal()
    try:
        yield j
    finally:
        j.close()


def test_roles_never_inherit_the_journal(journal):
    assert fs.JOURNAL_ENV in os.environ
    assert fs.JOURNAL_ENV not in role_env("/x")


def test_a_cluster_journals_what_it_creates_and_removes(journal):
    with Cluster(cores=CORES) as c:
        run_dir = os.path.basename(c.run_dir)
        sim, _ = c.start_simulator(n_channels=1)
        work = os.path.basename(sim.work)
    recs = journal.records()
    created = {r["entry"] for r in recs if r["op"] == "create"}
    removed = {r["entry"] for r in recs if r["op"] == "remove" and r["gone"]}
    assert {run_dir, work} <= created and {run_dir, work} <= removed
    assert any(r["op"] == "claim" for r in recs) and any(r["op"] == "release" for r in recs)
    a = hygiene.attribute(recs, journal.root_pid)
    assert not a["run_left"], a["run_left"]


def test_each_attribution_rule_catches_a_leak(journal):
    present = fs.per_run_dir("evaluator-")
    gone = fs.per_run_dir("inproc-")
    shutil.rmtree(gone)                                # deleted by someone else's sweep: still the run's leak
    uid = fs.claim_uid("simulator")
    owned = tempfile.mkdtemp(prefix="simulator-", dir=fs.base())
    os.chown(owned, uid, uid)
    try:
        a = hygiene.attribute(journal.records(), journal.root_pid)
        why = {x["entry"]: x["why"] for x in a["run_left"]}
        assert why[os.path.basename(present)] == ["journal: created by the run, present"]
        assert why[os.path.basename(gone)] == ["journal: created by the run, never removed by it"]
        assert why[os.path.basename(owned)] == ["uid claim: claimed by a process of the run"]
        fs.release_uid(uid)
        a = hygiene.attribute(journal.records(), journal.root_pid)
        assert [x["why"] for x in a["run_left"] if x["entry"] == os.path.basename(owned)] == \
            [["uid claim: claimed by the run, released"]]
    finally:
        fs.remove_per_run(present)
        shutil.rmtree(owned, ignore_errors=True)
        fs.release_uid(uid)


def test_an_unrelated_process_does_not_count_and_the_controls_hold(journal):
    before = os.listdir(fs.base())
    foreign = hygiene.ForeignJailUser(every_s=0.2)
    info = foreign.start()
    try:
        with Cluster(cores=CORES) as c:                # the run's own entries, created and removed
            c.start_simulator(n_channels=1)
        d = json.loads(json.dumps(hygiene.measure(before, journal, foreign)))       # as the raw file holds it
    finally:
        stop = foreign.stop()
    r = e11.check_c22v61(d)
    assert r["concurrency_control_ok"], r["concurrency_control"]
    assert set(info["entries"]) <= set(d["window_rule_v6"])           # the E11/v6 rule would have failed
    assert r["positive_control_ok"], d["positive_control"]
    assert not r["run_left"] and r["pass"], r
    assert stop.get("done") and not stop.get("left"), stop
    assert not any(os.path.lexists(os.path.join(fs.base(), e)) for e in info["entries"])
    assert not any(os.path.lexists(os.path.join(fs.base(), e)) for e in d["positive_control"]["plants"].values())


def test_check_fails_when_the_run_leaks():
    d = {"run": {"run_left": [{"entry": "orchestrator-x", "why": ["journal: created by the run, present"]}],
                 "foreign_present": [], "journal": {}},
         "window_rule_v6": ["orchestrator-x", "inproc-f"],
         "positive_control": {"plants": {}, "found": {"a": ["x"], "b": ["x"], "c": ["x"], "d": ["x"]}, "extra": [],
                              "removed_after": True, "claim_released": True},
         "concurrency_control": {"entries": ["inproc-f"], "pid_alive": True, "pid_outside_run_tree": True,
                                 "present_at_measurement": ["inproc-f"], "listed_by_window_rule_v6": ["inproc-f"],
                                 "attributed_to_run": []},
         "sweep": {"base_bytes": 0}, "cap": fs.BASE_CACHE_BYTES}
    assert not e11.check_c22v61(d)["pass"]
    d["run"]["run_left"] = []
    assert e11.check_c22v61(d)["pass"]
    d["concurrency_control"]["attributed_to_run"] = ["inproc-f"]
    assert not e11.check_c22v61(d)["pass"]
    d["concurrency_control"]["attributed_to_run"] = []
    d["positive_control"]["found"]["b"] = None
    assert not e11.check_c22v61(d)["pass"]


def test_a_dropped_verifier_channel_keeps_no_request():
    """C19 (c) under load (found by the E11/v6.1 development check): a reader blocked on a full inbox completed its
    put when drop() drained the queue, leaving one request pending on the dead channel for good (4 of 5 trials
    before the fix)."""
    import socket
    import threading
    import time

    from crucible6.iso import verifier
    from crucible6_client import frames
    for _ in range(5):
        a, b = socket.socketpair()
        ch = verifier._Channel(0, a, 1 << 20, threading.Event())
        for i in range(verifier.IN_MAX + 2):             # nobody serves: the reader blocks on the full inbox
            b.sendall(frames.encode({"op": "submit", "seq": i}, {}))
        t0 = time.monotonic()
        while ch.inbox.qsize() < verifier.IN_MAX and time.monotonic() - t0 < 10:
            time.sleep(0.01)
        time.sleep(0.2)
        ch.drop("test")
        time.sleep(1.0)                                  # the reader's late put, then its own drain
        assert ch.dead and ch.inbox.qsize() == 0 and ch.out_bytes == 0
        b.close()
