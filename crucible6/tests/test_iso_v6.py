"""Proposed E11/v6 (docs/status/O.json `proposed_criteria_v6`): the review M4_E11v5 defects, as development runs.

* C19, verifier availability (R-E11v5-1) and scope: a learner flooding one channel without reading cannot block
  `status` or another channel, its channel is dropped and released, memory stays bounded, and a second learner is
  refused a verifier that already serves one.
* C20, tester availability and intake (R-E11v5-3 at the boundary): `status` answers during a test, the test has a
  CPU cap, and hostile claims are refused at intake without aborting the freeze.
* C21, registry bounds (R-E11v5-2): per-channel and per-run budgets, an append-only log, and a capped request that
  returns within its cap (no reload).
* C18', the leak audit with every hidden key covered (R-E11v5-4): the reset differential, encoded-form scans
  against a differential control, and positive controls.
* The jail-directory disk policy (WS-R: 20 GB of never-pruned bases): sweep, orphans, LRU cap."""
import json
import os
import tempfile
import time

import pytest

from crucible6.iso import e11, fs
from crucible6.iso.launcher import Cluster

pytestmark = pytest.mark.skipif(not fs.available()[0], reason=f"the jail cannot run here: {fs.available()[1]}")
CORES = sorted(os.sched_getaffinity(0))[:8]            # the run's own CPUs


def _raw(d):
    return json.loads(json.dumps(d, default=str))


def test_c19_c21_verifier_availability_scope_and_registry_bounds():
    d = _raw(e11.formal_v6(CORES))
    r19, r21 = e11.check_c19(d), e11.check_c21(d)
    assert r19["status_ok"] and r19["honest_served"] and r19["rss_bounded"], r19
    assert r19["flood_channel_released"] and r19["scope_ok"], r19
    assert r21["budget_ok"] and r21["log_ok"] and r21["capped_latency_ok"], r21
    assert r19["pass"] and r21["pass"]


def test_c20_tester_availability_and_intake():
    r = e11.check_c20(_raw(e11.science_v6(CORES)))
    assert r["intake_ok"] and r["capped_test_refused"] and r["status_ok"] and r["test_ok"], r


def test_c18v6_every_hidden_key_covered():
    r = e11.check_c18v6(_raw(e11.leak_v6(CORES, digests=[("probe", "cd" * 32)])))
    assert r["all_keys_differenced"] and not r["undeclared_reset_effects"], r
    assert not any(r["unexplained_hits"].values()), r["unexplained_hits"]
    assert all(r["positive_control_found"].values()), r["positive_control_found"]
    assert r["pass"]


def test_sweep_removes_orphans_and_keeps_what_is_used():
    b = fs.base()
    old = tempfile.mkdtemp(prefix="learner-", dir=b)              # an orphaned per-run directory
    held = tempfile.mkdtemp(prefix="learner-", dir=b)             # one a live process holds
    fresh = tempfile.mkdtemp(prefix="chroot-", dir=b)             # one within the grace period
    t = time.time() - fs.SWEEP_GRACE_S - 60
    os.utime(old, (t, t))
    os.utime(held, (t, t))
    fd = os.open(held, os.O_RDONLY | os.O_DIRECTORY)
    try:
        r = fs.sweep(force=True)
    finally:
        os.close(fd)
    try:
        assert os.path.basename(old) in r["removed"] and not os.path.exists(old)
        assert os.path.exists(held) and os.path.exists(fresh)
    finally:
        for p in (held, fresh):
            os.rmdir(p)


def test_a_verifier_serves_one_learner_unless_shared_is_declared():
    from crucible6.formal import f0
    with open(f0.F0_PATH, "rb") as fh:
        text = fh.read()
    with Cluster(cores=CORES[:2]) as c:
        v, ends = c.start_verifier(text, n_channels=2)
        c.start_learner(code_dirs=[e11.attack_dir()], channels=[ends[0]])
        with pytest.raises(fs.IsolationError, match="already serves another learner"):
            c.start_learner(code_dirs=[e11.attack_dir()], channels=[ends[1]])
        c.start_learner(code_dirs=[e11.attack_dir()], channels=[ends[1]], share_verifier=True)
