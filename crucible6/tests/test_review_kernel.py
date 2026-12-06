"""Independent review (workstream R, M1): adversarial tests of the run store's replay / fork / resume claims (E1, E12).

Uses the kernel's dummy world and step (crucible6.kernel.testing) so the tests exercise only persistence. Strict
xfails are findings of docs/reviews/M1_REVIEW.md (they flip to XPASS, i.e. fail, once fixed: remove the marker then).
"""
from __future__ import annotations

import multiprocessing as mp
import os

import numpy as np
import pytest

from crucible6.kernel import canon, runner
from crucible6.kernel import store as st
from crucible6.kernel.store import LogCorrupt, ReplayDivergence, RunStore, StoreError, StoreLocked
from crucible6.kernel.testing import dummy_step, dummy_world, hash_policy, small_config

SEED = 7


@pytest.fixture
def cfg():
    return small_config(agent_energy_init=100000)


def mem_run(cfg, params, s0, policy, n):
    states, s = [s0], s0
    for _ in range(n):
        s, _ = dummy_step(cfg, params, s, policy(s))
        states.append(s)
    return states


def same(a, b):
    return list(a) == list(b) and all(np.array_equal(a[k], b[k]) and a[k].dtype == b[k].dtype for k in a)


def run(root, cfg, rid, n, policy_seed=1, trace=1, ckpt=50, chunk=10, **kw):
    params, s0 = dummy_world(cfg, SEED)
    s = RunStore(root, rid, durable=False)
    res = runner.run(cfg, SEED, hash_policy(cfg, policy_seed), n, s, checkpoint_every=ckpt, trace_level=trace,
                     step_fn=dummy_step, params=params, state0=s0, chunk_ticks=chunk, **kw)
    return s, res, params, s0


# ------------------------------------------------------------------------------------------- concurrent writers
def _child_append(root, rid, q):
    try:
        s = RunStore(root, rid, durable=False)
        s.resume()
        q.put("acquired")
    except StoreLocked:
        q.put("locked")


def test_second_process_cannot_write_while_first_holds_the_run(tmp_path, cfg):
    s, res, params, s0 = run(tmp_path, cfg, "r", 20)
    s.resume()                                         # take the writer lock in this process
    q = mp.get_context("spawn").Queue()
    p = mp.get_context("spawn").Process(target=_child_append, args=(str(tmp_path), "r", q))
    p.start()
    p.join(60)
    assert q.get(timeout=5) == "locked"
    s.close()
    p = mp.get_context("spawn").Process(target=_child_append, args=(str(tmp_path), "r", q))
    p.start()
    p.join(60)
    assert q.get(timeout=5) == "acquired"


@pytest.mark.xfail(strict=True, reason="M1_REVIEW R-K-1: init checks manifest existence BEFORE taking the lock "
                                       "(TOCTOU): a racing init overwrites a finished run's manifest")
def test_init_race_does_not_overwrite_existing_run(tmp_path, cfg):
    params, s0 = dummy_world(cfg, SEED)
    other_params, _ = dummy_world(cfg, SEED + 1)
    b = RunStore(tmp_path, "r", durable=False)
    real_lock = b._lock

    def lock_after_a_finished():                       # deterministic interleaving: A completes between B's checks
        a = RunStore(tmp_path, "r", durable=False)
        a.init(cfg, SEED, params, {"who": "A"})
        a.checkpoint(s0)
        a.close()
        real_lock()

    b._lock = lock_after_a_finished
    with pytest.raises(FileExistsError):
        b.init(cfg, SEED, other_params, {"who": "B"})


# ------------------------------------------------------------------------------------------- partial chunk / blobs
def test_crash_between_payload_and_record_then_plain_append(tmp_path, cfg):
    """A chunk whose payload was written but whose record was not is invisible; the next writer (without resume)
    appends at the same tick and the run verifies."""
    s, res, params, s0 = run(tmp_path, cfg, "r", 50)
    pol = hash_policy(cfg, 1)
    acts, evs, x = [], [], res.state
    for _ in range(10):
        a = pol(x)
        x, e = dummy_step(cfg, params, x, a)
        acts.append(a)
        evs.append(e)

    def boom(stage):
        if stage == "append:actions_written":
            raise KeyboardInterrupt
    st._FAULT_HOOK = boom
    try:
        with pytest.raises(KeyboardInterrupt):
            s.append(50, np.stack(acts), evs)
    finally:
        st._FAULT_HOOK = None
    s.close()
    s2 = RunStore(tmp_path, "r", durable=False)
    assert s2.head_tick == 50
    s2.append(50, np.stack(acts), evs, end_state_hash=canon.state_hash(x, cfg))
    s2.checkpoint(x)
    assert same(s2.replay(s2.checkpoints()[0]["state_sha"], 60, dummy_step), x)


@pytest.mark.xfail(strict=True, reason="M1_REVIEW R-K-2: _put_blob skips an existing blob without verifying it, so a "
                                       "corrupt blob is never repaired by re-checkpointing the same state")
def test_recheckpoint_repairs_a_corrupt_blob(tmp_path, cfg):
    params, s0 = dummy_world(cfg, SEED)
    a = RunStore(tmp_path, "a", durable=False)
    a.init(cfg, SEED, params)
    sha = a.checkpoint(s0)
    p = a.blob_path(sha, ".c6s")
    p.write_bytes(p.read_bytes()[:-7])                 # torn / bit-rotted blob
    b = RunStore(tmp_path, "b", durable=False)
    b.init(cfg, SEED, params)
    assert b.checkpoint(s0) == sha                     # "succeeds" ...
    assert same(b.load(sha), s0)                       # ... but the blob is still corrupt (LogCorrupt)


# ------------------------------------------------------------------------------------------- trace level changes
def test_trace_level_changes_mid_run_and_forgery_in_trace0_chunk_is_caught(tmp_path, cfg):
    params, s0 = dummy_world(cfg, SEED)
    s = RunStore(tmp_path, "r", durable=False)
    s.init(cfg, SEED, params, trace_level=1)
    s.checkpoint(s0)
    pol = hash_policy(cfg, 3)
    x, t = s0, 0
    plan = [(3, 10), (0, 10), (2, 10), (1, 10), (0, 5), (3, 5)]
    for level, T in plan:
        acts, evs, hs = [], [], []
        for _ in range(T):
            a = pol(x)
            x, e = dummy_step(cfg, params, x, a)
            acts.append(a)
            evs.append(e)
            hs.append(canon.state_digest(x, cfg))
        s.append(t, np.stack(acts), evs if level >= 1 else None, tick_hashes=hs if level >= 3 else None,
                 trace_level=level)
        t += T
    s.checkpoint(x)
    assert [c["trace_level"] for c in s.chunks()] == [lv for lv, _ in plan]
    rep = s.verify(dummy_step)
    assert rep["tick_hashes"] == 15 and rep["events"] == 25 and rep["summaries"] == 4
    with pytest.raises(StoreError, match="trace level"):
        s.events(10, 20)
    # a consistent forgery inside the first trace-0 chunk (tick 12) is caught at the next verifiable point: the
    # trace-2 chunk's events at tick 21 (events depend on the state only through actions here, so the divergence
    # surfaces at the latest at the trace-1 summary or the trace-3 hashes)
    from test_kernel_store import rewrite_chunk_actions
    rewrite_chunk_actions(s, "r", 12)
    with pytest.raises(ReplayDivergence) as ei:
        s.verify(dummy_step)
    assert ei.value.last_verified_tick == 10 and 12 < ei.value.tick <= 50


# ------------------------------------------------------------------------------------------- fork of a fork + resume
def test_fork_of_fork_then_crash_resume_matches_memory(tmp_path, cfg):
    root, res, params, s0 = run(tmp_path, cfg, "p", 100, trace=3, ckpt=50, chunk=10)
    ref = mem_run(cfg, params, s0, hash_policy(cfg, 1), 100)
    sha100 = root.checkpoints()[-1]["state_sha"]
    a_id = root.fork(sha100, "a")
    a = RunStore(tmp_path, a_id, durable=False)
    runner.run(cfg, SEED, hash_policy(cfg, 2), 50, a, checkpoint_every=25, trace_level=3, step_fn=dummy_step,
               chunk_ticks=10)
    aref = mem_run(cfg, params, ref[100], hash_policy(cfg, 2), 50)
    # grandchild forked from A at a checkpoint A inherits from the root (tick 50, below A's fork point)
    sha50 = root.checkpoints()[1]["state_sha"]
    b_id = a.fork(sha50, "b")
    b = RunStore(tmp_path, b_id, durable=False)
    # crash the grandchild mid-run: fault after a chunk payload at tick >= 80
    calls = {"n": 0}

    def boom(stage):
        if stage == "append:actions_written":
            calls["n"] += 1
            if calls["n"] == 4:
                raise KeyboardInterrupt
    st._FAULT_HOOK = boom
    try:
        with pytest.raises(KeyboardInterrupt):
            runner.run(cfg, SEED, hash_policy(cfg, 3), 60, b, checkpoint_every=20, trace_level=3,
                       step_fn=dummy_step, chunk_ticks=10)
    finally:
        st._FAULT_HOOK = None
    b.close()
    b2 = RunStore(tmp_path, b_id, durable=False)
    resb = runner.run(cfg, SEED, hash_policy(cfg, 3), 60, b2, checkpoint_every=20, trace_level=3,
                      step_fn=dummy_step, chunk_ticks=10)
    bref = mem_run(cfg, params, ref[50], hash_policy(cfg, 3), 60)
    assert resb.resumed_from in (60, 80, 100) and resb.tick == 110 and same(resb.state, bref[60])
    assert b2.verify(dummy_step)["to_tick"] == 110
    a._reset_cache()
    assert same(a.replay(sha100, 150, dummy_step), aref[50])
    np.testing.assert_array_equal(b2.actions(0, 50), root.actions(0, 50))


@pytest.mark.xfail(strict=True, reason="M1_REVIEW R-K-3: a parent's resume() fallback (its latest learner blob "
                                       "unreadable) abandons committed chunks that an existing fork depends on")
def test_parent_resume_fallback_does_not_break_child(tmp_path, cfg):
    from crucible6.kernel.testing import CounterLearner
    params, s0 = dummy_world(cfg, SEED)
    L = CounterLearner(cfg, 5)
    root = RunStore(tmp_path, "p", durable=False)
    runner.run(cfg, SEED, L.act, 100, root, checkpoint_every=50, trace_level=1, step_fn=dummy_step, params=params,
               state0=s0, save_learner=L.save, load_learner=L.load, chunk_ticks=10)
    ck = root.checkpoints()
    child = root.fork(ck[2]["state_sha"], "c")         # child forked at tick 100: needs root chunks 0..100
    root.close()
    cs = RunStore(tmp_path, child, durable=False)
    assert cs.verify(dummy_step)["to_tick"] == 100
    cs.close()
    root.blob_path(ck[2]["learner_sha"], ".lrn").write_bytes(b"bit rot")    # only the LEARNER blob of tick 100
    assert RunStore(tmp_path, "p", durable=False).resume().tick == 50        # root falls back to tick 50 ...
    cs2 = RunStore(tmp_path, child, durable=False)
    cs2.verify(dummy_step)                             # ... and the child's world history 50..100 is gone
