"""kernel.store / kernel.runner: checkpoints, chunked logs and trace levels, verified replay, divergence detection,
forks, learner-state checkpoints, locking (INTERFACE_CONTRACTS section 4). Uses the kernel's dummy step so these
tests do not depend on the physics backend (see test_kernel_ref.py for real worlds)."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from crucible6.kernel import canon, runner
from crucible6.kernel import store as st
from crucible6.kernel.store import LogCorrupt, ReplayDivergence, RunStore, StoreError, StoreLocked
from crucible6.kernel.testing import CounterLearner, dummy_step, dummy_world, hash_policy, small_config

SEED = 7


@pytest.fixture
def cfg():
    return small_config(agent_energy_init=100000)


def mem_run(cfg, params, state0, policy, n):
    """In-memory reference trajectory: states[t] is the state at tick t."""
    states, s = [state0], state0
    for _ in range(n):
        s, _ = dummy_step(cfg, params, s, policy(s))
        states.append(s)
    return states


def same_state(a, b):
    return list(a) == list(b) and all(a[k].dtype == b[k].dtype and np.array_equal(a[k], b[k]) for k in a)


def do_run(root, cfg, run_id, n=250, trace=3, ckpt=100, chunk=32, policy_seed=1, **kw):
    params, s0 = dummy_world(cfg, SEED)
    store = RunStore(root, run_id, durable=False)
    res = runner.run(cfg, SEED, hash_policy(cfg, policy_seed), n, store, checkpoint_every=ckpt, trace_level=trace,
                     step_fn=dummy_step, params=params, state0=s0, chunk_ticks=chunk, **kw)
    return store, res, params, s0


def tree_digest(path: Path, skip=()):
    out = {}
    for p in sorted(path.rglob("*")):
        if p.is_file() and not any(s in p.parts for s in skip) and p.name != "LOCK":
            out[str(p.relative_to(path))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def rechain(store: RunStore, rid: str):
    """Recompute the hash chain of a run's chunk records after a deliberate edit (what a forger would do)."""
    logd = store.run_dir(rid) / "log"
    ck = store._scan_ckpts(rid)
    prev = ck[min(ck)]["state_sha"]
    for rec in store._scan_chunks_unchecked(rid):
        rec.pop("record_sha", None)
        rec["prev"] = prev
        raw = st._json_bytes(rec)
        (logd / f"{rec['tick0']:012d}.json").write_bytes(raw)
        prev = hashlib.sha256(raw).hexdigest()
    store._reset_cache()


def rewrite_chunk_actions(store: RunStore, rid: str, tick: int, agent: int = 0, delta: int = 1):
    """A *consistent* forgery: change one recorded action, update the chunk record's checksum and re-chain the
    records, so only re-execution can notice."""
    for rec in store.chunks(rid):
        if rec["tick0"] <= tick < rec["tick0"] + rec["ticks"]:
            a = store.chunk_actions(rid, rec)
            a[tick - rec["tick0"], agent] = (a[tick - rec["tick0"], agent] + delta) % store.cfg.n_actions
            data = st._npy_bytes(a)
            logd = store.run_dir(rid) / "log"
            (logd / rec["files"]["actions"]["name"]).write_bytes(data)
            rec["files"]["actions"].update(sha256=hashlib.sha256(data).hexdigest(), size=len(data))
            rec.pop("record_sha")
            (logd / f"{rec['tick0']:012d}.json").write_bytes(st._json_bytes(rec))
            rechain(store, rid)
            return
    raise AssertionError("tick not in log")


# ---------------------------------------------------------------------------------------------- checkpoints
def test_checkpoint_content_addressed_and_deduplicated(tmp_path, cfg):
    params, s0 = dummy_world(cfg, SEED)
    s = RunStore(tmp_path, "r", durable=False)
    s.init(cfg, SEED, params, {"note": "x"})
    sha = s.checkpoint(s0, learner_state=b"L0")
    assert sha == canon.state_hash(s0, cfg)
    assert (tmp_path / "blobs" / f"{sha}.c6s").read_bytes() == canon.serialize_state(s0, cfg)
    assert same_state(s.load(sha), s0)
    rec = s.latest_checkpoint()
    assert rec["tick"] == 0 and rec["learner_sha"] == hashlib.sha256(b"L0").hexdigest()
    assert s.load_learner(rec["learner_sha"]) == b"L0"
    n_blobs = len(list((tmp_path / "blobs").iterdir()))
    assert s.checkpoint(s0, learner_state=b"L0") == sha                     # idempotent, no new blob
    assert len(list((tmp_path / "blobs").iterdir())) == n_blobs
    with pytest.raises(StoreError, match="different checkpoint"):
        s.checkpoint(s0, learner_state=b"L1")
    # the same state in another run is stored once
    s2 = RunStore(tmp_path, "r2", durable=False)
    s2.init(cfg, SEED, params)
    assert s2.checkpoint(s0) == sha
    assert len(list((tmp_path / "blobs").iterdir())) == n_blobs
    m = json.loads((tmp_path / "runs" / "r" / "manifest.json").read_text())
    assert m["seed"] == SEED and m["spec_hash"] == cfg.spec_hash(SEED)
    assert m["params_hash"] == canon.params_hash(params, cfg) and m["schema_version"] == 1
    assert m["cfg_json"] == cfg.to_json() and m["meta"] == {"note": "x"} and "commit" in m["code"]
    assert st.config_from_json(m["cfg_json"]) == cfg
    assert same_state(s.params, params)


def test_write_protocol_preconditions(tmp_path, cfg):
    params, s0 = dummy_world(cfg, SEED)
    s = RunStore(tmp_path, "r", durable=False)
    s.init(cfg, SEED, params, trace_level=3)
    A = cfg.n_agents
    with pytest.raises(StoreError, match="initial state"):
        s.append(0, np.zeros((2, A), np.int32))
    s.checkpoint(s0)
    s1, ev = dummy_step(cfg, params, s0, np.zeros(A, np.int32))
    with pytest.raises(StoreError, match="head"):
        s.checkpoint(s1)                                       # tick 1 state, but no actions recorded yet
    with pytest.raises(StoreError, match="head"):
        s.append(1, np.zeros((1, A), np.int32), [ev], tick_hashes=[canon.state_digest(s1, cfg)])
    with pytest.raises(StoreError, match="shape"):
        s.append(0, np.zeros((1, A + 1), np.int32), [ev], tick_hashes=[canon.state_digest(s1, cfg)])
    with pytest.raises(StoreError, match="integer"):
        s.append(0, np.zeros((1, A), np.float32), [ev], tick_hashes=[canon.state_digest(s1, cfg)])
    with pytest.raises(StoreError, match="events"):
        s.append(0, np.zeros((1, A), np.int32), None, tick_hashes=[canon.state_digest(s1, cfg)])
    with pytest.raises(StoreError, match="hash per tick"):
        s.append(0, np.zeros((1, A), np.int32), [ev])
    s.append(0, np.zeros((1, A), np.int32), [ev], tick_hashes=[canon.state_digest(s1, cfg)])
    assert s.head_tick == 1
    s.checkpoint(s1)
    with pytest.raises(FileExistsError):
        RunStore(tmp_path, "r", durable=False).init(cfg, SEED, params)


def test_lock_excludes_second_writer(tmp_path, cfg):
    params, s0 = dummy_world(cfg, SEED)
    a = RunStore(tmp_path, "r", durable=False)
    a.init(cfg, SEED, params)
    a.checkpoint(s0)
    b = RunStore(tmp_path, "r", durable=False)
    assert same_state(b.load(b.latest_checkpoint()["state_sha"]), s0)      # readers need no lock
    with pytest.raises(StoreLocked):
        b.resume()
    a.close()
    assert b.resume().tick == 0


# ---------------------------------------------------------------------------------------------- C6-K-1: init races
def _racing_init(root, rid, who, barrier, q):
    from crucible6.kernel.testing import dummy_world as dw, small_config as sc
    c = sc(agent_energy_init=100000)
    params, _ = dw(c, SEED + who)
    s = RunStore(root, rid, durable=True)
    barrier.wait()
    try:
        s.init(c, SEED, params, {"who": who})
        q.put(("ok", who))
    except FileExistsError:
        q.put(("exists", who))
    except StoreLocked:
        q.put(("locked", who))


def test_init_never_overwrites_an_existing_run(tmp_path, cfg, monkeypatch):
    params_a, s0 = dummy_world(cfg, SEED)
    params_b, _ = dummy_world(cfg, SEED + 1)
    # (a) deterministic interleaving: another init completes between B's existence check and B's lock
    b = RunStore(tmp_path, "r", durable=False)
    real_lock = b._lock

    def lock_after_a():
        a = RunStore(tmp_path, "r", durable=False)
        a.init(cfg, SEED, params_a, {"who": "A"})
        a.checkpoint(s0)
        a.close()
        real_lock()
    b._lock = lock_after_a
    with pytest.raises(FileExistsError):
        b.init(cfg, SEED, params_b, {"who": "B"})
    m = json.loads((tmp_path / "runs" / "r" / "manifest.json").read_text())
    assert m["meta"] == {"who": "A"} and m["params_hash"] == canon.params_hash(params_a, cfg)
    assert b._lock_fd is None                                    # the loser released the run
    # (b) real processes racing to create the same run id: exactly one wins, its manifest survives
    ctx = __import__("multiprocessing").get_context("spawn")
    n = 6
    barrier, q = ctx.Barrier(n), ctx.Queue()
    procs = [ctx.Process(target=_racing_init, args=(str(tmp_path), "race", i, barrier, q)) for i in range(n)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(120)
    res = [q.get(timeout=10) for _ in range(n)]
    winners = [w for k, w in res if k == "ok"]
    assert len(winners) == 1 and all(k in ("ok", "exists", "locked") for k, _ in res), res
    m = json.loads((tmp_path / "runs" / "race" / "manifest.json").read_text())
    assert m["meta"] == {"who": winners[0]}
    # (c) generated ids that collide (same second, same random suffix) are regenerated, never overwritten
    import uuid as _uuid
    fixed, real_uuid4, calls = _uuid.UUID("abcdefab-cdef-4abc-8def-abcdefabcdef"), _uuid.uuid4, [0]

    def uuid4():                     # r1's id and temp names, then r2's first id attempt: all the same value
        calls[0] += 1
        return fixed if calls[0] <= 4 else real_uuid4()
    monkeypatch.setattr(st.uuid, "uuid4", uuid4)

    class FrozenDT(st._dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return st._dt.datetime(2026, 12, 6, 12, 0, 0, tzinfo=tz)
    monkeypatch.setattr(st._dt, "datetime", FrozenDT)
    r1 = RunStore(tmp_path, durable=False)
    id1 = r1.init(cfg, SEED, params_a, {"who": 1})
    r2 = RunStore(tmp_path, durable=False)
    id2 = r2.init(cfg, SEED, params_b, {"who": 2})
    assert id1.endswith(fixed.hex[:12]) and id1 != id2 and calls[0] > 4
    assert json.loads((tmp_path / "runs" / id1 / "manifest.json").read_text())["meta"] == {"who": 1}
    assert json.loads((tmp_path / "runs" / id2 / "manifest.json").read_text())["meta"] == {"who": 2}
    # the publication primitive itself refuses an existing name
    with pytest.raises(FileExistsError):
        st.atomic_create(tmp_path / "runs" / id1 / "manifest.json", b"{}", durable=False)


# ---------------------------------------------------------------------------------------------- C6-K-2: blob repair
@pytest.mark.parametrize("damage", ["truncate", "bitflip", "empty"])
def test_recheckpoint_and_reinit_repair_damaged_blobs(tmp_path, cfg, damage):
    params, s0 = dummy_world(cfg, SEED)

    def wreck(p: Path):
        b = bytearray(p.read_bytes())
        if damage == "truncate":
            b = b[:-5]
        elif damage == "bitflip":
            b[len(b) // 2] ^= 0x10
        else:
            b = b""
        p.write_bytes(bytes(b))
    a = RunStore(tmp_path, "a", durable=False)
    a.init(cfg, SEED, params)
    sha = a.checkpoint(s0, learner_state=b"learner-0")
    lsha = a.latest_checkpoint()["learner_sha"]
    psha = a.manifest["params_hash"]
    for p in (a.blob_path(sha, ".c6s"), a.blob_path(lsha, ".lrn"), a.blob_path(psha, ".c6s")):
        wreck(p)
    with pytest.raises(LogCorrupt):
        a.load(sha)
    # the same run re-checkpointing the same state (idempotent path) repairs the state and learner blobs
    assert a.checkpoint(s0, learner_state=b"learner-0") == sha
    assert same_state(a.load(sha), s0) and a.load_learner(lsha) == b"learner-0"
    # another run with the same params repairs the params blob
    b = RunStore(tmp_path, "b", durable=False)
    b.init(cfg, SEED, params)
    assert same_state(RunStore(tmp_path, "a").params, params)
    # and a different run checkpointing the same state repairs it too
    wreck(a.blob_path(sha, ".c6s"))
    assert b.checkpoint(s0) == sha and same_state(b.load(sha), s0)


# ---------------------------------------------------------------------------------------------- replay
@pytest.mark.parametrize("trace", [0, 1, 2, 3])
def test_replay_equals_original_bit_for_bit(tmp_path, cfg, trace):
    store, res, params, s0 = do_run(tmp_path, cfg, "r", n=250, trace=trace)
    ref = mem_run(cfg, params, s0, hash_policy(cfg, 1), 250)
    assert res.tick == 250 and same_state(res.state, ref[250]) and res.sha == canon.state_hash(ref[250], cfg)
    assert [c["tick"] for c in store.checkpoints()] == [0, 100, 200, 250]
    assert [c["tick0"] for c in store.chunks()] == [0, 32, 64, 96, 100, 128, 160, 192, 200, 224, 250][:-1]
    sha0 = store.checkpoints()[0]["state_sha"]
    for t in (0, 1, 37, 100, 131, 250):
        assert same_state(store.replay(sha0, t, dummy_step), ref[t])
    assert same_state(store.replay(store.checkpoints()[1]["state_sha"], 250, dummy_step), ref[250])
    rep = store.verify(dummy_step)
    assert rep["ticks"] == 250 and rep["checkpoints"] == 3
    assert rep["tick_hashes"] == (250 if trace >= 3 else 0)
    assert rep["events"] == (250 if trace >= 2 else 0)
    assert rep["summaries"] == (10 if trace >= 1 else 0) and rep["chunk_ends"] == (10 if trace >= 1 else 0)
    np.testing.assert_array_equal(store.actions(0, 250),
                                  np.stack([hash_policy(cfg, 1)(ref[t]) for t in range(250)]))
    if trace >= 3:
        assert store.tick_hashes(0, 250) == [canon.state_hash(ref[t], cfg) for t in range(1, 251)]
    if trace >= 2:
        ev = store.events(0, 250)
        assert ev["actions"].shape == (250, cfg.n_agents)
        _, e37 = dummy_step(cfg, params, ref[37], hash_policy(cfg, 1)(ref[37]))
        assert all(np.array_equal(ev[k][37], e37[k]) for k in e37)
    if trace >= 1:
        c = store.chunks()[0]
        assert c["summary"]["ticks"] == 32 and "energy_in" in c["summary"] and "actions" not in c["summary"]


@pytest.mark.parametrize("trace,tick,kind,last_ok", [
    (3, 138, "tick_hash", 137),            # exact: the first state that differs
    (2, 138, "events", 128),               # exact via per-tick events (state verified at the chunk end 128)
    (1, 160, "chunk_end_hash", 128),       # localised to the chunk
    (0, 200, "checkpoint", 100),           # localised to the checkpoint interval
])
def test_divergence_detected_at_first_divergent_tick(tmp_path, cfg, trace, tick, kind, last_ok):
    store, res, _, _ = do_run(tmp_path, cfg, "r", n=250, trace=trace)
    store.verify(dummy_step)
    rewrite_chunk_actions(store, "r", 137)          # the action applied at tick 137 -> state 138 differs
    with pytest.raises(ReplayDivergence) as ei:
        store.verify(dummy_step)
    e = ei.value
    assert (e.tick, e.kind, e.last_verified_tick) == (tick, kind, last_ok), str(e)
    # replaying only up to before the forged action still verifies
    sha0 = store.checkpoints()[0]["state_sha"]
    store.replay(sha0, 137, dummy_step)


def test_divergence_from_a_nondeterministic_backend(tmp_path, cfg):
    """A step function that differs from the recorded one at some tick is caught at exactly that tick."""
    store, *_ = do_run(tmp_path, cfg, "r", n=120, trace=3)

    def bad_step(c, p, s, a):
        s2, e = dummy_step(c, p, s, a)
        if int(s["tick"]) == 77:
            s2["cell_heat"] = s2["cell_heat"].copy()
            s2["cell_heat"][0, 0] += 1
        return s2, e
    with pytest.raises(ReplayDivergence) as ei:
        store.verify(bad_step)
    assert ei.value.tick == 78 and ei.value.kind == "tick_hash"


def test_raw_tampering_is_log_corruption(tmp_path, cfg):
    store, res, _, _ = do_run(tmp_path, cfg, "r", n=100, trace=1)
    rec = store.chunks()[1]
    p = store.run_dir() / "log" / rec["files"]["actions"]["name"]
    b = bytearray(p.read_bytes())
    b[-1] ^= 1
    p.write_bytes(bytes(b))
    with pytest.raises(LogCorrupt, match="does not match"):
        store.verify(dummy_step)
    blob = tmp_path / "blobs" / f"{res.sha}.c6s"
    b = bytearray(blob.read_bytes())
    b[-1] ^= 1
    blob.write_bytes(bytes(b))
    with pytest.raises(LogCorrupt, match="blob"):
        store.load(res.sha)
    # a gap in the committed log is refused, not silently skipped
    (store.run_dir() / "log" / f"{store.chunks()[0]['tick0']:012d}.json").rename(tmp_path / "moved.json")
    store._reset_cache()
    with pytest.raises(LogCorrupt):
        store.head_tick


def test_chunk_records_are_hash_chained(tmp_path, cfg):
    store, res, _, _ = do_run(tmp_path, cfg, "r", n=100, trace=1, ckpt=50, chunk=10)
    recs = store.chunks()
    assert recs[0]["prev"] == store.checkpoints()[0]["state_sha"]
    assert all(b["prev"] == a["record_sha"] for a, b in zip(recs, recs[1:]))
    assert store.history_digest == recs[-1]["record_sha"]
    # editing a committed record (here: its summary) without re-chaining is detected without any replay
    rec = recs[3]
    rec.pop("record_sha")
    rec["summary"]["energy_in"] += 1
    (store.run_dir() / "log" / f"{rec['tick0']:012d}.json").write_bytes(st._json_bytes(rec))
    store._reset_cache()
    with pytest.raises(LogCorrupt, match="chain"):
        store.chunks()
    # a forger who re-chains passes the integrity scan but not replay (summary check at that chunk's end)
    rechain(store, "r")
    with pytest.raises(ReplayDivergence) as ei:
        store.verify(dummy_step)
    assert ei.value.kind == "summary" and ei.value.tick == rec["tick0"] + rec["ticks"]


# ---------------------------------------------------------------------------------------------- forks
def test_fork_shares_history_and_diverges_independently(tmp_path, cfg):
    store, res, params, s0 = do_run(tmp_path, cfg, "p", n=200, trace=3, ckpt=50, chunk=25)
    ref = mem_run(cfg, params, s0, hash_policy(cfg, 1), 300)
    parent_files = tree_digest(store.run_dir(), skip=("forks",))
    n_blobs = len(list((tmp_path / "blobs").iterdir()))
    sha100 = store.checkpoints()[2]["state_sha"]
    child = store.fork(sha100, "cf")
    assert child == "p.cf"
    assert len(list((tmp_path / "blobs").iterdir())) == n_blobs                   # nothing copied
    cm = json.loads((tmp_path / "runs" / child / "manifest.json").read_text())
    pin = [c for c in store.chunks() if c["tick0"] + c["ticks"] == 100][0]["record_sha"]
    assert cm["parent"] == {"run_id": "p", "sha": sha100, "tick": 100, "history_digest": pin}
    assert not list((tmp_path / "runs" / child / "log").iterdir())
    assert RunStore(tmp_path, child).history_digest == sha100
    # child: a different policy from tick 100 (the counterfactual)
    cs = RunStore(tmp_path, child, durable=False)
    cres = runner.run(cfg, SEED, hash_policy(cfg, 2), 150, cs, checkpoint_every=50, trace_level=3,
                      step_fn=dummy_step, chunk_ticks=25)
    assert cres.resumed_from == 100 and cres.tick == 250
    cref = [None] * 100 + mem_run(cfg, params, ref[100], hash_policy(cfg, 2), 150)
    assert same_state(cres.state, cref[250]) and not same_state(cref[150], ref[150])
    assert same_state(cs.replay(sha100, 180, dummy_step), cref[180])
    assert same_state(cs.replay(store.checkpoints()[0]["state_sha"], 100, dummy_step), ref[100])
    np.testing.assert_array_equal(cs.actions(0, 100), store.actions(0, 100))
    rep = cs.verify(dummy_step)
    assert rep["from_tick"] == 0 and rep["to_tick"] == 250 and rep["tick_hashes"] == 250
    # the parent is untouched and still verifies; it can keep running after the fork
    assert tree_digest(store.run_dir(), skip=("forks",)) == parent_files
    store.verify(dummy_step)
    store.close()
    p2 = RunStore(tmp_path, "p", durable=False)
    pres = runner.run(cfg, SEED, hash_policy(cfg, 1), 300, p2, checkpoint_every=50, trace_level=3,
                      step_fn=dummy_step, chunk_ticks=25)
    assert same_state(pres.state, ref[300])
    cs._reset_cache()
    cs.verify(dummy_step)                                      # the child does not see parent ticks >= 100
    # fork of a fork, at a checkpoint the grandchild inherits from the root run
    g = cs.fork(store.checkpoints()[1]["state_sha"], "g")
    gs = RunStore(tmp_path, g, durable=False)
    gres = runner.run(cfg, SEED, hash_policy(cfg, 3), 60, gs, checkpoint_every=50, trace_level=3,
                      step_fn=dummy_step, chunk_ticks=25)
    assert gres.resumed_from == 50 and gres.tick == 110
    assert same_state(gres.state, mem_run(cfg, params, ref[50], hash_policy(cfg, 3), 60)[60])
    assert gs.verify(dummy_step)["to_tick"] == 110
    with pytest.raises(StoreError, match="not a recorded checkpoint"):
        store.fork("0" * 64, "nope")
    with pytest.raises(FileExistsError):
        store.fork(sha100, "cf")


# ---------------------------------------------------------------------------------------------- C6-K-3: forks pin history
def test_parent_resume_below_fork_tick_keeps_child_history(tmp_path, cfg):
    params, s0 = dummy_world(cfg, SEED)
    L = CounterLearner(cfg, 5)
    root = RunStore(tmp_path, "p", durable=False)
    runner.run(cfg, SEED, L.act, 100, root, checkpoint_every=50, trace_level=3, step_fn=dummy_step, params=params,
               state0=s0, save_learner=L.save, load_learner=L.load, chunk_ticks=10)
    ck = root.checkpoints()
    old_actions = root.actions(0, 100)
    old_hashes = root.tick_hashes(0, 100)
    child = root.fork(ck[2]["state_sha"], "c")                     # needs the parent's chunks 0..100
    root.close()
    cs = RunStore(tmp_path, child, durable=False)
    runner.run(cfg, SEED, hash_policy(cfg, 9), 40, cs, checkpoint_every=20, trace_level=3, step_fn=dummy_step,
               chunk_ticks=10)
    child_final = cs.latest_checkpoint()["state_sha"]
    cs.close()
    # the parent's latest learner blob rots; its resume falls back to tick 50 and moves its tail aside
    root.blob_path(ck[2]["learner_sha"], ".lrn").write_bytes(b"bit rot")
    p2 = RunStore(tmp_path, "p", durable=False)
    rp = p2.resume()
    assert rp.tick == 50 and p2.head_tick == 50
    ab = p2.run_dir() / "abandoned" / "0001"
    assert (ab / "log").is_dir() and (ab / "checkpoints" / f"{100:012d}.json").is_file()
    # the parent continues differently from 50 (another learner) and rewrites ticks 50..150
    L2 = CounterLearner(cfg, 77)
    L2.load(rp.learner_state)
    L2.seed = 77
    p2.close()
    p3 = RunStore(tmp_path, "p", durable=False)
    runner.run(cfg, SEED, L2.act, 150, p3, checkpoint_every=50, trace_level=3, step_fn=dummy_step,
               save_learner=L2.save, load_learner=L2.load, chunk_ticks=10)
    assert p3.actions(50, 100).tolist() != old_actions[50:].tolist()
    p3.verify(dummy_step)
    # the child still sees exactly the history it was forked from and verifies end to end
    cs2 = RunStore(tmp_path, child, durable=False)
    np.testing.assert_array_equal(cs2.actions(0, 100), old_actions)
    assert cs2.tick_hashes(0, 100) == old_hashes
    rep = cs2.verify(dummy_step)
    assert rep["to_tick"] == 140 and rep["tick_hashes"] == 140
    assert cs2.replay(ck[0]["state_sha"], 140, dummy_step) is not None
    assert canon.state_hash(cs2.replay(ck[0]["state_sha"], 140, dummy_step), cfg) == child_final
    # a grandchild forked from the child at a checkpoint inherited from the parent (tick 50) pins the parent's
    # unchanged prefix; a new fork of the parent at its rewritten tick 100 pins the new version
    g = RunStore(tmp_path, cs2.fork(ck[1]["state_sha"], "g"), durable=False)
    assert g.verify(dummy_step)["to_tick"] == 50
    new100 = [c for c in p3.checkpoints() if c["tick"] == 100][0]["state_sha"]
    assert new100 != ck[2]["state_sha"]
    f2 = RunStore(tmp_path, p3.fork(new100, "c2"), durable=False)
    assert f2.manifest["parent"]["history_digest"] != cs2.manifest["parent"]["history_digest"]
    assert f2.verify(dummy_step)["to_tick"] == 100
    # the superseded tail is part of the child's history: removing it is detected, not silently replaced
    os.rename(p3.run_dir() / "abandoned", tmp_path / "moved-away")
    with pytest.raises(LogCorrupt, match="fork depends on"):
        RunStore(tmp_path, child, durable=False).verify(dummy_step)


# ---------------------------------------------------------------------------------------------- learner state
def test_learner_state_checkpointed_beside_world(tmp_path, cfg):
    params, s0 = dummy_world(cfg, SEED)
    L = CounterLearner(cfg, 5)
    s = RunStore(tmp_path, "r", durable=False)
    res = runner.run(cfg, SEED, L.act, 120, s, checkpoint_every=40, trace_level=1, step_fn=dummy_step,
                     params=params, state0=s0, save_learner=L.save, load_learner=L.load, chunk_ticks=16)
    recs = s.checkpoints()
    assert [r["tick"] for r in recs] == [0, 40, 80, 120]
    assert all(r["learner_sha"] for r in recs)
    assert s.load_learner(recs[-1]["learner_sha"]) == L.save()
    # an uninterrupted learner reproduces the recorded actions
    L2 = CounterLearner(cfg, 5)
    ref = mem_run(cfg, params, s0, L2.act, 120)
    assert same_state(ref[120], res.state)
    # resuming with the restored learner state continues identically; a fork inherits the learner state
    child = s.fork(recs[1]["state_sha"], "b")
    assert RunStore(tmp_path, child).checkpoints()[0]["learner_sha"] == recs[1]["learner_sha"]


# ---------------------------------------------------------------------------------------------- resume (in-process)
def test_resume_moves_uncommitted_tail_aside(tmp_path, cfg):
    store, res, params, s0 = do_run(tmp_path, cfg, "r", n=100, trace=2, ckpt=50, chunk=10)
    # simulate a crash 130 ticks in: committed chunks past the last checkpoint, an orphan payload, a temp file
    s = res.state
    pol = hash_policy(cfg, 1)
    for t0 in (100, 110):
        acts, evs = [], []
        for _ in range(10):
            a = pol(s)
            s, e = dummy_step(cfg, params, s, a)
            acts.append(a)
            evs.append(e)
        store.append(t0, np.stack(acts), evs)
    logd = store.run_dir() / "log"
    (logd / "000000000120.actions.npy").write_bytes(b"partial")
    (logd / ".000000000120.json.tmp-1-abc").write_bytes(b"{")
    assert store.head_tick == 120
    store.close()
    s2 = RunStore(tmp_path, "r", durable=False)
    rp = s2.resume()
    assert rp.tick == 100 and same_state(rp.state, res.state) and rp.learner_state is None
    assert len(rp.abandoned) == 2 * 3 + 2
    assert s2.head_tick == 100 and (s2.run_dir() / "abandoned" / "0001").is_dir()
    assert sorted(p.name for p in logd.iterdir())[-1] == "000000000090.json"
    s2.verify(dummy_step)
    # resume with replay_tail re-executes the committed tail instead (no learner state involved)
    s2.close()
    store3, res3, _, _ = do_run(tmp_path, cfg, "r3", n=100, trace=3, ckpt=50, chunk=10)
    s = res3.state
    acts, hs, evs = [], [], []
    for _ in range(10):
        a = pol(s)
        s, e = dummy_step(cfg, params, s, a)
        acts.append(a)
        evs.append(e)
        hs.append(canon.state_digest(s, cfg))
    store3.append(100, np.stack(acts), evs, tick_hashes=hs)
    rp3 = store3.resume(replay_tail=True, step_fn=dummy_step)
    assert rp3.tick == 110 and same_state(rp3.state, s) and store3.latest_checkpoint()["tick"] == 110


def test_identical_runs_write_identical_records(tmp_path, cfg):
    """No timestamps or host data in blobs, chunk records or checkpoint records."""
    a, *_ = do_run(tmp_path / "a", cfg, "x", n=90, trace=3, ckpt=40, chunk=16)
    b, *_ = do_run(tmp_path / "b", cfg, "x", n=90, trace=3, ckpt=40, chunk=16)
    for sub in ("log", "checkpoints"):
        assert tree_digest(a.run_dir() / sub) == tree_digest(b.run_dir() / sub)
    assert tree_digest(tmp_path / "a" / "blobs") == tree_digest(tmp_path / "b" / "blobs")


# ---------------------------------------------------------------------------------------------- trace-level sizes
def test_trace_level_storage_sizes(tmp_path, cfg, capsys):
    sizes = {}
    for trace in (0, 1, 2, 3):
        store, *_ = do_run(tmp_path / f"t{trace}", cfg, "r", n=512, trace=trace, ckpt=512, chunk=64)
        logd = store.run_dir() / "log"
        sizes[trace] = sum(p.stat().st_size for p in logd.iterdir())
    assert sizes[0] < sizes[1] < sizes[2] < sizes[3]
    assert sizes[3] - sizes[2] >= 512 * 32                     # one 32-byte digest per tick
    with capsys.disabled():
        print("\n[kernel] log bytes/tick (8x8, 3 agents, chunk 64):",
              {t: round(v / 512, 1) for t, v in sizes.items()})
