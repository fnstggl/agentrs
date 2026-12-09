"""Mode B universe: packed action codec, bit-identical replay from checkpoints, crash-resume determinism
(docs/UNIVERSE_MODE_B.md section 7). Software evidence only."""
from __future__ import annotations

import json

import numpy as np
import pytest

from crucible6 import schema
from crucible6.config import M3Config, WorldConfig
from crucible6.kernel import canon
from crucible6.kernel.store import ReplayDivergence, RunStore
from crucible6.universe import ActionCodec, Universe, make_step
from crucible6.universe.runner import MAIN, unpack_blob

from universe_helpers import tiny_cfg, tiny_spec, tree_digest


# ------------------------------------------------------------------------------------------------ codec
@pytest.mark.parametrize("cfg", [tiny_cfg(), WorldConfig(), tiny_cfg(m3=M3Config.emit_control(respawn=True))])
def test_codec_is_a_bijection(cfg):
    codec = ActionCodec(cfg)
    rng = np.random.default_rng(0)
    A, N, B, S = cfg.n_agents, schema.n_actions(cfg), schema.utter_bandwidth(cfg), cfg.n_symbols
    assert codec.N == N and codec.B == B
    for _ in range(200):
        a = rng.integers(0, N, A)
        u = rng.integers(0, S + 1, (A, B)) if B else None
        p = codec.encode(a, u)
        assert p.dtype == np.int32 and (p >= 0).all() and (p < codec.size).all()
        a2, u2 = codec.decode(p)
        assert np.array_equal(a2, a) and (u2 is None if not B else np.array_equal(u2, u))
    if not B:                                            # no utterance channel: the code is the action id itself
        a = rng.integers(0, N, A)
        assert np.array_equal(codec.encode(a), a)
    # every code in range decodes and re-encodes to itself
    allc = np.arange(codec.size, dtype=np.int64)
    for chunk in np.array_split(allc, max(1, codec.size // A)):
        if chunk.size != A:
            continue
        a2, u2 = codec.decode(chunk)
        assert np.array_equal(codec.encode(a2, u2), chunk)


def test_codec_rejects_out_of_range():
    cfg = tiny_cfg()
    codec = ActionCodec(cfg)
    A = cfg.n_agents
    with pytest.raises(ValueError):
        codec.encode(np.full(A, codec.N))
    with pytest.raises(ValueError):
        codec.encode(np.zeros(A), np.full((A, codec.B), codec.S + 1))
    with pytest.raises(ValueError):
        codec.decode(np.full(A, codec.size))


# ------------------------------------------------------------------------------------------------ fixture
@pytest.fixture(scope="module")
def uni(tmp_path_factory):
    root = tmp_path_factory.mktemp("replay") / "u"
    u = Universe.create(root, tiny_spec())
    assert u.run(320) == "paused"
    u.close()
    return root


def test_replay_from_every_checkpoint_is_bit_identical(uni):
    with RunStore(uni / "store", MAIN) as st:
        cfg = st.cfg
        step = make_step(cfg, "ref")
        ckpts = st.checkpoints()
        assert [int(c["tick"]) for c in ckpts] == [0, 64, 128, 192, 256, 320]
        for c in ckpts[:-1]:
            s = st.replay(c["state_sha"], st.head_tick, step_fn=step)        # verifies hashes / summaries on the way
            assert canon.state_hash(s, cfg) == ckpts[-1]["state_sha"]
            assert st.last_replay["checkpoints"] >= 1 and st.last_replay["summaries"] >= 1
        rep = st.verify(step_fn=step)
        assert rep["ticks"] == 320


def test_utterances_are_part_of_the_replayed_input(uni):
    """The logged packed code carries the utterances: replaying the same log with the utterances dropped (silent
    agents) diverges, and the divergence is reported by the store's verification."""
    from crucible6 import ref
    with RunStore(uni / "store", MAIN) as st:
        cfg = st.cfg
        codec = ActionCodec(cfg)
        a_all, u_all = codec.decode(st.actions(0, st.head_tick))
        assert (u_all > 0).any()                                          # agents did speak

        def silent(cfg_, params, state, packed):
            a, u = codec.decode(packed)
            return ref.step(cfg_, params, state, a, np.zeros_like(u))
        with pytest.raises(ReplayDivergence):
            st.verify(step_fn=silent)


def test_cross_backend_replay_jaxb(uni):
    """The main line (recorded on ref) replays bit-identically on the batched backend from a checkpoint."""
    with RunStore(uni / "store", MAIN) as st:
        ck = st.checkpoints()
        s = st.replay(ck[-2]["state_sha"], st.head_tick, step_fn=make_step(st.cfg, "jaxb"))
        assert canon.state_hash(s, st.cfg) == ck[-1]["state_sha"]


def test_crash_resume_is_bit_identical(tmp_path, uni):
    """A run killed mid-segment (exception at tick 170: after the chunk ending at 160 was committed, before
    checkpoint 192) and resumed by reopening the universe ends with the same history digest, state, learner state and
    telemetry as the uninterrupted run."""
    root = tmp_path / "crash"
    u = Universe.create(root, tiny_spec())
    orig = u._on_step

    def boom(state, packed, new_state, events):
        if int(new_state["tick"]) == 170:
            raise RuntimeError("injected crash")
        return orig(state, packed, new_state, events)
    u._on_step = boom
    with pytest.raises(RuntimeError, match="injected crash"):
        u.run(320)
    u.close()
    st = json.loads((root / "universe_state.json").read_text())
    assert st["status"] == "failed" and st["tick"] == 128
    u = Universe.open(root)
    assert u.tick == 128
    assert u.run(320) == "paused"
    u.close()
    with RunStore(uni / "store", MAIN) as a, RunStore(root / "store", MAIN) as b:
        assert a.history_digest == b.history_digest
        ca, cb = a.checkpoints(), b.checkpoints()
        assert [(c["tick"], c["state_sha"], c["learner_sha"]) for c in ca] == \
               [(c["tick"], c["state_sha"], c["learner_sha"]) for c in cb]
        assert (root / "store" / "runs" / MAIN / "abandoned").is_dir()       # the uncommitted tail was moved aside
    ea = (uni / "telemetry" / "universe_epochs.jsonl").read_text()
    eb = (root / "telemetry" / "universe_epochs.jsonl").read_text()
    assert ea == eb
    from crucible6.telemetry.loader import load_run
    ra, rb = load_run(uni / "telemetry" / "run_record.jsonl"), load_run(root / "telemetry" / "run_record.jsonl")
    assert not ra.chain_errors and not rb.chain_errors
    pa = [r["training_metrics"] for r in ra.lines if r["record_type"] == "progress"]
    pb = [r["training_metrics"] for r in rb.lines if r["record_type"] == "progress"]
    assert pa == pb and len(pa) == 10
    assert [r["record_type"] for r in rb.lines].count("failure") == 1


def test_checkpoint_blob_sections(uni):
    with RunStore(uni / "store", MAIN) as st:
        rec = st.latest_checkpoint()
        sec = unpack_blob(st.load_learner(rec["learner_sha"]))
    assert sorted(sec) == ["evaluator", "harness", "learner"]
    h = json.loads(sec["harness"])
    assert sorted(h) == ["accounting", "first", "format"]


def test_reopen_without_running_changes_nothing(uni):
    before = tree_digest(uni)
    u = Universe.open(uni)
    assert u.tick == 320 and u.run(320) == "paused"
    u.close()
    after = tree_digest(uni)
    changed = {k for k in set(before) | set(after) if before.get(k) != after.get(k)}
    # reopening appends a `resume` line to the run record and rewrites the state file; nothing else changes
    assert changed <= {"telemetry/run_record.jsonl", "universe_state.json", "store/runs/main/LOCK"}
