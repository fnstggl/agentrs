"""Mode B universe: the world is never reset; artifacts, inscriptions, matter changes and learned weights persist
across agent deaths and births (docs/UNIVERSE_MODE_B.md sections 3-4). Software evidence only."""
from __future__ import annotations

import json

import numpy as np
import pytest
from flax import serialization

from crucible6 import ref, schema
from crucible6.kernel import canon
from crucible6.kernel.store import RunStore
from crucible6.universe import Accounting, Universe, UniverseSpec, family_world, make_step
from crucible6.universe.branch import Evaluator
from crucible6.universe.runner import MAIN, unpack_blob
from crucible6.universe.telemetry import EpochStats

from universe_helpers import tiny_cfg, tiny_spec

TICKS = 640


@pytest.fixture(scope="module")
def uni(tmp_path_factory):
    root = tmp_path_factory.mktemp("persist") / "u"
    u = Universe.create(root, tiny_spec())
    assert u.run(TICKS) == "paused"
    u.close()
    return root


def _trajectory(root):
    """Every state of the main line, re-derived from the log with the reference step (plus events)."""
    with RunStore(root / "store", MAIN) as st:
        cfg, params = st.cfg, st.params
        step = make_step(cfg, "ref")
        s = st.load(st.checkpoints()[0]["state_sha"])
        acts = st.actions(0, st.head_tick)
    states, events = [s], []
    for a in acts:
        s, ev = step(cfg, params, s, a)
        states.append(s)
        events.append(ev)
    return cfg, params, states, events


def test_world_is_never_reset(uni):
    cfg, params, states, events = _trajectory(uni)
    ticks = [int(s["tick"]) for s in states]
    assert ticks == list(range(TICKS + 1))
    e_in = [int(s["ledger_energy_in"]) for s in states]
    assert all(b >= a for a, b in zip(e_in, e_in[1:]))                 # ledgers only accumulate
    rep = ref.invariants(cfg, params, states[0], states[-1])           # exact conservation over the whole horizon
    assert rep["ok"], rep
    deaths = np.array([np.asarray(ev["died"]) for ev in events])
    births = np.array([np.asarray(ev["born"]) for ev in events])
    assert (deaths.sum(0) >= 3).all() and (births.sum(0) >= 3).all()  # every slot died and was reborn repeatedly
    with RunStore(uni / "store", MAIN) as st:
        assert st.checkpoints()[-1]["state_sha"] == canon.state_hash(states[-1], cfg)


def test_artifacts_and_modifications_survive_agent_turnover(uni):
    cfg, params, states, events = _trajectory(uni)
    died = np.array([np.asarray(ev["died"]) > 0 for ev in events])     # [T, A], tick t -> t + 1
    ev_ = Evaluator(uni)
    ts = ev_.tracker_state(ev_.checkpoints()[-1]["state_sha"])
    live = {i: ts.info[i].created for i in ts.live_ids()}
    assert live
    # an artifact that every body alive at its creation has since outlived: all slots died after its creation
    def all_died_after(t):
        return all(died[t:, a].any() for a in range(cfg.n_agents))
    survivors = [i for i, c in live.items() if all_died_after(c) and c < TICKS // 2]
    assert survivors, f"no artifact outlived a full turnover: {live}"
    oldest = min(survivors, key=lambda i: live[i])
    T1 = max(int(np.flatnonzero(died[live[oldest]:, a])[0]) + live[oldest] + 1 for a in range(cfg.n_agents))
    final = states[-1]
    assert (ts.art == oldest).any()
    # inscriptions present when every slot had turned over persist to the end with the same content
    m1, mF = np.asarray(states[T1]["cell_mark"]), np.asarray(final["cell_mark"])
    kept_marks = int(((m1 > 0) & (m1 == mF)).sum())
    assert kept_marks > 0
    # the world carries its accumulated modification: matter is displaced from the initial state at the end
    assert int(np.abs(np.asarray(final["cell_matter"]).astype(np.int64) -
                      np.asarray(states[0]["cell_matter"])).sum()) > 0
    lines = [json.loads(x) for x in (uni / "telemetry" / "universe_epochs.jsonl").read_text().splitlines()]
    assert lines[-1]["artifacts"]["live"] == len(live)
    assert lines[-1]["artifacts"]["survivors_from_earlier_epochs"] >= 1


def _groups(blob: bytes):
    sec = unpack_blob(blob)
    pl = serialization.msgpack_restore(serialization.msgpack_restore(sec["learner"])["pl"])
    return pl["ls"]["groups"], json.loads(sec["harness"])


def _flat(tree):
    out = []
    if isinstance(tree, dict):
        for k in sorted(tree):
            out += _flat(tree[k])
    else:
        out.append(np.asarray(tree))
    return out


@pytest.mark.parametrize("newborn", ["inherit", "newcomer"])
def test_learner_state_across_deaths_follows_the_declared_newborn_policy(tmp_path, newborn):
    root = tmp_path / newborn
    u = Universe.create(root, tiny_spec(newborn=newborn))
    assert u.run(256) == "paused"
    u.close()
    with RunStore(root / "store", MAIN) as st:
        ck = st.checkpoints()
        blobs = [st.load_learner(c["learner_sha"]) for c in ck]
    acc = [Accounting.from_json(_groups(b)[1]["accounting"]) for b in blobs]
    s = 0                                                               # slot 0 is a PPO slot
    for i in range(1, len(ck)):
        g0, g1 = _groups(blobs[i - 1])[0][str(s)], _groups(blobs[i])[0][str(s)]
        births = acc[i].slot["births"][s] - acc[i - 1].slot["births"][s]
        m0, m1 = acc[i - 1].slot_mind[s], acc[i].slot_mind[s]
        upd1 = acc[i].minds[m1]["updates"]
        assert int(np.asarray(g1["n_updates"])) == upd1                  # the group's update count is the mind's
        if newborn == "inherit":
            assert m1 == m0 and acc[i].minds[m1]["bodies"] == 1 + acc[i].slot["births"][s]
            assert int(np.asarray(g1["n_updates"])) >= int(np.asarray(g0["n_updates"]))   # knowledge carried on
        elif births:
            assert m1 != m0 and acc[i].minds[m0]["retired_tick"] is not None
            same = all(np.array_equal(a, b) for a, b in zip(_flat(g0["params"]), _flat(g1["params"])))
            assert not same                                             # a fresh mind, not the retired one


def test_tracker_trimming_does_not_change_tracking(tmp_path):
    """EpochStats moves retired lineage out of the tracker state at every epoch end; tracking (ids on the grid, live
    ids and their creation ticks, record ids) is identical to an untrimmed tracker on the same trajectory."""
    from crucible6 import gen
    cfg = tiny_cfg(agent_energy_init=200)
    params, state0, _, _ = gen.generate_admitted(cfg, 5)
    r = np.random.default_rng(1)
    N, B, S = schema.n_actions(cfg), schema.utter_bandwidth(cfg), cfg.n_symbols
    kinds = ("random",) * cfg.n_agents
    a1, a2 = Accounting(kinds, "inherit"), Accounting(kinds, "inherit")
    e1 = EpochStats(cfg, params, state0, epoch_ticks=16)
    e2 = EpochStats(cfg, params, state0, epoch_ticks=10 ** 9)
    s = state0
    archived = 0
    for t in range(480):
        a = r.integers(0, N, cfg.n_agents).astype(np.int32)
        u = r.integers(0, S + 1, (cfg.n_agents, B)).astype(np.int32)
        s1, ev = ref.step(cfg, params, s, a, u)
        valid = np.asarray(s["agent_alive"]) > 0
        born, died = np.asarray(ev["born"]) > 0, np.asarray(ev["died"]) > 0
        for acc_, es in ((a1, e1), (a2, e2)):
            acc_.tick(t + 1, valid, born, died)
            es.on_tick(s, s1, ev, valid, born, died, acc_.slot_mind)
        if (t + 1) % 16 == 0:
            e1.end_epoch(s1, a1)
            archived += len(e1.lineage_outbox)
            e1.lineage_outbox = []
        assert np.array_equal(e1.ts.art, e2.ts.art) and np.array_equal(e1.ts.part, e2.ts.part)
        assert {i: e1.ts.info[i].created for i in e1.ts.live_ids()} == \
               {i: e2.ts.info[i].created for i in e2.ts.live_ids()}
        if e1.ts.book is not None:
            assert np.array_equal(e1.ts.book.rid, e2.ts.book.rid)
        s = s1
    assert archived > 0 and len(e1.ts.info) < len(e2.ts.info)            # trimming happened and bounded the state


def test_a_mode_a_family_world_runs_persistently(tmp_path):
    """Shared physics: a Family A world (gen.disc, the Mode A generator) runs as a persistent universe on the same
    transition; v1 worlds have no respawn, so it is a pure persistence test."""
    spec = UniverseSpec(world=family_world("A-thermal", 11), slots=("random", "random"), rollout=16, epoch_ticks=32,
                        checkpoint_every=64, chunk_ticks=32)
    u = Universe.create(tmp_path / "fam", spec)
    assert u.cfg.m2 is None and u.cfg.m3 is None                       # the families' v1 profile
    assert u.run(192) == "paused"
    u.close()
    assert (tmp_path / "fam" / "evaluator" / "world_record.json").is_file()
    with RunStore(tmp_path / "fam" / "store", MAIN) as st:
        assert st.verify(step_fn=make_step(st.cfg, "ref"))["ticks"] == 192
        assert int(st.manifest["meta"]["universe"]["world"]["seed_requested"]) == 11


def test_unimplemented_conditions_are_refused(tmp_path):
    for cond in ("autonomous_curriculum", "learner_generated_challenges"):
        with pytest.raises(NotImplementedError):
            Universe.create(tmp_path / cond, tiny_spec(condition=cond))
    with pytest.raises(ValueError):
        Universe.create(tmp_path / "bad", tiny_spec(condition="task_list"))
    assert not (tmp_path / "autonomous_curriculum" / "universe.json").exists()
