"""Records as artifacts (INTERFACE_CONTRACTS_v4 3.5, 3.8): author and reader attribution, records moving with their
matter and dying with it, same-tick ordering, exact resume, copy detection, and the record removal probe with matched
placebos (D6-21), on the reference backend (ref v4)."""
import numpy as np
import pytest

from crucible6 import ref, rng, schema
from crucible6.artifacts import ArtifactSpec, Tracker, TrackerState, ref_backend, shape_hash
from crucible6.artifacts import probe as pr
from crucible6.config import M2Config, M3Config
from crucible6.gen import schema3, schema4
from crucible6.gen.handmade import set_bond, tiny_config, tiny_params, tiny_state
from crucible6.gen.schema4 import M4Config
from crucible6.schema import A_WAIT

N_, E_, S_, W_ = 0, 1, 2, 3


def world(n_agents=3, H=9, W=9, n_symbols=4, bandwidth=2):
    cfg = tiny_config(H=H, W=W, n_agents=n_agents, n_species=2, n_atoms=2, n_symbols=n_symbols,
                      m2=M2Config(law_conditions=False), m3=M3Config(push_pool=False, bandwidth=bandwidth),
                      m4=M4Config())
    p = tiny_params(cfg, [[1, 0], [0, 1]], mu=(10, 10), mass=(3, 50), v2={"species_bond_aff": [3, 3]})
    return cfg, p


def agents(*specs):
    return [dict(pos=s[0], dir=s[1], energy=s[2]) for s in specs]


def silent(cfg):
    return np.zeros((cfg.n_agents, schema3.bandwidth(cfg)), np.int32)


def acts(cfg, *ids):
    return np.array(list(ids) + [A_WAIT] * (cfg.n_agents - len(ids)), np.int32)


def order_fn(cfg, p):
    return lambda t: rng.agent_order(np, p["seed"], np.int64(t), cfg.n_agents)


def tick_with_order(cfg, p, first, second):
    for t in range(200):
        o = [int(v) for v in rng.agent_order(np, p["seed"], np.int64(t), cfg.n_agents)]
        if o.index(first) < o.index(second):
            return t
    raise AssertionError("no such tick")


def run(cfg, p, tr, ts, s, *ids):
    s1, ev = ref.step(cfg, p, s, acts(cfg, *ids), utter=silent(cfg))
    assert ref.invariants(cfg, p, s, s1)["ok"]
    ts1, recs = tr.step(ts, s1, ev)
    return s1, ev, ts1, recs


def kinds(recs, k):
    return [r for r in recs if r["kind"] == k]


def base_state(cfg, specs, matter_cells=((4, 5),), record=None, speech=None, tick=0):
    m = np.zeros((cfg.height, cfg.width, 2), np.int32)
    for c in matter_cells:
        m[c][0] = 1
    s = tiny_state(cfg, matter=m, agents=agents(*specs), record=record, tick=tick)
    if speech is not None:
        for i, sp in speech.items():
            s["agent_speech"][i, :len(sp)] = sp
    return s


def test_spec_decodes_v4_actions_from_the_schema_table():
    cfg, p = world()
    sp = ArtifactSpec.from_config(cfg)
    assert sp.n_actions == schema.n_actions(cfg) and sp.record_len == 16
    assert sp.decode(schema4.a_inscribe(cfg)) == ("INSCRIBE", 0) and sp.decode(schema4.a_read(cfg)) == ("READ", 0)
    assert sp.action_id("INSCRIBE") == schema4.a_inscribe(cfg) and sp.a_activate == schema.a_activate(cfg)


def test_author_and_reader_attribution():
    cfg, p = world()
    tr = Tracker(cfg, order=order_fn(cfg, p))
    s = base_state(cfg, [((4, 4), E_, 200), ((4, 6), W_, 200)], speech={0: [3, 1, 4]})
    ts = tr.init(s)
    assert ts.book is not None and ts.init_records == ()
    s, ev, ts, recs = run(cfg, p, tr, ts, s, schema4.a_inscribe(cfg))
    ins = kinds(recs, "inscribe")
    assert len(ins) == 1 and ins[0]["author"] == 0 and ins[0]["cell"] == [4, 5] and ins[0]["n_symbols"] == 3
    rid = ins[0]["record_id"]
    assert ts.book.info[rid].content[:3] == (3, 1, 4) and ts.book.info[rid].tick == 1
    cr = kinds(recs, "create")
    assert len(cr) == 1 and cr[0]["agents"] == {0: 1} and cr[0]["records"] == 1     # a record is an artifact
    aid = int(ts.art[4, 5])
    assert ts.info[aid].builders == {0: 1}
    s, ev, ts, recs = run(cfg, p, tr, ts, s, A_WAIT, schema4.a_read(cfg))
    rd = kinds(recs, "read")
    assert len(rd) == 1 and rd[0]["reader"] == 1 and rd[0]["record_id"] == rid and rd[0]["author"] == 0
    assert rd[0]["inscribed_tick"] == 1 and not rd[0]["ambiguous"]
    assert ts.book.info[rid].readers == [(2, 1)] and ts.info[aid].users == {1: 1}


@pytest.mark.parametrize("writer_first", [True, False])
def test_same_tick_inscribe_and_read_follow_the_action_order(writer_first):
    cfg, p = world()
    rec = np.zeros((9, 9, 16), np.int32)
    rec[4, 5, :2] = (2, 2)                                   # an old record: content X
    t = tick_with_order(cfg, p, 0, 1) if writer_first else tick_with_order(cfg, p, 1, 0)
    s = base_state(cfg, [((4, 4), E_, 200), ((4, 6), W_, 200)], record=rec, speech={0: [3, 3, 3]}, tick=t)
    for order in (order_fn(cfg, p), None):
        tr = Tracker(cfg, order=order)
        ts = tr.init(s)
        old = int(ts.book.rid[4, 5])
        s1, ev, ts1, recs = run(cfg, p, tr, ts, s, schema4.a_inscribe(cfg), schema4.a_read(cfg))
        got = tuple(int(v) for v in s1["agent_read"][1])
        rd = kinds(recs, "read")[0]
        new = kinds(recs, "inscribe")[0]["record_id"]
        assert ts1.book.info[rd["record_id"]].content == got                 # attributed to what was read
        assert rd["record_id"] == (new if writer_first else old) and rd["author"] == (0 if writer_first else None)
        dead = kinds(recs, "record_destroyed")
        assert [(d["record_id"], d["cause"], d["by"]) for d in dead] == [(old, "overwritten", 0)]


def test_read_then_pushed_in_the_same_tick_keeps_the_record_id():
    cfg, p = world()
    rec = np.zeros((9, 9, 16), np.int32)
    rec[4, 5, :2] = (1, 2)
    t = tick_with_order(cfg, p, 0, 1)                        # the reader acts before the pusher
    s = base_state(cfg, [((3, 5), S_, 200), ((4, 4), E_, 200)], record=rec, tick=t)
    tr = Tracker(cfg, order=order_fn(cfg, p))
    ts = tr.init(s)
    rid = int(ts.book.rid[4, 5])
    aid = int(ts.art[4, 5])
    s1, ev, ts1, recs = run(cfg, p, tr, ts, s, schema4.a_read(cfg), schema.a_push(cfg))
    assert ev["ok"][:2].tolist() == [1, 1] and s1["cell_record"][4, 6, :2].tolist() == [1, 2]
    rd = kinds(recs, "read")[0]
    assert rd["record_id"] == rid and rd["cell"] == [4, 5]
    mv = kinds(recs, "record_moved")
    assert mv == [{"tick": t + 1, "kind": "record_moved", "record_id": rid, "author": None, "from": [4, 5],
                   "to": [4, 6]}]
    assert int(ts1.book.rid[4, 6]) == rid and int(ts1.art[4, 6]) == aid       # artifact id kept through origin
    assert ts1.info[aid].users == {0: 1, 1: 1}                                # read + push both attributed


def test_pushed_then_read_in_the_same_tick_reads_the_moved_record():
    cfg, p = world()
    rec = np.zeros((9, 9, 16), np.int32)
    rec[4, 5, :2] = (1, 2)
    t = tick_with_order(cfg, p, 1, 0)                        # the pusher acts first: the record arrives at (4, 6)
    s = base_state(cfg, [((3, 6), S_, 200), ((4, 4), E_, 200)], record=rec, tick=t)
    tr = Tracker(cfg, order=order_fn(cfg, p))
    ts = tr.init(s)
    rid = int(ts.book.rid[4, 5])
    s1, ev, ts1, recs = run(cfg, p, tr, ts, s, schema4.a_read(cfg), schema.a_push(cfg))
    assert ev["ok"][:2].tolist() == [1, 1] and s1["agent_read"][0, :2].tolist() == [1, 2]
    rd = kinds(recs, "read")[0]
    assert rd["record_id"] == rid and rd["cell"] == [4, 6]


def test_record_destroyed_mid_read_is_read_then_cleared():
    cfg, p = world()
    rec = np.zeros((9, 9, 16), np.int32)
    rec[4, 5, :3] = (4, 4, 4)
    s = base_state(cfg, [((4, 4), E_, 200), ((5, 5), N_, 200)], record=rec)
    tr = Tracker(cfg, order=order_fn(cfg, p))
    ts = tr.init(s)
    rid = int(ts.book.rid[4, 5])
    s1, ev, ts1, recs = run(cfg, p, tr, ts, s, schema4.a_read(cfg), schema.a_grasp(cfg, 0))
    assert ev["ok"][:2].tolist() == [1, 1] and not s1["cell_record"].any()      # read, then cleared in 5.7
    rd = kinds(recs, "read")[0]
    assert rd["record_id"] == rid and ts1.book.info[rid].readers == [(1, 0)]
    dead = kinds(recs, "record_destroyed")
    assert [(d["record_id"], d["cause"]) for d in dead] == [(rid, "cleared")]
    assert ts1.book.info[rid].destroyed["cause"] == "cleared" and ts1.book.info[rid].cell_now is None
    assert kinds(recs, "dissolve")                                              # the artifact dissolved too


def test_transient_record_read_within_its_own_tick():
    cfg, p = world()
    t = None
    for tt in range(400):
        o = [int(v) for v in rng.agent_order(np, p["seed"], np.int64(tt), 3)]
        if o.index(0) < o.index(2) < o.index(1):                       # write, read, then grasp the last unit
            t = tt
            break
    assert t is not None
    s = base_state(cfg, [((4, 4), E_, 200), ((5, 5), N_, 200), ((4, 6), W_, 200)], speech={0: [2, 4]}, tick=t)
    tr = Tracker(cfg, order=order_fn(cfg, p))
    ts = tr.init(s)
    s1, ev, ts1, recs = run(cfg, p, tr, ts, s, schema4.a_inscribe(cfg), schema.a_grasp(cfg, 0), schema4.a_read(cfg))
    assert ev["ok"].tolist() == [1, 1, 1] and not s1["cell_record"].any()
    new = kinds(recs, "inscribe")[0]["record_id"]
    rd = kinds(recs, "read")[0]
    assert rd["record_id"] == new and rd["author"] == 0
    dead = kinds(recs, "record_destroyed")
    assert [(d["record_id"], d["cause"]) for d in dead] == [(new, "transient")]


def test_erase_by_a_blank_inscription_and_overwrite():
    cfg, p = world()
    rec = np.zeros((9, 9, 16), np.int32)
    rec[4, 5, :2] = (1, 1)
    s = base_state(cfg, [((4, 4), E_, 200)], record=rec)
    tr = Tracker(cfg)
    ts = tr.init(s)
    rid = int(ts.book.rid[4, 5])
    s1, ev, ts1, recs = run(cfg, p, tr, ts, s, schema4.a_inscribe(cfg))         # blank buffer: erases
    assert ev["ok"][0] == 1 and not s1["cell_record"].any()
    assert [(d["record_id"], d["cause"], d["by"]) for d in kinds(recs, "record_destroyed")] == [(rid, "erased", 0)]
    s1["agent_speech"][0, :2] = (3, 2)
    s2, ev, ts2, recs = run(cfg, p, tr, ts1, s1, schema4.a_inscribe(cfg))
    r2 = kinds(recs, "inscribe")[0]["record_id"]
    s2["agent_speech"][0, :2] = (1, 4)
    s3, ev, ts3, recs = run(cfg, p, tr, ts2, s2, schema4.a_inscribe(cfg))
    assert [(d["record_id"], d["cause"], d["by"]) for d in kinds(recs, "record_destroyed")] == [(r2, "overwritten", 0)]
    assert not kinds(recs, "record_unexplained")


def test_book_serialises_exactly_and_resume_matches():
    cfg, p = world()
    tr = Tracker(cfg, order=order_fn(cfg, p))
    s = base_state(cfg, [((4, 4), E_, 300), ((4, 6), W_, 300)], speech={0: [1, 2, 3, 4]})
    seq = [(schema4.a_inscribe(cfg), A_WAIT), (A_WAIT, schema4.a_read(cfg)), (A_WAIT, schema4.a_read(cfg)),
           (schema.a_grasp(cfg, 0), A_WAIT), (A_WAIT, A_WAIT)]
    ts = tr.init(s)
    states, evs = [s], []
    for a in seq:
        s, ev = ref.step(cfg, p, s, acts(cfg, *a), utter=silent(cfg))
        states.append(s)
        evs.append(ev)
    full, recs_full = ts, list(ts.init_records)
    for s_, e_ in zip(states[1:], evs):
        full, r = tr.step(full, s_, e_)
        recs_full += r
    half = ts
    recs_half = []
    for s_, e_ in zip(states[1:3], evs[:2]):
        half, r = tr.step(half, s_, e_)
        recs_half += r
    back = TrackerState.from_bytes(half.to_bytes())
    assert back.to_bytes() == half.to_bytes() and back.book is not None
    for s_, e_ in zip(states[3:], evs[2:]):
        back, r = tr.step(back, s_, e_)
        recs_half += r
    assert back.to_bytes() == full.to_bytes() and recs_half == recs_full
    rid = [r for r in recs_full if r["kind"] == "inscribe"][0]["record_id"]
    assert full.book.info[rid].readers == [(2, 1), (3, 1)] and full.book.info[rid].destroyed["cause"] == "cleared"


def test_shape_hash_sees_record_content_for_copy_detection():
    cfg, p = world()
    rec = np.zeros((9, 9, 16), np.int32)
    rec[2, 2, :3] = (1, 2, 3)
    rec[6, 6, :3] = (1, 2, 3)
    rec[6, 2, :3] = (3, 2, 1)
    s = base_state(cfg, [((0, 0), E_, 10)], matter_cells=((2, 2), (6, 6), (6, 2)), record=rec)
    m = lambda c: np.eye(1, 81, c[0] * 9 + c[1], dtype=bool).reshape(9, 9)      # noqa: E731
    assert shape_hash(s, m((2, 2))) == shape_hash(s, m((6, 6))) != shape_hash(s, m((6, 2)))


# ---------------------------------------------------------------------------------------------- removal probe
def _reader_world():
    """A reader faces the record cell (4, 5) and READs every tick; K = 8 other records with the same symbol count lie
    within distance 2, never read."""
    cfg, p = world(H=11, W=11)
    m = np.zeros((11, 11, 2), np.int32)
    rec = np.zeros((11, 11, 16), np.int32)
    target = (4, 5)
    others = [(2, 3), (2, 5), (2, 7), (6, 3), (6, 5), (6, 7), (4, 3), (4, 7)]
    for c in [target] + others:
        m[c][0] = 1
        rec[c][:3] = (2, 3, 4)
    s = tiny_state(cfg, matter=m, record=rec, agents=agents(((5, 5), N_, 400)))
    return cfg, p, s, target, others


def test_record_removal_with_matched_placebos_open_and_closed_loop():
    cfg, p, s, target, others = _reader_world()
    be = ref_backend(cfg, p)
    F = np.zeros((11, 11), bool)
    F[target] = True
    placebos = pr.matched_record_placebos(s, F, 8, d_max=2)
    assert len(placebos) == 8 and all(P.sum() == 1 and not (P & F).any() for P in placebos)
    seq = np.zeros((20, cfg.n_agents), np.int32)
    seq[:, 0] = schema4.a_read(cfg)
    rep = pr.placebo_distribution_test(be, s, F, placebos, seq, 20, mode="unrecord", outcome="reads", margin=2,
                                       secondary=())
    assert rep["test"]["totals"] == [20, 0] and rep["placebo_max"] == 0 and rep["functional"]
    assert rep["test"]["probe_sink_energy"] == 0
    assert all(pl["totals"] == [20, 20] for pl in rep["placebos"])
    # closed loop: a reader that turns away and back (2 x turn cost) after reading a record starting with symbol 2

    def factory():
        mem = {"go": False}

        def policy(state):
            a = np.zeros(cfg.n_agents, np.int32)
            k = int(state["tick"]) % 4
            if k == 1:
                mem["go"] = int(state["agent_read"][0][0]) == 2        # what the READ of the previous tick returned
            a[0] = (schema4.a_read(cfg) if k == 0 else schema.A_TURN_R if (k == 1 and mem["go"])
                    else schema.A_TURN_L if (k == 2 and mem["go"]) else A_WAIT)
            return a, np.zeros((cfg.n_agents, schema3.bandwidth(cfg)), np.int32)     # (actions, silent utter)
        return policy
    rep2 = pr.placebo_distribution_test(be, s, F, placebos, None, 24, mode="unrecord", outcome="agent_energy",
                                        margin=2, secondary=(), policy_factory=factory)
    assert rep2["actions"] == "closed_loop" and rep2["test"]["delta"] == 12 and rep2["placebo_max"] == 0
    assert rep2["functional"]
    # content control: rotating the record's symbols changes what the closed-loop reader does
    rep3 = pr.run_branches(be, s, F, "scramble", 24, policy_factory=factory)
    assert rep3["probe_sink"]["records_changed"] == 1 and rep3["effects"]["delta_agent_energy"][0] == -12
    assert rep3["first_divergence"]["O6"] is not None


def test_unrecord_keeps_matter_bonds_and_invariants():
    cfg, p, s, target, others = _reader_world()
    be = ref_backend(cfg, p)
    s["cell_matter"][4, 6, 0] = 1
    set_bond(s, target, (4, 6), 2)
    F = np.zeros((11, 11), bool)
    F[target] = True
    b, sink = pr.removal(be, s, F, "unrecord")
    assert not b["cell_record"][target].any() and b["cell_record"][others[0]].any()
    assert np.array_equal(b["cell_matter"], s["cell_matter"]) and np.array_equal(b["cell_bond"], s["cell_bond"])
    assert sink["total_energy"] == 0 and sink["records"] == 1 and sink["record_symbols"] == 3
    assert ref.invariants(cfg, p, s, b)["ok"]
    b2, sink2 = pr.removal(be, s, F, "unbond")                  # other modes clear records too
    assert not b2["cell_record"][target].any() and ref.invariants(cfg, p, s, b2)["ok"]


def test_record_placebos_need_equal_symbol_counts():
    cfg, p, s, target, others = _reader_world()
    s = {k: np.array(v, copy=True) for k, v in s.items()}
    s["cell_record"][others[0]][3] = 1                          # 4 symbols: no longer a matched placebo
    F = np.zeros((11, 11), bool)
    F[target] = True
    assert len(pr.matched_record_placebos(s, F, 8, d_max=2)) == 7
