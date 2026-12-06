"""Artifact identity, lineage and attribution across ticks (INTERFACE_CONTRACTS_v2 6.3; ruling L4).

Synthetic state sequences test the identity rules exactly (create, merge keeps the older id, split keeps the id
on the larger part, ties, dissolve, PUSH advection through ``origin``, marks as records, attribution); the last
tests run the tracker on states produced by the real reference backend (crucible6.ref, v2 world).
"""
import numpy as np
import pytest

from crucible6.artifacts import ArtifactSpec, Tracker, TrackerState, footprint, shape_hash, track_sequence
from crucible6.artifacts.trackd.primitives import bond_slot

H, W, K = 6, 8, 2
SPEC = ArtifactSpec(H=H, W=W, A=2, K=K, NA=2, n_symbols=2, v2=True)
A_ATTACH0 = SPEC.a_attach(0)


def st(tick, bonds=(), marks=(), matter=None):
    s = {"tick": np.int64(tick), "cell_bond": np.zeros((H, W, 2), np.int32), "cell_mark": np.zeros((H, W), np.int32),
         "cell_matter": np.ones((H, W, K), np.int32) if matter is None else matter,
         "cell_heat": np.zeros((H, W), np.int32)}
    for a, b, strength in bonds:
        oy, ox, ch = bond_slot(a, b)
        s["cell_bond"][oy, ox, ch] = strength
    for c, v in marks:
        s["cell_mark"][c] = v
    return s


def ev(origin=None, acts=(0, 0), ok=(0, 0), front=((-1, -1), (-1, -1)), adir=(-1, -1)):
    e = {"actions": np.asarray(acts, np.int32), "ok": np.asarray(ok, np.int32),
         "act_front": np.asarray(front, np.int32), "act_dir": np.asarray(adir, np.int32)}
    if origin is not None:
        e["origin"] = np.asarray(origin, np.int32)
    return e


def chain(cells, s=1):
    return [(a, b, s) for a, b in zip(cells, cells[1:])]


def kinds(recs):
    return [(r["kind"], r["id"]) for r in recs if r["kind"] not in ("modify", "use")]


def test_create_assigns_fresh_ids_in_label_order_and_never_reuses_them():
    tr = Tracker(SPEC)
    ts = tr.init(st(0))
    assert ts.init_records == () and ts.next_id == 1
    ts, r = tr.step(ts, st(1, chain([(4, 1), (4, 2)]) + chain([(1, 5), (1, 6)])), ev())
    assert kinds(r) == [("create", 1), ("create", 2)]          # (1,5) has the smaller canonical label
    assert ts.art[1, 5] == 1 and ts.art[4, 1] == 2
    ts, r = tr.step(ts, st(2, chain([(4, 1), (4, 2)])), ev())
    assert kinds(r) == [("dissolve", 1)]
    ts, r = tr.step(ts, st(3, chain([(4, 1), (4, 2)]) + chain([(1, 5), (1, 6)])), ev())
    assert kinds(r) == [("create", 3)] and ts.art[1, 5] == 3     # ids are never reused
    assert ts.info[1].dissolved == 2 and ts.info[3].created == 3


def test_merge_keeps_the_older_id_and_records_absorbed_and_parts():
    tr = Tracker(SPEC)
    ts = tr.init(st(0))
    a, b, c = [(2, 1), (2, 2)], [(2, 4), (2, 5)], [(4, 3), (5, 3)]
    ts, _ = tr.step(ts, st(1, chain(b)), ev())                   # id 1 (b)
    ts, _ = tr.step(ts, st(2, chain(b) + chain(a)), ev())        # id 2 (a)
    ts, _ = tr.step(ts, st(3, chain(b) + chain(a) + chain(c)), ev())  # id 3 (c)
    bonds = chain(b) + chain(a) + chain(c) + [((2, 2), (2, 3), 1), ((2, 3), (2, 4), 1), ((2, 3), (3, 3), 1),
                                               ((3, 3), (4, 3), 1)]
    ts, r = tr.step(ts, st(4, bonds), ev())
    merges = [x for x in r if x["kind"] == "merge"]
    assert len(merges) == 1 and merges[0]["id"] == 1 and merges[0]["absorbed"] == [2, 3]
    assert set(np.unique(ts.art[ts.art > 0])) == {1}
    assert ts.part[2, 1] == 2 and ts.part[2, 4] == 1 and ts.part[5, 3] == 3 and ts.part[2, 3] == 1
    assert ts.info[2].merged_into == 1 and ts.info[3].merged_into == 1 and ts.info[1].absorbed == (2, 3)
    assert footprint(ts, 1, part=2).sum() == 2 and footprint(ts, 1).sum() == 8


def test_split_keeps_the_id_on_the_larger_part():
    tr = Tracker(SPEC)
    cells = [(3, x) for x in range(1, 6)]
    ts = tr.init(st(0))
    ts, _ = tr.step(ts, st(1, chain(cells)), ev())
    bonds = chain(cells[:2]) + chain(cells[2:])                  # 2 + 3 cells
    ts, r = tr.step(ts, st(2, bonds), ev())
    assert kinds(r) == [("split", 2)] and r[0]["parents"] == [1]
    assert ts.art[3, 3] == 1 and ts.art[3, 1] == 2 and ts.part[3, 1] == 1


def test_split_tie_goes_to_the_smallest_canonical_label():
    tr = Tracker(SPEC)
    cells = [(3, x) for x in range(1, 5)]
    ts = tr.init(st(0))
    ts, _ = tr.step(ts, st(1, chain(cells)), ev())
    ts, r = tr.step(ts, st(2, chain(cells[:2]) + chain(cells[2:])), ev())
    assert ts.art[3, 1] == 1 and ts.art[3, 3] == 2 and kinds(r) == [("split", 2)]


def test_push_advection_keeps_the_id_through_origin():
    tr = Tracker(SPEC)
    cells = [(2, 2), (2, 3)]
    ts = tr.init(st(0, chain(cells)))
    assert [r["kind"] for r in ts.init_records] == ["create"] and ts.init_records[0]["init"]
    origin = np.arange(H * W).reshape(H, W)
    origin[2, 2] = -1                                             # pushed east by one: (2,4) <- (2,3) <- (2,2)
    origin[2, 3] = 2 * W + 2
    origin[2, 4] = 2 * W + 3
    push = SPEC.a_push
    ts, r = tr.step(ts, st(1, chain([(2, 3), (2, 4)])),
                    ev(origin, acts=(push, 0), ok=(1, 0), front=((2, 2), (-1, -1)), adir=(1, -1)))
    assert kinds(r) == [] and ts.art[2, 3] == 1 and ts.art[2, 4] == 1 and ts.art[2, 2] == 0
    assert [(x["kind"], x["id"], x["agents"]) for x in r] == [("use", 1, {0: 1})]
    # disjoint cells without an origin map: identity is lost (dissolve + create)
    ts2 = tr.init(st(0, chain(cells)))
    ts2, r2 = tr.step(ts2, st(1, chain([(2, 4), (2, 5)])), ev())
    assert kinds(r2) == [("create", 2), ("dissolve", 1)]         # disjoint cells: identity needs the origin map


def test_marked_cell_is_a_singleton_record_artifact():
    tr = Tracker(SPEC)
    ts = tr.init(st(0))
    mark = SPEC.a_mark(2)
    ts, r = tr.step(ts, st(1, marks=[((4, 6), 2)]), ev(acts=(0, mark), ok=(0, 1), front=((-1, -1), (4, 6)),
                                                       adir=(-1, 1)))
    assert kinds(r) == [("create", 1)] and r[0]["agents"] == {1: 1} and r[0]["marks"] == 1
    assert ts.info[1].builders == {1: 1}
    ts, r = tr.step(ts, st(2), ev())
    assert kinds(r) == [("dissolve", 1)]


def test_attribution_build_use_and_failed_actions():
    tr = Tracker(SPEC)
    ts = tr.init(st(0))
    # agent 0 facing east at (3,1): front f = (3,2); ATTACH(rel 0 = left of f) -> g = (2,2)
    f, g = (3, 2), (2, 2)
    assert SPEC.edge_target(f, 1, 0) == g
    ts, r = tr.step(ts, st(1, [(f, g, 1)]), ev(acts=(A_ATTACH0, SPEC.a_activate), ok=(1, 0),
                                               front=(f, (2, 3)), adir=(1, 3)))
    assert kinds(r) == [("create", 1)] and r[0]["agents"] == {0: 1}
    assert ts.info[1].builders == {0: 1} and ts.info[1].users == {}
    ts, r = tr.step(ts, st(2, [(f, g, 1)]), ev(acts=(SPEC.a_activate, SPEC.a_activate), ok=(1, 1),
                                               front=(g, (4, 4)), adir=(0, 2)))
    assert [(x["kind"], x["agents"]) for x in r] == [("use", {0: 1})]   # agent 1 activated a loose cell
    # DETACH that dissolves the artifact is credited to the dissolved id (content belonged to it)
    ts, r = tr.step(ts, st(3), ev(acts=(SPEC.a_detach(0), 0), ok=(1, 0), front=(f, (-1, -1)), adir=(1, -1)))
    assert [(x["kind"], x["id"]) for x in r] == [("dissolve", 1), ("modify", 1)]
    assert ts.info[1].builders == {0: 2}


def test_merge_record_names_the_incorporating_agent():
    tr = Tracker(SPEC)
    ts = tr.init(st(0, chain([(2, 1), (2, 2)]) + chain([(2, 4), (2, 5)])))
    # agent 1 at (1,3) facing south: f = (2,3); ATTACH rel 0 (left of facing south = east) -> g = (2,4)
    f = (2, 3)
    g = SPEC.edge_target(f, 2, 0)
    assert g == (2, 4)
    bonds = chain([(2, 1), (2, 2)]) + chain([(2, 4), (2, 5)]) + [(f, g, 1), ((2, 2), f, 1)]
    ts, r = tr.step(ts, st(1, bonds), ev(acts=(0, A_ATTACH0), ok=(0, 1), front=((-1, -1), f), adir=(-1, 2)))
    m = [x for x in r if x["kind"] == "merge"][0]
    assert m["id"] == 1 and m["absorbed"] == [2] and m["agents"] == {1: 1}
    assert ts.info[2].incorporated_by == {1: 1} and ts.info[1].builders == {1: 1}


def test_step_is_pure_and_state_serialises_exactly():
    tr = Tracker(SPEC)
    ts = tr.init(st(0, chain([(1, 1), (1, 2), (1, 3)])))
    art0, part0, info0 = ts.art.copy(), ts.part.copy(), {k: v.to_json() for k, v in ts.info.items()}
    ts1, _ = tr.step(ts, st(1, chain([(1, 1), (1, 2)])),
                     ev(acts=(SPEC.a_detach(1), 0), ok=(1, 0), front=((1, 2), (-1, -1)), adir=(1, -1)))
    assert np.array_equal(ts.art, art0) and np.array_equal(ts.part, part0)
    assert {k: v.to_json() for k, v in ts.info.items()} == info0      # input lineage untouched
    blob = ts1.to_bytes()
    back = TrackerState.from_bytes(blob)
    assert back.to_bytes() == blob and back.sha256() == ts1.sha256()
    assert np.array_equal(back.art, ts1.art) and back.next_id == ts1.next_id


def test_resume_from_serialised_tracker_state_is_exact():
    rng = np.random.default_rng(5)
    states, events = [st(0)], []
    for t in range(1, 30):
        B = (rng.random((H, W, 2)) < 0.35).astype(np.int32)
        B[:, -1, 0] = 0
        B[-1, :, 1] = 0
        s = st(t)
        s["cell_bond"] = B
        states.append(s)
        events.append(ev())
    ts_full, rec_full = track_sequence(SPEC, states, events)
    ts_half, rec_half = track_sequence(SPEC, states[:16], events[:15])
    ts_res = TrackerState.from_bytes(ts_half.to_bytes())
    tr = Tracker(SPEC)
    rec_rest = []
    for s, e in zip(states[16:], events[15:]):
        ts_res, r = tr.step(ts_res, s, e)
        rec_rest.extend(r)
    assert ts_res.to_bytes() == ts_full.to_bytes() and rec_half + rec_rest == rec_full


def test_shape_hash_is_translation_and_rotation_invariant_but_sees_content():
    m = np.zeros((H, W, K), np.int32)
    m[1, 1] = (2, 0)
    m[1, 2] = (1, 1)
    m[2, 2] = (0, 3)
    s1 = st(0, [((1, 1), (1, 2), 2), ((1, 2), (2, 2), 1)], matter=m)
    mask1 = np.zeros((H, W), bool)
    mask1[1, 1] = mask1[1, 2] = mask1[2, 2] = True
    m2 = np.zeros((H, W, K), np.int32)          # rotated 90 degrees and translated
    m2[3, 5] = (2, 0)
    m2[4, 5] = (1, 1)
    m2[4, 4] = (0, 3)
    s2 = st(0, [((3, 5), (4, 5), 2), ((4, 5), (4, 4), 1)], matter=m2)
    mask2 = np.zeros((H, W), bool)
    mask2[3, 5] = mask2[4, 5] = mask2[4, 4] = True
    assert shape_hash(s1, mask1) == shape_hash(s2, mask2)
    s3 = st(0, [((3, 5), (4, 5), 1), ((4, 5), (4, 4), 1)], matter=m2)        # different bond strength
    assert shape_hash(s3, mask2) != shape_hash(s2, mask2)
    m4 = m2.copy()
    m4[4, 4] = (1, 2)
    assert shape_hash(st(0, [((3, 5), (4, 5), 2), ((4, 5), (4, 4), 1)], matter=m4), mask2) != shape_hash(s2, mask2)


# ---------------------------------------------------------------------------------------------- real ref v2
ref2 = pytest.importorskip("crucible6.ref.step2")


def _v2_world():
    from crucible6.gen.handmade import tiny_config, tiny_params, tiny_state
    from crucible6.gen.schema2 import M2Config
    cfg = tiny_config(H=6, W=7, n_agents=2, n_species=2, n_atoms=2, m2=M2Config())
    params = tiny_params(cfg, [[1, 0], [0, 1]], mu=[10, 10], v2={"species_bond_aff": [3, 0]})
    matter = np.zeros((6, 7, 2), np.int32)
    for c in ((2, 2), (2, 3), (2, 4)):
        matter[c][0] = 2
    state = tiny_state(cfg, matter=matter, agents=[{"pos": (3, 2), "dir": 0, "energy": 500},
                                                    {"pos": (1, 4), "dir": 2, "energy": 500}])
    return cfg, params, state


def test_tracker_on_reference_backend_states_attributes_builders():
    from crucible6 import ref
    cfg, params, state = _v2_world()
    sp = ArtifactSpec.from_config(cfg)
    tr = Tracker(sp)
    ts = tr.init(state)
    # agent 0 at (3,2) facing north: f = (2,2); ATTACH rel 2 (right of north = east) -> g = (2,3)
    # agent 1 at (1,4) facing south: f = (2,4); ATTACH rel 2 (right of south = west) -> g = (2,3)
    s1, e1 = ref.step(cfg, params, state, np.array([sp.a_attach(2), 0], np.int32))
    ts, r = tr.step(ts, s1, e1)
    assert kinds(r) == [("create", 1)] and r[0]["agents"] == {0: 1}
    s2, e2 = ref.step(cfg, params, s1, np.array([0, sp.a_attach(2)], np.int32))
    ts, r = tr.step(ts, s2, e2)
    assert kinds(r) == [] and ts.info[1].builders == {0: 1, 1: 1}
    assert int((ts.art == 1).sum()) == 3
    assert ref.invariants(cfg, params, state, s2)["ok"]
