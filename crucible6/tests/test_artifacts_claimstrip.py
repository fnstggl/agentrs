"""The E9 claim-strip helper (INTERFACE_CONTRACTS_v4 6.1-6.2, N17/Q-E9-1): an in-world round trip by dictation +
INSCRIBE on the reference backend, author/tick from the record book, the ledger hand-off, and adversarial strips
(partial, corrupt, interleaved, moved, destroyed, fuzzed) that must come back MALFORMED and never raise."""
import numpy as np
import pytest

from crucible6 import ref, schema
from crucible6.artifacts import Tracker
from crucible6.artifacts import claims
from crucible6.artifacts import claimstrip as cs
from crucible6.config import M2Config, M3Config
from crucible6.evalx.science import ClaimLedger
from crucible6.evalx.science import claim as cl
from crucible6.gen import schema3, schema4
from crucible6.gen.handmade import set_bond, tiny_config, tiny_params, tiny_state
from crucible6.gen.schema4 import M4Config
from crucible6.law import lang as L
from crucible6.schema import A_MOVE, A_TURN_L, A_TURN_R, A_WAIT

N_, E_, S_, W_ = 0, 1, 2, 3
K = 2
Wd = cl.word
C = lambda v: Wd(L.CONST, v)                     # noqa: E731
R = lambda j: Wd(L.READ, j)                      # noqa: E731
TRUE = [C(0), C(0), Wd(L.EQ)]
CLAIM = cl.make_claim(TRUE, [R(0), cl.read0(0, K), Wd(L.SUB)], -5, 7, 3, 700, 2)
WORDS = cl.encode_words(CLAIM)


def world(H=8, W=12, bandwidth=4):
    cfg = tiny_config(H=H, W=W, n_agents=2, n_species=K, n_atoms=2, n_symbols=16,
                      m2=M2Config(law_conditions=False), m3=M3Config(push_pool=False, bandwidth=bandwidth),
                      m4=M4Config())
    p = tiny_params(cfg, [[1, 0], [0, 1]], mu=(10, 10), mass=(1, 50), v2={"species_bond_aff": [3, 3]})
    return cfg, p


def strip_state(cfg, cells, records=None, bonded=True, agents=(((6, 1), N_, 3000),)):
    m = np.zeros((cfg.height, cfg.width, K), np.int32)
    for c in cells:
        m[c][0] = 1
    rec = np.zeros((cfg.height, cfg.width, 16), np.int32)
    for c, r in zip(cells, records or []):
        rec[c][:len(r)] = r
    s = tiny_state(cfg, matter=m, record=rec, agents=[dict(pos=a[0], dir=a[1], energy=a[2]) for a in agents])
    if bonded:
        for a, b in zip(cells, cells[1:]):
            set_bond(s, a, b, 1)
    return s


def chunks16(words=WORDS):
    return cs.claim_records(words, 16)


def test_layout_helpers():
    ch = chunks16()
    assert sum(len(c) for c in ch) == 8 * len(WORDS) and all(len(c) <= 16 for c in ch)
    fr = cs.dictation_frames(ch[-1], 4, 16)
    assert len(fr) == 4 and all(len(f) == 4 for f in fr) and sum(fr, [])[:len(ch[-1])] == ch[-1]
    assert cs.record_capacity(16, 3) == 15 and cs.claim_records(CLAIM, 15)[0] == cl.words_to_symbols(WORDS)[:15]
    with pytest.raises(ValueError):
        cs.dictation_frames(list(range(1, 18)), 4, 16)


def test_in_world_round_trip_by_dictation_and_inscribe():
    """A scripted scientist (agent 0) dictates each chunk (4 frames of 4 symbols) and INSCRIBEs it on the next cell
    of a bonded strip, walking east along the row below it; the helper decodes the strip from its head."""
    cfg, p = world()
    ch = chunks16()
    n = len(ch)
    cells = [(5, 1 + k) for k in range(n)]
    s = strip_state(cfg, cells, agents=(((6, 1), N_, 3000), ((0, 0), E_, 100)))
    tr = Tracker(cfg)
    ts = tr.init(s)
    Bs = schema3.bandwidth(cfg)
    ins = schema4.a_inscribe(cfg)
    silent = np.zeros((2, Bs), np.int32)

    def tick(a0, utter0=None):
        nonlocal s, ts
        u = silent.copy()
        if utter0 is not None:
            u[0] = utter0
        s1, ev = ref.step(cfg, p, s, np.array([a0, A_WAIT], np.int32), utter=u)
        assert ref.invariants(cfg, p, s, s1)["ok"]
        ts, _ = tr.step(ts, s1, ev)
        s = s1
        return ev
    ticks = []
    for k, chunk in enumerate(ch):
        for fr in cs.dictation_frames(chunk, Bs, 16):
            tick(A_WAIT, fr)
        assert ev_ok(tick(ins))
        ticks.append(int(s["tick"]))
        if k < n - 1:                                       # step east, keep facing north
            tick(A_TURN_R)
            tick(A_MOVE)
            tick(A_TURN_L)
    r = cs.decode_strip(s, cells[0], E_, K, book=ts.book)
    assert r.ok and r.words == [int(w) for w in WORDS] and r.claim == CLAIM, r.reason
    assert r.authors == [0] and r.tick == ticks[-1] and len(r.cells) == n
    found = cs.scan_claim_strips(s, K, book=ts.book)
    assert len(found) == 1 and found[0].ok and found[0].head == cells[0] and found[0].direction == E_
    led = ClaimLedger(K)
    e = cs.to_ledger(led, found[0])
    assert e["status"] == "OK" and e["author"] == "0" and e["tick"] == ticks[-1] and e["sha256"] == cl.claim_sha256(WORDS)


def ev_ok(ev):
    return int(ev["ok"][0]) == 1 and int(ev["inscribed"][0]) > 0


def _placed(cfg, words=WORDS, **kw):
    ch = cs.claim_records(words, 16)
    cells = [(3, 1 + k) for k in range(len(ch))]
    return strip_state(cfg, cells, ch, **kw), cells, ch


def test_strip_records_written_directly_decode_and_scan():
    cfg, p = world()
    s, cells, ch = _placed(cfg)
    r = cs.decode_strip(s, cells[0], E_, K)
    assert r.ok and r.claim == CLAIM and r.authors == [] and r.tick is None
    assert not cs.decode_strip(s, cells[0], W_, K).ok                    # wrong direction: a one-cell strip
    assert cs.decode_strip(s, cells[-1], W_, K).status == "MALFORMED"     # read backwards from the tail


TRUNC = "CRC mismatch|too few words|overruns|does not end|multiple of 8"


@pytest.mark.parametrize("layout", ["cut", "per_record"])
@pytest.mark.parametrize("case,cut_reason,per_record_reason", [
    ("truncated", TRUNC, TRUNC),
    ("unbonded_tail", TRUNC, TRUNC),
    ("corrupt_symbol", "CRC mismatch", "CRC mismatch"),
    ("blank_inside_record", TRUNC, "blank symbol inside record"),
    ("destroyed_middle_record", TRUNC, "blank record"),
    ("trailing_record", "CRC mismatch|does not end at the CRC word", "CRC mismatch|does not end at the CRC word"),
    ("bad_magic", "bad magic", "bad magic"),
    ("not_multiple_of_8", "multiple of 8", "multiple of 8"),
])
def test_adversarial_strips_are_malformed_never_raise(case, cut_reason, per_record_reason, layout):
    import re
    cfg, p = world()
    s, cells, ch = _placed(cfg)
    rec = s["cell_record"]
    if case == "truncated":
        rec[cells[-1]] = 0
        rec[cells[-2]] = 0
    elif case == "unbonded_tail":
        set_bond(s, cells[2], cells[3], 0)
    elif case == "corrupt_symbol":
        rec[cells[2]][5] = 1 + (rec[cells[2]][5] % 16)
    elif case == "blank_inside_record":
        rec[cells[1]][4] = 0
    elif case == "destroyed_middle_record":
        rec[cells[2]] = 0
    elif case == "trailing_record":
        extra = (3, 1 + len(ch))
        s["cell_matter"][extra][0] = 1
        set_bond(s, cells[-1], extra, 1)
        rec[cells[-1]][len([v for v in rec[cells[-1]] if v]):] = 5       # fill the padding, then a full record
        rec[extra][:16] = 5
    elif case == "bad_magic":
        rec[cells[0]][0] = 1 + (rec[cells[0]][0] % 16)
    elif case == "not_multiple_of_8":
        last = [int(v) for v in rec[cells[-1]] if v]
        rec[cells[-1]] = 0
        rec[cells[-1]][:len(last) - 3] = last[:-3]
    r = cs.decode_strip(s, cells[0], E_, K, layout=layout)
    reason = cut_reason if layout == "cut" else per_record_reason
    assert r.status == "MALFORMED" and re.search(reason, r.reason), (case, layout, r.reason)
    assert r.sha256 is not None and r.claim is None
    if layout == "cut":
        r2 = claims.decode_claim(cfg, s, cells[0], E_)
        assert r2.status == "MALFORMED" and r2.reason == r.reason and r2.symbols == r.symbols


def test_symbol_out_of_range_and_wrong_world():
    r = cs.decode_claim_symbols([17] + cl.words_to_symbols(WORDS)[1:], K)
    assert r.status == "MALFORMED" and "outside 1..16" in r.reason
    cfg, p = world()
    s, cells, ch = _placed(cfg)
    v2 = {k: v for k, v in s.items() if k != "cell_record"}
    assert cs.decode_strip(v2, cells[0], E_, K).status == "MALFORMED"
    assert cs.decode_strip(s, (99, 99), E_, K).status == "MALFORMED"
    assert cs.decode_claim_symbols([], K).status == "MALFORMED"
    assert cs.decode_claim_symbols(["x", None], K).status == "MALFORMED"


def test_dictated_streams_with_pauses():
    sym = cl.words_to_symbols(WORDS)
    paused = sym[:20] + [0, 0, 0] + sym[20:] + [0] * 5
    assert cs.decode_claim_symbols(paused, K, dictated=True).ok
    assert cs.decode_claim_symbols(paused, K).status == "MALFORMED"
    assert cs.decode_claim_symbols(sym + [0] * 7, K).ok                     # trailing silence is padding


def test_strip_moved_by_push_still_decodes_with_its_authors_and_destroyed_strip_is_partial():
    cfg, p = world(H=8, W=14)
    ch = chunks16()
    cells = [(3, 1 + k) for k in range(len(ch))]
    s = strip_state(cfg, cells, ch, agents=(((3, 0), E_, 3000), ((4, 4), N_, 3000)))
    tr = Tracker(cfg)
    ts = tr.init(s)
    rids = [int(ts.book.rid[c]) for c in cells]
    s1, ev = ref.step(cfg, p, s, np.array([schema.a_push(cfg), A_WAIT], np.int32),
                      utter=np.zeros((2, 4), np.int32))
    assert ev["ok"][0] == 1 and ref.invariants(cfg, p, s, s1)["ok"]
    ts1, recs = tr.step(ts, s1, ev)
    moved = [(c[0], c[1] + 1) for c in cells]
    r = cs.decode_strip(s1, moved[0], E_, K, book=ts1.book)
    assert r.ok and r.claim == CLAIM and r.record_ids == rids and r.authors == [None]
    assert len([x for x in recs if x["kind"] == "record_moved"]) == len(cells)
    # agent 1 grasps the only unit of the 3rd strip cell: its record is cleared, the strip becomes partial
    s2, ev2 = ref.step(cfg, p, s1, np.array([A_WAIT, schema.a_grasp(cfg, 0)], np.int32),
                       utter=np.zeros((2, 4), np.int32))
    assert ev2["ok"][1] == 1 and not s2["cell_record"][moved[2]].any()
    ts2, recs2 = tr.step(ts1, s2, ev2)
    r2 = cs.decode_strip(s2, moved[0], E_, K, book=ts2.book)
    # emptying the cell also dissolves its bonds (integrity), so the strip now ends before it: truncated claim
    assert r2.status == "MALFORMED" and r2.reason in ("too few words", "CRC mismatch") and len(r2.cells) == 2
    assert any(x["kind"] == "record_destroyed" and x["cause"] == "cleared" for x in recs2)
    found = cs.scan_claim_strips(s2, K, book=ts2.book)
    assert len(found) == 1 and found[0].status == "MALFORMED"


def test_fuzzed_strips_and_streams_never_raise():
    cfg, p = world()
    g = np.random.default_rng(7)
    base = cl.words_to_symbols(WORDS)
    statuses = set()
    for trial in range(300):
        kind = trial % 4
        if kind == 0:
            sym = list(g.integers(0, 20, g.integers(0, 140)))
        elif kind == 1:
            sym = list(base)
            for _ in range(g.integers(1, 4)):
                sym[g.integers(0, len(sym))] = int(g.integers(0, 18))
        elif kind == 2:
            sym = base[:g.integers(0, len(base))]
        else:
            sym = base + list(g.integers(1, 17, g.integers(1, 20)))
        r = cs.decode_claim_symbols(sym, K, dictated=bool(trial % 2))
        statuses.add(r.status)
        assert r.status in ("OK", "MALFORMED") and (r.ok or r.reason)
    s, cells, ch = _placed(cfg)
    for trial in range(60):
        s2 = {k: np.array(v, copy=True) for k, v in s.items()}
        c = cells[g.integers(0, len(cells))]
        s2["cell_record"][c][g.integers(0, 16)] = int(g.integers(0, 17))
        for d in range(4):
            r = cs.decode_strip(s2, cells[0], d, K)
            assert r.status in ("OK", "MALFORMED")
        assert all(x.status in ("OK", "MALFORMED") for x in cs.scan_claim_strips(s2, K))
    assert "MALFORMED" in statuses


def test_ledger_handoff_for_symbol_level_failures():
    led = ClaimLedger(K)
    r = cs.decode_claim_symbols(cl.words_to_symbols(WORDS)[:-3], K)
    e = cs.to_ledger(led, r, author="slot0", tick=5)
    assert e["status"] == "MALFORMED" and e["words"] is None and e["sha256"] == r.sha256


# ---------------------------------------------------------------------------------------------- the E9 interface
def _spec_oracle(state, head, along):
    """The agreed semantics written out naively (test oracle)."""
    from crucible6.schema import DIRS
    rec, m, B = state["cell_record"], state["cell_matter"], state["cell_bond"]
    H, W = rec.shape[:2]
    out, prev = [], None
    y, x = head
    while 0 <= y < H and 0 <= x < W and m[y, x].sum() > 0:
        if prev is not None:
            (py, px) = prev
            if y == py:
                b = B[y, min(x, px), 0]
            else:
                b = B[min(y, py), x, 1]
            if b < 1:
                break
        out += [int(v) for v in rec[y, x]]
        prev = (y, x)
        y, x = y + DIRS[along][0], x + DIRS[along][1]
    return out[:out.index(0)] if 0 in out else out


def test_strip_symbols_matches_the_agreed_semantics_and_never_raises():
    cfg, p = world()
    s, cells, ch = _placed(cfg)
    assert claims.strip_symbols(cfg, s, cells[0], E_) == cl.words_to_symbols(WORDS)
    r = claims.decode_claim(cfg, s, cells[0], E_)
    assert r.ok and r.claim == CLAIM and r.words == [int(w) for w in WORDS] and r.head == cells[0]
    assert claims.find_strips(cfg, s) == [(cells[0], E_)]
    try:
        from crucible6.evalx.science.inscribe import reference_strip_symbols as ref_reader
    except ImportError:
        ref_reader = None
    g = np.random.default_rng(11)
    for trial in range(200):
        s2 = {k: np.array(v, copy=True) for k, v in s.items()}
        for _ in range(int(g.integers(0, 4))):
            c = cells[int(g.integers(0, len(cells)))]
            what = int(g.integers(0, 4))
            if what == 0:
                s2["cell_record"][c][int(g.integers(0, 16))] = int(g.integers(0, 17))
            elif what == 1:
                s2["cell_matter"][c] = 0
            elif what == 2 and c != cells[-1]:
                set_bond(s2, c, (c[0], c[1] + 1), 0)
            else:
                s2["cell_record"][c] = 0
        head = cells[int(g.integers(0, len(cells)))] if trial % 3 else cells[0]
        along = int(g.integers(0, 4))
        want = _spec_oracle(s2, head, along)
        assert claims.strip_symbols(cfg, s2, head, along) == want
        if ref_reader is not None:                         # WS-N's stand-in, once merged: differential check
            assert ref_reader(cfg, s2, head, along) == want
        rr = claims.decode_claim(cfg, s2, head, along)
        assert rr.status in ("OK", "MALFORMED")
    for bad in [((99, 99), 1), ((-1, 0), 2), (None, 0), ((3, 1), 9), ((3, 1), "x")]:
        assert isinstance(claims.strip_symbols(cfg, s, *bad), list)
        assert claims.decode_claim(cfg, s, *bad).status in ("OK", "MALFORMED")
    assert claims.strip_symbols(cfg, {}, cells[0], E_) == [] and claims.find_strips(cfg, {}) == []
    assert claims.decode_claim(cfg, {}, cells[0], E_).status == "MALFORMED"


def test_e9_geometry_round_trip_record_len_64_bandwidth_2():
    """The E9 world's layout (record_len 64, B_s 2: 32 frames per record): dictate, INSCRIBE, decode with the agreed
    interface; the second record is padded with blanks."""
    cfg = tiny_config(H=6, W=8, n_agents=2, n_species=K, n_atoms=2, n_symbols=16,
                      m2=M2Config(law_conditions=False), m3=M3Config(push_pool=False, bandwidth=2),
                      m4=M4Config(record_len=64), agent_energy_cap=4000)
    p = tiny_params(cfg, [[1, 0], [0, 1]], mu=(10, 10), mass=(1, 50), v2={"species_bond_aff": [3, 3]})
    ch = cs.claim_records(WORDS, cs.record_capacity(64, 2))
    assert len(ch) == 2 and len(ch[0]) == 64
    cells = [(2, 2), (2, 3)]
    m = np.zeros((6, 8, K), np.int32)
    for c in cells:
        m[c][0] = 1
    s = tiny_state(cfg, matter=m, agents=[dict(pos=(3, 2), dir=N_, energy=4000), dict(pos=(0, 0), dir=E_, energy=10)])
    set_bond(s, cells[0], cells[1], 1)
    tr = Tracker(cfg)
    ts = tr.init(s)

    def tick(a0, fr=None):
        nonlocal s, ts
        u = np.zeros((2, 2), np.int32)
        if fr is not None:
            u[0] = fr
        s1, ev = ref.step(cfg, p, s, np.array([a0, A_WAIT], np.int32), utter=u)
        assert ref.invariants(cfg, p, s, s1)["ok"]
        ts, _ = tr.step(ts, s1, ev)
        s = s1
        return ev
    for k, chunk in enumerate(ch):
        for fr in cs.dictation_frames(chunk, 2, 64):
            tick(A_WAIT, fr)
        assert ev_ok(tick(schema4.a_inscribe(cfg)))
        if k == 0:
            tick(A_TURN_R)
            tick(A_MOVE)
            tick(A_TURN_L)
    assert s["cell_record"][cells[1]][len(ch[1]):].sum() == 0
    r = claims.decode_claim(cfg, s, cells[0], E_, book=ts.book)
    assert r.ok and r.claim == CLAIM and r.authors == [0], r.reason
    assert claims.find_strips(cfg, s) == [(cells[0], E_)]
