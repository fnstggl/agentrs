"""Contract v4 transition (INTERFACE_CONTRACTS_v4 section 3, rulings N1-N3, N10) on the reference backend: MEASURE,
the speech FIFO, INSCRIBE by dictation, READ, records moving with matter and cleared with it, exact accounting, the
reduction property and determinism."""
import hashlib

import numpy as np
import pytest

from crucible6 import gen, ref
from crucible6.config import M2Config, M3Config, WorldConfig
from crucible6.gen import schema3, schema4
from crucible6.gen.handmade import set_bond, tiny_config, tiny_params, tiny_state
from crucible6.gen.schema4 import M4Config, SensorProfile4, WorldConfigV4
from crucible6.schema import A_WAIT, TERRAIN_ROCK

COMP = [[1, 0], [0, 1]]
E, S_, W_, N_ = 1, 2, 3, 0
NOISE_KEY = 0x6A09E667          # a throwaway run noise key (C6-ISO-15: measure_noise > 0 needs one)


def noise_key(cfg):
    return NOISE_KEY if cfg.m4.measure_noise else None


def world(m4=None, m3=None, n_agents=3, H=9, W=9, **kw):
    cfg = tiny_config(H=H, W=W, n_agents=n_agents, n_species=2, n_atoms=2, n_symbols=4,
                      m2=M2Config(law_conditions=False), m3=m3 or M3Config(push_pool=False),
                      m4=m4 or M4Config(), **kw)
    p = tiny_params(cfg, COMP, mu=(10, 10), mass=(3, 50), v2={"species_bond_aff": [3, 3]})
    return cfg, p


def agents(*specs):
    return [dict(pos=s[0], dir=s[1], energy=s[2], **(s[3] if len(s) > 3 else {})) for s in specs]


def silent(cfg):
    return np.zeros((cfg.n_agents, schema3.bandwidth(cfg)), np.int32)


def check(cfg, p, s0, s1):
    rep = ref.invariants(cfg, p, s0, s1)
    assert rep["ok"], {k: v for k, v in rep.items() if k.endswith("_ok") and not v}


def acts(cfg, *ids):
    return np.array(list(ids) + [A_WAIT] * (cfg.n_agents - len(ids)), np.int32)


# ------------------------------------------------------------------ MEASURE (3.4, N1)
def test_measure_reads_every_quantity_exactly():
    cfg, p = world()
    K = 2
    matter = np.zeros((9, 9, 2), np.int32)
    matter[4, 5] = (3, 2)
    matter[4, 6] = (1, 0)
    heat = np.zeros((9, 9), np.int32)
    heat[4, 5] = 17
    excite = np.zeros((9, 9), np.int32)
    excite[4, 5] = 1
    s0 = tiny_state(cfg, matter=matter, heat=heat, excite=excite, agents=agents(((4, 4), E, 100)))
    set_bond(s0, (4, 5), (4, 6), 2)
    want = {0: 17, 1: 3, 2: 2, K + 1: 1, K + 2: 2, K + 3: 3 * 3 + 2 * 50}
    for q, v in want.items():
        s1, ev = ref.step(cfg, p, s0, acts(cfg, schema4.a_measure(cfg, q)), utter=silent(cfg))
        assert s1["agent_reading"][0].tolist() == [q + 1, v] and ev["measure_q"][0] == q and ev["ok"][0] == 1
        assert s1["agent_energy"][0] == 100 - cfg.basal_cost - cfg.m4.measure_cost
        assert ev["act_front"][0].tolist() == [4, 5]
        check(cfg, p, s0, s1)
        s2, ev2 = ref.step(cfg, p, s1, acts(cfg, A_WAIT), utter=silent(cfg))
        assert s2["agent_reading"][0].tolist() == [0, 0] and ev2["measure_q"][0] == -1     # one tick only
    terrain = np.zeros((9, 9), np.int32)                  # ROCK front: heat (and everything else) readable
    terrain[4, 5] = TERRAIN_ROCK
    s0 = tiny_state(cfg, terrain=terrain, heat=heat, agents=agents(((4, 4), E, 100)))
    s1, ev = ref.step(cfg, p, s0, acts(cfg, schema4.a_measure(cfg, 0)), utter=silent(cfg))
    assert s1["agent_reading"][0].tolist() == [1, 17]
    s0 = tiny_state(cfg, agents=agents(((4, 8), E, 100)))   # off-grid front: fails, charged
    s1, ev = ref.step(cfg, p, s0, acts(cfg, schema4.a_measure(cfg, 0)), utter=silent(cfg))
    assert ev["ok"][0] == 0 and s1["agent_reading"][0].tolist() == [0, 0]
    assert s1["agent_energy"][0] == 100 - cfg.basal_cost - cfg.m4.measure_cost


def test_measure_needs_the_instrument_and_the_body_flag():
    m3 = M3Config(push_pool=False, profiles=(SensorProfile4(), SensorProfile4(instruments=False)),
                  agent_profile=(0, 1, 0))
    cfg, p = world(m3=m3)
    s0 = tiny_state(cfg, agents=agents(((4, 4), E, 100), ((2, 2), E, 100)))
    q = schema4.a_measure(cfg, 0)
    s1, ev = ref.step(cfg, p, s0, acts(cfg, q, q), utter=silent(cfg))
    assert ev["ok"][:2].tolist() == [1, 0] and s1["agent_energy"][:2].tolist() == [98, 98]
    cfg, p = world(m4=M4Config(instruments=False))
    s0 = tiny_state(cfg, agents=agents(((4, 4), E, 100)))
    s1, ev = ref.step(cfg, p, s0, acts(cfg, q), utter=silent(cfg))
    assert ev["ok"][0] == 0 and s1["agent_energy"][0] == 98 and not s1["agent_reading"].any()


def test_measure_noise_is_declared_bounded_and_deterministic():
    cfg, p = world(m4=M4Config(measure_noise=3))
    heat = np.zeros((9, 9), np.int32)
    heat[4, 5] = 40
    s = tiny_state(cfg, heat=heat, agents=agents(((4, 4), E, 1000)))
    values = []
    for _ in range(40):
        s1, _ = ref.step(cfg, p, s, acts(cfg, schema4.a_measure(cfg, 0)), utter=silent(cfg), noise_key=NOISE_KEY)
        again, _ = ref.step(cfg, p, s, acts(cfg, schema4.a_measure(cfg, 0)), utter=silent(cfg), noise_key=NOISE_KEY)
        assert np.array_equal(s1["agent_reading"], again["agent_reading"])
        v = int(s1["agent_reading"][0, 1])
        assert 37 <= v <= 43
        values.append(v)
        s = dict(s1, cell_heat=s["cell_heat"])            # same true heat every tick
    assert len(set(values)) > 3 and M4Config().measure_noise == 0


# ------------------------------------------------------------------ speech FIFO and INSCRIBE (3.5, N2, N3)
def test_speech_fifo_holds_the_last_frames_oldest_first():
    cfg, p = world()
    s = tiny_state(cfg, agents=agents(((4, 4), E, 100), ((1, 1), E, 1)))
    frames = [(1, 2), (0, 3), (4, 0)]
    for t, f in enumerate(frames):
        u = silent(cfg)
        u[0] = f
        u[1] = (2, 2) if t == 0 else (0, 0)
        s, _ = ref.step(cfg, p, s, acts(cfg), utter=u)
    assert s["agent_speech"][0].tolist() == [0] * 10 + [1, 2, 0, 3, 4, 0]
    assert not s["agent_speech"][1].any()                  # died after tick 0 (energy 1): zeroed
    cfg3, p3 = world(m3=M3Config(push_pool=False, bandwidth=3))
    s = tiny_state(cfg3, agents=agents(((4, 4), E, 100)))
    for f in [(1, 1, 1)] * 6:
        u = silent(cfg3)
        u[0] = f
        s, _ = ref.step(cfg3, p3, s, acts(cfg3), utter=u)
    assert schema4.speech_frames(cfg3) == 5 and s["agent_speech"][0].tolist() == [1] * 15 + [0]
    cfge, pe = world(m3=M3Config.emit_control())
    s = tiny_state(cfge, agents=agents(((4, 4), E, 100)))
    for sym in (2, 0, 3):
        a = schema.a_emit(cfge, sym) if sym else A_WAIT
        s, _ = ref.step(cfge, pe, s, acts(cfge, a))
    assert s["agent_speech"][0].tolist() == [0] * 13 + [3, 0, 4]
    cfgo, po = world(m4=M4Config(records=False))
    s = tiny_state(cfgo, agents=agents(((4, 4), E, 100)))
    u = silent(cfgo)
    u[0] = (1, 2)
    s, _ = ref.step(cfgo, po, s, acts(cfgo), utter=u)
    assert not s["agent_speech"].any()                     # records off: v4 fields constant


def test_inscribe_writes_the_start_of_tick_buffer_and_pays_per_symbol():
    cfg, p = world()
    matter = np.zeros((9, 9, 2), np.int32)
    matter[4, 5, 0] = 2
    s0 = tiny_state(cfg, matter=matter, agents=agents(((4, 4), E, 100)))
    s0["agent_speech"][0, -4:] = (1, 2, 0, 3)
    u = silent(cfg)
    u[0] = (4, 4)                                           # this tick's utterance is not yet in the buffer
    s1, ev = ref.step(cfg, p, s0, acts(cfg, schema4.a_inscribe(cfg)), utter=u)
    assert ev["ok"][0] == 1 and ev["inscribed"][0] == 3
    assert s1["cell_record"][4, 5].tolist() == [0] * 12 + [1, 2, 0, 3]
    assert s1["agent_energy"][0] == 100 - 1 - cfg.m4.inscribe_cost * (1 + 3) - 2 * cfg.m3.utter_cost
    assert s1["agent_speech"][0, -2:].tolist() == [4, 4]
    assert ev["act_front"][0].tolist() == [4, 5]
    check(cfg, p, s0, s1)
    # the per-symbol part unaffordable: fails, base cost kept, the old record stays
    s0b = dict(s1, agent_energy=np.array([1 + 1 + 2, 0, 0], np.int32))
    s0b["agent_speech"] = s1["agent_speech"].copy()
    s2, ev = ref.step(cfg, p, s0b, acts(cfg, schema4.a_inscribe(cfg)), utter=silent(cfg))
    n = int((s1["agent_speech"][0] > 0).sum())
    assert n > 2 and ev["ok"][0] == 0 and s2["agent_energy"][0] == 2
    assert np.array_equal(s2["cell_record"], s1["cell_record"])
    check(cfg, p, s0b, s2)
    # a blank buffer is a valid inscription: it erases the record
    s0c = dict(s1, agent_speech=np.zeros_like(s1["agent_speech"]))
    s3, ev = ref.step(cfg, p, s0c, acts(cfg, schema4.a_inscribe(cfg)), utter=silent(cfg))
    assert ev["ok"][0] == 1 and ev["inscribed"][0] == 0 and not s3["cell_record"].any()


@pytest.mark.parametrize("case", ["empty", "rock", "offgrid", "records_off"])
def test_inscribe_needs_matter_on_the_front_cell(case):
    cfg, p = world(m4=M4Config(records=case != "records_off"))
    terrain = np.zeros((9, 9), np.int32)
    matter = np.zeros((9, 9, 2), np.int32)
    if case == "rock":
        terrain[4, 5] = TERRAIN_ROCK
    if case == "records_off":
        matter[4, 5, 0] = 1
    pos = (4, 8) if case == "offgrid" else (4, 4)
    s0 = tiny_state(cfg, terrain=terrain, matter=matter, agents=agents((pos, E, 100)))
    s0["agent_speech"][0, -1] = 2
    s1, ev = ref.step(cfg, p, s0, acts(cfg, schema4.a_inscribe(cfg)), utter=silent(cfg))
    assert ev["ok"][0] == 0 and not s1["cell_record"].any() and s1["agent_energy"][0] == 98


# ------------------------------------------------------------------ READ (3.5)
def test_read_returns_the_record_for_one_tick():
    m3 = M3Config(push_pool=False, profiles=(SensorProfile4(), SensorProfile4(marks=False)), agent_profile=(0, 0, 1))
    cfg, p = world(m3=m3)
    matter = np.zeros((9, 9, 2), np.int32)
    matter[4, 5, 1] = 1
    matter[6, 5, 1] = 1
    rec = np.zeros((9, 9, 16), np.int32)
    rec[4, 5, :3] = (3, 1, 4)
    s0 = tiny_state(cfg, matter=matter, record=rec,
                    agents=agents(((4, 4), E, 100), ((6, 4), E, 100), ((4, 6), W_, 100)))
    r = schema4.a_read(cfg)
    s1, ev = ref.step(cfg, p, s0, acts(cfg, r, r, r), utter=silent(cfg))
    assert ev["ok"].tolist() == [1, 0, 0] and ev["read_ok"].tolist() == [1, 0, 0]       # blank; no marks sense
    assert s1["agent_read"][0].tolist() == [3, 1, 4] + [0] * 13 and not s1["agent_read"][1:].any()
    assert s1["agent_energy"].tolist() == [98, 98, 98] and np.array_equal(s1["cell_record"], rec)
    s2, _ = ref.step(cfg, p, s1, acts(cfg), utter=silent(cfg))
    assert not s2["agent_read"].any()
    check(cfg, p, s0, s2)


# ------------------------------------------------------------------ records as physical inscriptions (3.5, 3.8)
def test_records_move_with_push_and_are_cleared_with_their_matter():
    cfg, p = world()                                        # v2 sequential PUSH (push_pool off)
    matter = np.zeros((9, 9, 2), np.int32)
    matter[4, 5, 0] = 2
    matter[2, 5, 0] = 1
    rec = np.zeros((9, 9, 16), np.int32)
    rec[4, 5, 0] = 2
    rec[2, 5, 0] = 1
    s0 = tiny_state(cfg, matter=matter, record=rec, agents=agents(((4, 4), E, 100), ((2, 4), E, 100)))
    a = acts(cfg, schema.a_push(cfg), schema.a_grasp(cfg, 0))
    s1, ev = ref.step(cfg, p, s0, a, utter=silent(cfg))
    assert ev["ok"][:2].tolist() == [1, 1]
    assert s1["cell_record"][4, 6, 0] == 2 and not s1["cell_record"][4, 5].any()
    assert ev["origin"][4, 6] == 4 * 9 + 5                 # the motion map F's tracker advects ids with
    assert not s1["cell_record"][2, 5].any()               # its last unit grasped: cleared in 5.7
    check(cfg, p, s0, s1)
    # pooled PUSH (v3 3.8): a two-cell heavy component with records moves under two pushers
    cfgp, pp = world(m3=M3Config(push_pool=True), agent_energy_cap=4000)
    matter = np.zeros((9, 9, 2), np.int32)
    matter[4, 5, 1] = matter[5, 5, 1] = 12                 # 1200 > push_force 800
    rec = np.zeros((9, 9, 16), np.int32)
    rec[4, 5, :2] = (1, 1)
    rec[5, 5, :2] = (2, 2)
    s0 = tiny_state(cfgp, matter=matter, record=rec, agents=agents(((4, 4), E, 1000), ((5, 4), E, 1000)))
    set_bond(s0, (4, 5), (5, 5), 1)
    push = schema.a_push(cfgp)
    s1, ev = ref.step(cfgp, pp, s0, acts(cfgp, push, push), utter=silent(cfgp))
    assert ev["ok"][:2].tolist() == [1, 1]
    assert s1["cell_record"][4, 6, :2].tolist() == [1, 1] and s1["cell_record"][5, 6, :2].tolist() == [2, 2]
    assert not s1["cell_record"][:, 5].any()
    check(cfgp, pp, s0, s1)


def test_attribution_hooks_for_the_artifact_tracker():
    """3.8 hooks for F: INSCRIBE / READ report act_front, act_dir and ok (attributed to build / use), and the
    events say how many symbols were written and whether a read succeeded."""
    cfg, p = world()
    matter = np.zeros((9, 9, 2), np.int32)
    matter[4, 5, 0] = 1
    s0 = tiny_state(cfg, matter=matter, agents=agents(((4, 4), E, 100), ((5, 5), N_, 100)))
    s0["agent_speech"][0, -1] = 3
    s1, ev = ref.step(cfg, p, s0, acts(cfg, schema4.a_inscribe(cfg)), utter=silent(cfg))
    assert ev["act_front"][0].tolist() == [4, 5] and ev["act_dir"][0] == E and ev["inscribed"][0] == 1
    s2, ev = ref.step(cfg, p, s1, acts(cfg, A_WAIT, schema4.a_read(cfg)), utter=silent(cfg))
    assert ev["act_front"][1].tolist() == [4, 5] and ev["act_dir"][1] == N_ and ev["read_ok"][1] == 1
    assert ev["ok"][1] == 1 and s2["agent_read"][1, -1] == 3


# ------------------------------------------------------------------ VERIFY (N10)
def test_verify_is_charged_and_fails_and_the_bridge_is_refused():
    cfg, p = world()
    s0 = tiny_state(cfg, agents=agents(((4, 4), E, 100)))
    s1, ev = ref.step(cfg, p, s0, acts(cfg, schema4.a_verify(cfg)), utter=silent(cfg))
    assert ev["ok"][0] == 0 and s1["agent_energy"][0] == 100 - 1 - cfg.m4.verify_step_cost
    assert not ev["verify_status"].any() and not ev["verify_steps"].any()
    cfgb, pb = world(m4=M4Config(formal_bridge=True))
    with pytest.raises(NotImplementedError):
        ref.step(cfgb, pb, tiny_state(cfgb, agents=agents(((4, 4), E, 100))), acts(cfgb), utter=silent(cfgb))


# ------------------------------------------------------------------ reduction, determinism, conservation
V3_BASES = {"v2base": WorldConfig(height=12, width=12, n_agents=4, m2=M2Config(), m3=M3Config()),
            "v2base_emit": WorldConfig(height=12, width=12, n_agents=4, m2=M2Config(), m3=M3Config.emit_control()),
            "v2off_marks": WorldConfig(height=12, width=12, n_agents=4, m2=M2Config.all_off(marks=True),
                                       m3=M3Config(push_pool=False))}


@pytest.mark.parametrize("base", sorted(V3_BASES))
@pytest.mark.parametrize("m4", [M4Config.all_off(), M4Config()], ids=["v4off", "v4on"])
def test_v4_world_reproduces_its_v3_world_on_v3_action_ids(base, m4):
    b = V3_BASES[base]
    import dataclasses
    v4 = dataclasses.replace(WorldConfigV4(**{f.name: getattr(b, f.name) for f in dataclasses.fields(b)}), m4=m4)
    for seed in (1, 2):
        pb, p4 = gen.generate(b, seed), gen.generate(v4, seed)
        assert list(pb) == list(p4) and all(np.array_equal(pb[k], p4[k]) for k in pb)
        sb, s4 = gen.initial_state(b, pb, seed), gen.initial_state(v4, p4, seed)
        assert all(np.array_equal(sb[k], s4[k]) for k in sb)
        stock = np.full_like(sb["agent_carry"], 2)
        sb, s4 = dict(sb, agent_carry=stock), dict(s4, agent_carry=stock.copy())
        v4_0 = {k: s4[k].copy() for k in ("agent_reading", "agent_speech", "agent_read", "cell_record")}
        r = np.random.default_rng(seed)
        B = schema3.bandwidth(b)
        for _ in range(120):
            a = r.integers(0, schema3.n_actions(b), b.n_agents).astype(np.int32)
            u = r.integers(0, b.n_symbols + 1, (b.n_agents, B)).astype(np.int32) if B else None
            sb, eb = ref.step(b, pb, sb, a, utter=u)
            s4, e4 = ref.step(v4, p4, s4, a, utter=u)
            for k in sb:
                assert np.array_equal(sb[k], s4[k]), k
            for k in eb:
                assert np.array_equal(np.asarray(eb[k]), np.asarray(e4[k])), k
            if not m4.records:
                for k, v in v4_0.items():
                    assert np.array_equal(s4[k], v), k            # v4 fields stay constant
            assert not s4["agent_reading"].any() and not s4["cell_record"].any()


def test_v4_actions_in_a_v4_off_world_are_charged_and_fail():
    cfg, p = world(m4=M4Config.all_off())
    matter = np.zeros((9, 9, 2), np.int32)
    matter[4, 5, 0] = 1
    s0 = tiny_state(cfg, matter=matter, agents=agents(((4, 4), E, 100)))
    s0["agent_speech"][0, -1] = 1
    for a in [schema4.a_measure(cfg, q) for q in range(schema4.n_quantities(cfg))] + \
             [schema4.a_inscribe(cfg), schema4.a_read(cfg), schema4.a_verify(cfg)]:
        s1, ev = ref.step(cfg, p, s0, acts(cfg, a), utter=silent(cfg))
        assert ev["ok"][0] == 0 and s1["agent_energy"][0] == 100 - 1 - schema4.action_cost(cfg, a)
        for k in ("agent_reading", "agent_speech", "agent_read", "cell_record"):
            assert np.array_equal(s1[k], s0[k]), k


def _digest(states_events) -> str:
    h = hashlib.sha256()
    for s, ev in states_events:
        for k in sorted(s):
            h.update(k.encode() + np.ascontiguousarray(s[k]).tobytes())
        for k in sorted(ev):
            h.update(k.encode() + np.ascontiguousarray(ev[k]).tobytes())
    return h.hexdigest()


def _random_run(cfg, seed, ticks, frac_v4=0.4):
    p = gen.generate(cfg, seed)
    s0 = gen.initial_state(cfg, p, seed)
    s = dict(s0, agent_carry=np.full_like(s0["agent_carry"], 2))
    s0 = {k: v.copy() for k, v in s.items()}
    r = np.random.default_rng(seed)
    A, B, d = cfg.n_agents, schema3.bandwidth(cfg), schema4.v3_n_actions(cfg)
    n4 = schema4.n_actions(cfg) - d
    out = []
    for _ in range(ticks):
        a = np.where(r.random(A) < frac_v4, d + r.integers(0, n4, A),
                     r.integers(0, schema4.n_actions(cfg), A)).astype(np.int32)
        u = np.where(r.random((A, B)) < 0.5, r.integers(1, cfg.n_symbols + 1, (A, B)), 0).astype(np.int32)
        before = {k: v.copy() for k, v in s.items()}
        s, ev = ref.step(cfg, p, s, a, utter=u if B else None, noise_key=noise_key(cfg))
        assert all(np.array_equal(before[k], v) for k, v in before.items())   # inputs untouched
        out.append((s, ev))
    return cfg, p, s0, out


def test_determinism():
    cfg = WorldConfigV4(height=12, width=12, n_agents=4, m2=M2Config(), m3=M3Config(), m4=M4Config())
    assert _digest(_random_run(cfg, 3, 80)[3]) == _digest(_random_run(cfg, 3, 80)[3])


GEN_V4 = {
    "default": WorldConfigV4(height=12, width=12, n_agents=4, m2=M2Config(), m3=M3Config(), m4=M4Config()),
    "pooled_dense": WorldConfigV4(height=10, width=10, n_agents=6, deposit_fraction=0.4, m2=M2Config(),
                                  m3=M3Config(bandwidth=3, respawn=True, respawn_delay=4), m4=M4Config(record_len=8)),
    "emit_noise": WorldConfigV4(height=12, width=12, n_agents=4, m2=M2Config(), m3=M3Config.emit_control(),
                                m4=M4Config(measure_noise=2)),
}


@pytest.mark.parametrize("name", sorted(GEN_V4))
def test_conservation_and_v4_structure_on_generated_worlds(name):
    cover = dict(measure=0, inscribed=0, read=0, records=0, moved=0)
    for seed in (0, 1):
        cfg, p, s0, run = _random_run(GEN_V4[name], seed, 200)
        prev = s0
        for s, ev in run:
            check(cfg, p, s0, s)
            cover["measure"] += int((ev["measure_q"] >= 0).sum())
            cover["inscribed"] += int((ev["inscribed"] > 0).sum())
            cover["read"] += int(ev["read_ok"].sum())
            cover["records"] += int(s["cell_record"].any(axis=-1).sum())
            o = ev["origin"].reshape(-1)
            moved = (o >= 0) & (o != np.arange(o.size))
            cover["moved"] += int(prev["cell_record"].reshape(-1, prev["cell_record"].shape[-1])[o[moved]].any(-1).sum())
            prev = s
    assert cover["measure"] > 100 and cover["inscribed"] > 0 and cover["records"] > 0, cover


from crucible6 import schema  # noqa: E402  (used by the action helpers above)
