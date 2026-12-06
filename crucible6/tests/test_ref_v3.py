"""Contract v3 transition (INTERFACE_CONTRACTS_v3 section 3, rulings M1-M11) on the reference backend: utterances,
delivery, TRANSFER, pooled PUSH, respawn, the reduction property and exact conservation."""
import dataclasses

import numpy as np
import pytest

from crucible6 import gen, ref, schema
from crucible6.config import M2Config, WorldConfig
from crucible6.gen import schema3
from crucible6.gen.handmade import set_bond, tiny_config, tiny_params, tiny_state
from crucible6.gen.schema3 import M3Config, SensorProfile, WorldConfigV3, emit_control
from crucible6.ref.step3 import bresenham, delivery, inbox, reach, step_v3
from crucible6.schema import A_WAIT, TERRAIN_ROCK

COMP = [[1, 0], [0, 1]]


def world(m3=None, m2=None, n_agents=3, H=9, W=9, **kw):
    cfg = tiny_config(H=H, W=W, n_agents=n_agents, n_species=2, n_atoms=2, n_symbols=4,
                      m2=m2, m3=m3 or M3Config(push_pool=False), **kw)
    p = tiny_params(cfg, COMP, mu=(10, 10), mass=(1, 50), v2={"species_bond_aff": [0, 3]} if m2 else None)
    return cfg, p


def agents(*specs):
    return [dict(pos=p, dir=d, energy=e) for p, d, e in specs]


def silent(cfg):
    return np.zeros((cfg.n_agents, schema3.bandwidth(cfg)), np.int32)


def check(cfg, p, s0, s1):
    rep = ref.invariants(cfg, p, s0, s1)
    assert rep["ok"], rep


# ------------------------------------------------------------------ utterances (3.5) and delivery (3.6)
def test_utterance_cost_after_action_and_all_or_nothing():
    cfg, p = world()
    s0 = tiny_state(cfg, agents=agents(((4, 4), 0, 100), ((4, 6), 0, 2), ((0, 0), 0, 100)))
    u = np.array([[2, 0], [1, 3], [0, 0]], np.int32)
    s1, ev = ref.step(cfg, p, s0, np.array([schema.A_MOVE, A_WAIT, A_WAIT], np.int32), utter=u)
    assert s1["agent_utter"][0].tolist() == [2, 0] and tuple(s1["agent_pos"][0]) == (3, 4)
    assert s1["agent_energy"][0] == 100 - 1 - cfg.move_cost - 1          # one non-silent symbol
    assert s1["cell_heat"][3, 4] == 1 and s1["cell_heat"][4, 4] == 1 + cfg.move_cost   # cost at post-action cell
    assert s1["agent_utter"][1].tolist() == [0, 0] and s1["agent_energy"][1] == 1    # 1 < 2 symbols: lost, free
    assert ev["utter"].tolist() == s1["agent_utter"].tolist()
    check(cfg, p, s0, s1)


def test_utterance_validation():
    cfg, p = world()
    s0 = tiny_state(cfg, agents=agents(((4, 4), 0, 100)))
    with pytest.raises(ValueError):
        ref.step(cfg, p, s0, np.zeros(3, np.int32))                            # parallel: utter required
    with pytest.raises(ValueError):
        ref.step(cfg, p, s0, np.zeros(3, np.int32), utter=np.full((3, 2), cfg.n_symbols + 1))
    cfg_e, p_e = world(m3=emit_control())
    with pytest.raises(ValueError):
        ref.step(cfg_e, p_e, tiny_state(cfg_e), np.zeros(3, np.int32), utter=np.zeros((3, 1)))


def test_emit_by_channel_mode():
    cfg, p = world(m3=M3Config(push_pool=False, utter_cost=3))
    s0 = tiny_state(cfg, agents=agents(((4, 4), 0, 100)))
    s1, ev = ref.step(cfg, p, s0, np.array([schema.a_emit(cfg, 1), 0, 0], np.int32), utter=silent(cfg))
    assert ev["ok"][0] == 0 and s1["agent_signal"][0] == 0 and s1["agent_energy"][0] == 100 - 1 - cfg.emit_cost
    cfg, p = world(m3=emit_control(utter_cost=3))
    s0 = tiny_state(cfg, agents=agents(((4, 4), 0, 100)))
    s1, ev = ref.step(cfg, p, s0, np.array([schema.a_emit(cfg, 1), 0, 0], np.int32))
    assert ev["ok"][0] == 1 and s1["agent_signal"][0] == 2 and s1["agent_energy"][0] == 100 - 1 - 3


def test_delivery_range_line_of_sight_and_profiles():
    profiles = (SensorProfile(), SensorProfile(messages=False))
    cfg, p = world(m3=M3Config(push_pool=False, comm_range=3, profiles=profiles, agent_profile=(0, 0, 0, 1)),
                   n_agents=4)
    terrain = np.zeros((9, 9), np.int32)
    terrain[1, 2] = TERRAIN_ROCK
    s0 = tiny_state(cfg, terrain=terrain, agents=agents(((1, 0), 0, 100), ((1, 3), 0, 100), ((4, 0), 0, 100),
                                                        ((2, 1), 0, 100)))
    u = np.zeros((4, 2), np.int32)
    u[0] = [1, 0]
    s1, ev = ref.step(cfg, p, s0, np.zeros(4, np.int32), utter=u)
    d = delivery(cfg, p, s1)
    assert d[0].tolist() == [False, False, True, False]   # 1: rock between; 2: in range; 3: deaf profile
    assert ev["heard_count"].tolist() == [0, 0, 1, 0]
    cfg2 = dataclasses.replace(cfg, m3=dataclasses.replace(cfg.m3, line_of_sight=False, comm_range=-1))
    assert delivery(cfg2, p, s1)[0].tolist() == [False, True, True, False]
    assert bresenham((1, 0), (1, 3)) == [(1, 1), (1, 2)]


# ------------------------------------------------------------------ TRANSFER (3.7)
def test_transfer_energy_and_matter():
    cfg, p = world(agent_energy_cap=110)
    s0 = tiny_state(cfg, agents=[dict(pos=(4, 4), dir=1, energy=100, carry={0: 3}),
                                 dict(pos=(4, 5), dir=3, energy=100), dict(pos=(0, 0), dir=0, energy=100)])
    te = schema3.a_transfer_e(cfg)
    s1, ev = ref.step(cfg, p, s0, np.array([te, 0, 0], np.int32), utter=silent(cfg))
    give = cfg.m3.transfer_energy                          # 16; receiver 99 (after basal) + 16 = 115 > 110
    assert ev["ok"][0] == 1 and ev["transfer_e"][0] == give
    assert s1["agent_energy"][0] == 100 - 1 - cfg.m3.transfer_cost - give and s1["agent_energy"][1] == 110
    assert s1["agent_recv_energy"][1] == give - 5 and s1["cell_heat"][4, 5] == 1 + 5
    check(cfg, p, s0, s1)
    s2, ev = ref.step(cfg, p, s1, np.array([schema3.a_transfer_m(cfg, 0), 0, 0], np.int32), utter=silent(cfg))
    assert ev["transfer_units"][0] == 1 and s2["agent_carry"][1, 0] == 1 and s2["agent_recv_units"][1] == 1
    assert s2["agent_recv_energy"][1] == 0                 # last tick only
    check(cfg, p, s0, s2)


def test_transfer_failures_keep_cost_and_giver_keeps_one():
    cfg, p = world()
    te = schema3.a_transfer_e(cfg)
    s0 = tiny_state(cfg, agents=agents(((4, 4), 1, 100), ((0, 0), 0, 100)))
    s1, ev = ref.step(cfg, p, s0, np.array([te, 0, 0], np.int32), utter=silent(cfg))    # nobody in front
    assert ev["ok"][0] == 0 and s1["agent_energy"][0] == 100 - 1 - cfg.m3.transfer_cost
    s0 = tiny_state(cfg, agents=agents(((4, 4), 1, 5), ((4, 5), 3, 100)))
    s1, ev = ref.step(cfg, p, s0, np.array([te, 0, 0], np.int32), utter=silent(cfg))
    assert ev["transfer_e"][0] == 2 and s1["agent_energy"][0] == 1                    # 5 - 1 - 1 = 3 -> gives 2
    cfg_off, p_off = world(m3=M3Config(push_pool=False, transfer=False))
    s1, ev = ref.step(cfg_off, p_off, tiny_state(cfg_off, agents=agents(((4, 4), 1, 100), ((4, 5), 3, 100))),
                      np.array([schema3.a_transfer_e(cfg_off), 0, 0], np.int32), utter=silent(cfg_off))
    assert ev["ok"][0] == 0 and s1["agent_energy"][0] == 100 - 1 - cfg_off.m3.transfer_cost


# ------------------------------------------------------------------ pooled PUSH (3.8, M6)
def boulder(m3):
    cfg, p = world(m3=m3, m2=M2Config(law_conditions=False), n_agents=2, H=12, W=12, agent_energy_cap=4000)
    matter = np.zeros((12, 12, 2), np.int32)
    matter[5, 5, 1] = matter[6, 5, 1] = 12                 # 2 cells x 12 units x mass 50 = 1200 > 800
    s0 = tiny_state(cfg, matter=matter, agents=agents(((5, 4), 1, 1000), ((6, 4), 1, 1000)))
    set_bond(s0, (5, 5), (6, 5), 1)
    return cfg, p, s0


def test_pooled_push_moves_what_one_agent_cannot():
    cfg, p, s0 = boulder(M3Config())
    push = schema.a_push(cfg)
    where = lambda s: sorted(map(tuple, np.argwhere(s["cell_matter"][:, :, 1] > 0).tolist()))   # noqa: E731
    s1, ev = ref.step(cfg, p, s0, np.array([push, A_WAIT], np.int32), utter=silent(cfg))
    assert ev["ok"].tolist() == [0, 1] and where(s1) == [(5, 5), (6, 5)]                # alone: too heavy
    s1, ev = ref.step(cfg, p, s0, np.array([push, push], np.int32), utter=silent(cfg))
    assert ev["ok"].tolist() == [1, 1] and where(s1) == [(5, 6), (6, 6)] and s1["cell_bond"][5, 6, 1] == 1
    work = 1 + (1200 >> (cfg.m2.push_mass_shift + 1))
    assert work == 19
    assert s1["agent_energy"].tolist() == [1000 - 1 - cfg.m2.push_cost - work] * 2
    leader = int(ev["push_group"][0])
    assert ev["push_group"].tolist() == [leader, leader] and ev["push_mass"].tolist() == [1200, 1200]
    check(cfg, p, s0, s1)
    cfg_seq, p_seq, s_seq = boulder(M3Config(push_pool=False))                         # v2 sequential pushes
    s1, ev = ref.step(cfg_seq, p_seq, s_seq, np.array([push, push], np.int32), utter=silent(cfg_seq))
    assert ev["ok"].tolist() == [0, 0] and where(s1) == [(5, 5), (6, 5)]


def push_world(n_agents, cells, bonds, units, specs):
    cfg, p = world(m3=M3Config(), m2=M2Config(law_conditions=False), n_agents=n_agents, H=12, W=12,
                   agent_energy_cap=4000)
    matter = np.zeros((12, 12, 2), np.int32)
    for c in cells:
        matter[c][1] = units
    s0 = tiny_state(cfg, matter=matter, agents=agents(*specs))
    for a, b in bonds:
        set_bond(s0, a, b, 1)
    return cfg, p, s0


@pytest.mark.parametrize("tick", range(6))                  # several ticks: both agent orders occur
def test_pooled_push_off_grid_front_beyond_the_edge(tick):
    """WS-M regression: an intent whose front cell is (y, W) is never in C (no IndexError)."""
    cfg, p, s0 = push_world(3, [(5, 5), (6, 5)], [((5, 5), (6, 5))], 12,
                            [((5, 4), 1, 1000), ((3, 11), 1, 1000), ((6, 4), 1, 1000)])
    s0["tick"] = np.int64(tick)
    push = schema.a_push(cfg)
    s1, ev = ref.step(cfg, p, s0, np.array([push, push, push], np.int32), utter=silent(cfg))
    assert ev["ok"].tolist() == [1, 0, 1] and int(ev["push_group"][1]) == -1
    assert int(s1["agent_energy"][1]) == 1000 - cfg.basal_cost - cfg.m2.push_cost
    assert s1["cell_matter"][5, 6, 1] == 12 and s1["cell_matter"][6, 6, 1] == 12
    check(cfg, p, s0, s1)


@pytest.mark.parametrize("tick", range(6))
def test_pooled_push_off_grid_front_does_not_wrap(tick):
    """WS-M regression: a front cell (y, -1) must not wrap to (y, W - 1) and join a far-side component."""
    C = [(5, 10), (5, 11), (6, 10)]                         # 3 cells x 8 units x mass 50 = 1200 > one push_force
    cfg, p, s0 = push_world(2, C, [((5, 10), (5, 11)), ((5, 10), (6, 10))], 8,
                            [((6, 11), 3, 1000), ((5, 0), 3, 1000)])    # agent 1 faces W off the grid at x = -1
    s0["tick"] = np.int64(tick)
    push = schema.a_push(cfg)
    s1, ev = ref.step(cfg, p, s0, np.array([push, push], np.int32), utter=silent(cfg))
    assert ev["ok"].tolist() == [0, 0] and int(ev["push_group"][1]) == -1      # agent 0 alone is too weak
    assert np.array_equal(s1["cell_matter"], s0["cell_matter"])
    assert s1["agent_energy"].tolist() == [1000 - cfg.basal_cost - cfg.m2.push_cost] * 2
    check(cfg, p, s0, s1)


# ------------------------------------------------------------------ receiver-side delivery filters (8.3 controls)
def test_inbox_and_receiver_side_delivery_filters():
    from crucible6.evalx.comm.controls import OnlineControl
    cfg = WorldConfigV3(height=12, width=12, n_agents=4, m2=M2Config(law_conditions=False), m3=M3Config(comm_range=4))
    A, B = cfg.n_agents, schema3.bandwidth(cfg)
    p = gen.generate(cfg, 3)
    s = gen.initial_state(cfg, p, 3)
    r = np.random.default_rng(3)
    delay = OnlineControl("C4", k=1)
    prev, n_heard, n_reach_silent = None, 0, 0
    for t in range(60):
        a = r.integers(0, schema3.n_actions(cfg), A).astype(np.int32)
        u = np.where(r.random((A, B)) < 0.5, r.integers(1, cfg.n_symbols + 1, (A, B)), 0).astype(np.int32)
        s, ev = ref.step(cfg, p, s, a, utter=u)
        snapshot = {k: np.array(v, copy=True) for k, v in s.items()}
        heard, rch = delivery(cfg, p, s), reach(cfg, p, s)
        box = inbox(cfg, p, s)                                         # [receiver, sender, B]
        assert np.array_equal(box.any(axis=2).T, heard) and np.array_equal(ev["heard_count"], heard.sum(axis=0))
        for i, j in zip(*np.nonzero(heard)):
            assert np.array_equal(box[j, i], s["agent_utter"][i])
        n_heard += int(heard.sum())
        assert not inbox(cfg, p, s, np.zeros_like).any()               # C1: silence
        ones = inbox(cfg, p, s, lambda sent: np.ones_like(sent))       # a filter can make silent senders audible,
        assert np.array_equal(ones.any(axis=2).T, rch)                 # but never changes who is within reach
        n_reach_silent += int((rch & ~heard).sum())
        late = inbox(cfg, p, s, lambda sent: delay.deliver(0, t, sent))   # C4: last tick's frames, today's reach
        want = np.zeros((A, A, B), np.int32) if prev is None else np.where(rch.T[:, :, None], prev, 0)
        assert np.array_equal(late, want)
        per = inbox(cfg, p, s, lambda sent: np.broadcast_to(sent, (A, A, B)) * (np.arange(A) == 0)[:, None, None])
        assert not per[1:].any() and np.array_equal(per[0], box[0])     # per-receiver filter [receiver, sender, B]
        for k in snapshot:
            assert np.array_equal(snapshot[k], s[k]), k                # the world state is untouched
        prev = s["agent_utter"].copy()
    assert n_heard > 20 and n_reach_silent > 20
    with pytest.raises(ValueError):
        inbox(cfg, p, s, lambda sent: sent[:, :1])
    with pytest.raises(ValueError):
        inbox(cfg, p, s, lambda sent: sent + cfg.n_symbols + 1)


def test_environment_free_counterfactual_isolates_the_utterance_cost():
    """E7.C1-style silent-speaker re-run: with step 6 skipped (diagnostic flag), the only differences are the
    speaker's energy / last_denergy (-c), the heat at its post-action cell (+c) and the utterance fields."""
    cfg = WorldConfigV3(height=14, width=14, n_agents=5, m2=M2Config(), m3=M3Config(comm_range=-1))
    A, B = cfg.n_agents, schema3.bandwidth(cfg)
    p = gen.generate(cfg, 4)
    s = gen.initial_state(cfg, p, 4)
    r = np.random.default_rng(4)
    checked = 0
    for t in range(40):
        a = r.integers(0, schema3.n_actions(cfg), A).astype(np.int32)
        u = np.where(r.random((A, B)) < 0.5, r.integers(1, cfg.n_symbols + 1, (A, B)), 0).astype(np.int32)
        s1, _ = step_v3(cfg, p, s, a, utter=u, environment=False)
        check(cfg, p, s, s1)
        for i in np.flatnonzero((s["agent_alive"] == 1) & (u > 0).any(axis=1)):
            u2 = u.copy()
            u2[i] = 0
            s2, _ = step_v3(cfg, p, s, a, utter=u2, environment=False)
            if not s1["agent_utter"][i].any() or s1["agent_alive"][i] != s2["agent_alive"][i]:
                continue                                                 # unaffordable, or paid its last energy
            c = int((u[i] > 0).sum()) * cfg.m3.utter_cost
            y, x = s1["agent_pos"][i]
            de = s2["agent_energy"].astype(np.int64) - s1["agent_energy"]
            dh = s1["cell_heat"].astype(np.int64) - s2["cell_heat"]
            assert de[i] == c and np.count_nonzero(de) == 1 and dh[y, x] == c and np.count_nonzero(dh) == 1
            for k in s1:
                if k not in ("agent_energy", "agent_last_denergy", "cell_heat", "agent_utter"):
                    assert np.array_equal(s1[k], s2[k]), k
            checked += 1
        s, _ = ref.step(cfg, p, s, a, utter=u)
    assert checked > 50


# ------------------------------------------------------------------ respawn (3.9, M7)
def test_respawn_from_an_explicit_ledgered_source():
    cfg, p = world(m3=M3Config(push_pool=False, respawn=True, respawn_delay=3, respawn_energy=50))
    s0 = tiny_state(cfg, agents=agents(((4, 4), 0, 1), ((0, 0), 0, 100), ((8, 8), 0, 100)))
    s = s0
    born_at = None
    for t in range(6):
        s, ev = ref.step(cfg, p, s, np.zeros(3, np.int32), utter=silent(cfg))
        check(cfg, p, s0, s)
        if ev["born"][0]:
            born_at = t
            assert s["agent_alive"][0] == 1 and s["agent_energy"][0] == 50 and s["agent_age"][0] == 1
            assert int(ev["energy_in"]) == 50 and not s["agent_carry"][0].any()
            assert len({tuple(x) for x in s["agent_pos"].tolist()}) == 3
    assert born_at == 3                                   # died at tick 0, counter 3 -> born at tick 3
    assert int(s["ledger_energy_in"]) == 50


# ------------------------------------------------------------------ reduction property (section 0)
@pytest.mark.parametrize("m2", [None, M2Config(law_conditions=False)], ids=["v1base", "v2base"])
def test_emit_control_reproduces_the_base_world(m2):
    base = WorldConfig(height=12, width=12, n_agents=4, m2=m2)
    v3 = WorldConfigV3(height=12, width=12, n_agents=4, m2=m2,
                       m3=emit_control(comm_range=base.view // 2, utter_cost=base.emit_cost))
    for seed in (1, 2):
        pb, p3 = gen.generate(base, seed), gen.generate(v3, seed)
        assert all(np.array_equal(pb[k], p3[k]) for k in pb)
        sb, s3 = gen.initial_state(base, pb, seed), gen.initial_state(v3, p3, seed)
        assert all(np.array_equal(sb[k], s3[k]) for k in sb)
        stock = np.full_like(sb["agent_carry"], 2)
        sb, s3 = dict(sb, agent_carry=stock), dict(s3, agent_carry=stock.copy())
        r = np.random.default_rng(seed)
        for _ in range(150):
            a = r.integers(0, schema.n_actions(base), base.n_agents).astype(np.int32)
            sb, eb = ref.step(base, pb, sb, a)
            s3, e3 = ref.step(v3, p3, s3, a)
            for k in sb:
                assert np.array_equal(sb[k], s3[k]), k
            for k in eb:
                assert np.array_equal(np.asarray(eb[k]), np.asarray(e3[k])), k
            assert not s3["agent_recv_energy"].any() and not s3["agent_respawn"].any()


# ------------------------------------------------------------------ conservation on generated v3 worlds
V3_WORLDS = [
    WorldConfigV3(height=12, width=12, n_agents=6, m2=M2Config(), m3=M3Config(boulder_fraction=0.05)),
    WorldConfigV3(height=12, width=12, n_agents=6, m3=M3Config(respawn=True, respawn_delay=5, comm_range=-1)),
    WorldConfigV3(height=12, width=12, n_agents=6, m2=M2Config(law_conditions=False),
                  m3=M3Config(respawn=True, respawn_delay=4, bandwidth=3, profiles=(SensorProfile(),
                                                                                     SensorProfile(radius=1)),
                              agent_profile=(0, 1, 0, 1, 0, 1), placement="split")),
]


def test_exact_conservation_on_generated_v3_worlds():
    cov = {"heard": 0, "transfer_e": 0, "transfer_units": 0, "pooled_ok": 0, "born": 0, "died": 0}
    for wi, cfg in enumerate(V3_WORLDS):
        for seed in (3, 4):
            p = gen.generate(cfg, seed)
            s0 = gen.initial_state(cfg, p, seed)
            s0 = dict(s0, agent_carry=np.full_like(s0["agent_carry"], 2), agent_energy=np.full_like(s0["agent_energy"], 150))
            r = np.random.default_rng(10 * wi + seed)
            A, B, K = cfg.n_agents, schema3.bandwidth(cfg), cfg.chemistry.n_species
            hot = [schema3.a_transfer_e(cfg), schema3.a_transfer_m(cfg, 0), schema.A_MOVE, 2, 3]
            if cfg.m2 is not None:
                hot += [schema.a_push(cfg)] * 3
            s = s0
            for _ in range(250):
                a = np.where(r.random(A) < 0.6, r.choice(hot, A), r.integers(0, schema3.n_actions(cfg), A)).astype(np.int32)
                u = (r.integers(0, cfg.n_symbols + 1, (A, B)) * (r.random((A, B)) < 0.5)).astype(np.int32)
                s, ev = ref.step(cfg, p, s, a, utter=u)
                check(cfg, p, s0, s)
                cov["heard"] += int(ev["heard_count"].sum())
                cov["transfer_e"] += int((ev["transfer_e"] > 0).sum())
                cov["transfer_units"] += int((ev["transfer_units"] > 0).sum())
                cov["pooled_ok"] += int(((ev["push_group"] >= 0) & (ev["ok"] == 1)).sum())
                cov["born"] += int(ev["born"].sum())
                cov["died"] += int(ev["died"].sum())
    print("v3 coverage", cov)
    for k in ("heard", "transfer_e", "transfer_units", "pooled_ok", "born", "died"):
        assert cov[k] > 0, (k, cov)
