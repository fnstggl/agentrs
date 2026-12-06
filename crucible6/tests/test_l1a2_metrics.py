"""L1-A2 metric attribution (crucible6.evalx.l1a2 / l1a2_harness): exact per-agent REACT accounting from the world.

* forward/reverse cycling of a reversible pair nets exactly 0 chemical energy (the agent pays only costs), while the
  old gross metric ep_energy_in grows (M1_REVIEW R-L1-1);
* a genuine exothermic conversion counts in full; the energy-cap excess is not credited;
* the attribution replays the world's REACT rule exactly (index priority, affordability of endothermic reactions,
  catalysts, the REACT cost) and agrees with ref events (rx_agent_count), energy and carry changes on random states;
* the jax harness equals the reference harness, and passes the L1 pipeline's own statistics through unchanged.
"""
from __future__ import annotations

import copy
import os

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from crucible6 import gen, ref, schema  # noqa: E402
from crucible6.config import WorldConfig  # noqa: E402
from crucible6.env.pool import WorldPool  # noqa: E402
from crucible6.evalx import l1a2 as P  # noqa: E402
from crucible6.evalx import l1a2_harness as H  # noqa: E402
from crucible6.gen import handmade as hm  # noqa: E402


def one_world_pool(cfg, p, s):
    return WorldPool(cfg, [0], [p], [s], [{"seed_used": 0}])


def cycle_world(energy=300):
    """A + B -> C (delta_e +19) and its reverse C -> A + B (-19); one agent carrying one A and one B."""
    cfg = hm.tiny_config(H=5, W=5, n_agents=1, agent_energy_init=300)
    p = hm.tiny_params(cfg, comp=[[1, 0], [0, 1], [1, 1]], mu=[10, 10, 1],
                       reactions=[{"reactants": {0: 1, 1: 1}, "products": {2: 1}},
                                  {"reactants": {2: 1}, "products": {0: 1, 1: 1}}])
    s = hm.tiny_state(cfg, agents=[{"pos": (2, 2), "energy": energy, "carry": {0: 1, 1: 1}}])
    return cfg, p, s


def exo_world(energy=300, carry=None, cap=2000):
    """A -> B + C with delta_e = 40 - 15 = +25 (no reverse reaction)."""
    cfg = hm.tiny_config(H=5, W=5, n_agents=1, agent_energy_cap=cap)
    p = hm.tiny_params(cfg, comp=[[1, 1], [1, 0], [0, 1]], mu=[40, 10, 5],
                       reactions=[{"reactants": {0: 1}, "products": {1: 1, 2: 1}}])
    s = hm.tiny_state(cfg, agents=[{"pos": (2, 2), "energy": energy, "carry": carry or {0: 2}}])
    return cfg, p, s


def run_ticks(cfg, p, s, actions, horizon=512):
    """Step a RefHarness with the given per-tick action (one agent); returns (harness, list of info)."""
    h = H.RefHarness(cfg, one_world_pool(cfg, p, s), horizon=horizon)
    h.reset()
    infos = []
    for a in actions:
        _, _, _, info = h.step(np.full((1, cfg.n_agents), a, np.int32))
        infos.append(info)
        if info["world_done"][0]:
            break
    return h, infos


def assert_no_mismatch(h):
    ch = h.x["checks"]
    assert all(int(ch[k]) == 0 for k in P.CHECK_KEYS if k.endswith("mismatch")), ch


def test_forward_reverse_cycling_nets_zero_minus_costs():
    cfg, p, s = cycle_world()
    react = schema.a_react(cfg)
    h, infos = run_ticks(cfg, p, s, [react] * 10)
    last = infos[-1]
    assert int(last["ep_net_chem"][0, 0]) == 0                       # 5 x (+19) + 5 x (-19)
    assert int(last["ep_rx_ok"][0, 0]) == 10 and int(last["ep_rx_reversals"][0, 0]) == 9
    assert int(last["ep_rx_gain"][0, 0]) == 95 and int(last["ep_rx_loss"][0, 0]) == -95
    assert int(h.states()[0]["agent_energy"][0]) == 300 - 10 * (cfg.basal_cost + cfg.react_cost)   # zero minus costs
    assert float(last["ep_energy_in"][0, 0]) == 5 * (19 - 2)        # the old gross metric grows anyway
    assert int(h.x["checks"]["energy_checked"]) == 10
    assert_no_mismatch(h)


def test_react_spam_until_death_acquires_nothing_and_obeys_the_survival_bound():
    cfg, p, s = cycle_world()
    react = schema.a_react(cfg)
    ev, ch = H.ref_first_episodes(H.RefHarness(cfg, one_world_pool(cfg, p, s)), lambda t, h, o: np.full((1, 1), react))
    net, length, gross = int(ev["ep_net_chem"][0, 0, 0]), int(ev["ep_len"][0, 0, 0]), float(ev["ep_energy_in"][0, 0, 0])
    assert net in (0, 19) and length < P.WAIT_SURVIVAL and gross > 1000
    assert length <= cfg.agent_energy_init + net                    # exact survival bound
    assert all(v == 0 for k, v in ch.items() if k.endswith("mismatch")) and ch["energy_checked"] == length
    # independent privileged ledgers from the world's own events (one agent): sum of rx_agent_count . rx_delta_e,
    # and the chemical potential taken out of the carry on REACT ticks the agent survived
    st = s
    by_events, mu_out, last_death_tick_rx = 0, 0, 0
    for _ in range(length):
        nxt, evn = ref.step(cfg, p, st, np.full(1, react, np.int32))
        by_events += int(evn["rx_agent_count"].astype(np.int64) @ p["rx_delta_e"])
        if evn["rx_agent_count"].sum() and nxt["agent_alive"][0]:
            mu_out += int((st["agent_carry"][0].astype(np.int64) - nxt["agent_carry"][0]) @ p["species_mu"])
        elif evn["rx_agent_count"].sum():
            last_death_tick_rx = int(evn["rx_agent_count"].astype(np.int64) @ p["rx_delta_e"])
        st = nxt
    assert by_events == net and mu_out + last_death_tick_rx == net
    assert st["agent_alive"][0] == 0


def test_genuine_exothermic_gain_counts():
    cfg, p, s = exo_world()
    react = schema.a_react(cfg)
    h, infos = run_ticks(cfg, p, s, [react, react, react])
    assert [int(i["ep_rx_ok"][0, 0]) for i in infos] == [1, 2, 2]  # third REACT: nothing left to react
    assert int(infos[-1]["ep_net_chem"][0, 0]) == 50
    assert int(h.states()[0]["agent_energy"][0]) == 300 + 50 - 3 * (cfg.basal_cost + cfg.react_cost)
    assert int(infos[-1]["ep_react_tries"][0, 0]) == 3
    assert_no_mismatch(h)
    hw, iw = run_ticks(cfg, p, s, [schema.A_WAIT] * 3)              # inaction acquires nothing
    assert int(iw[-1]["ep_net_chem"][0, 0]) == 0


def test_energy_cap_excess_is_not_credited():
    cfg, p, s = exo_world(energy=1990, carry={0: 1})
    h, infos = run_ticks(cfg, p, s, [schema.a_react(cfg)])
    assert int(infos[0]["ep_net_chem"][0, 0]) == 12                 # 1990 - 1 - 1 + 25 = 2013 -> capped at 2000
    assert int(infos[0]["ep_cap_spill"][0, 0]) == 13
    assert int(h.states()[0]["agent_energy"][0]) == 2000
    assert_no_mismatch(h)


def priority_world(energy):
    """X -> Y + Z (index 0, delta_e -50) precedes Y + Z -> X (index 1, +50); the agent carries X, Y and Z."""
    cfg = hm.tiny_config(H=5, W=5, n_agents=1)
    p = hm.tiny_params(cfg, comp=[[1, 1], [1, 0], [0, 1]], mu=[10, 30, 30],
                       reactions=[{"reactants": {0: 1}, "products": {1: 1, 2: 1}},
                                  {"reactants": {1: 1, 2: 1}, "products": {0: 1}}])
    s = hm.tiny_state(cfg, agents=[{"pos": (2, 2), "energy": energy, "carry": {0: 1, 1: 1, 2: 1}}])
    return cfg, p, s


@pytest.mark.parametrize("energy,expect", [(300, -50), (30, 50), (2, 50), (1, 0)])
def test_first_applicable_reaction_and_affordability(energy, expect):
    cfg, p, s = priority_world(energy)
    att = P.react_attribution(np, cfg, {k: v[None] for k, v in p.items()}, {k: np.asarray(v)[None] for k, v in s.items()},
                              np.full((1, 1), schema.a_react(cfg)))
    assert int(att["credited"][0, 0]) == expect
    h, infos = run_ticks(cfg, p, s, [schema.a_react(cfg)])
    assert int(infos[0]["ep_net_chem"][0, 0]) == expect
    assert_no_mismatch(h)
    if energy == 1:                                                  # cannot pay the REACT cost after upkeep: dies
        assert not att["pay"][0, 0] and int(h.x["checks"]["energy_checked"]) == 1


def test_catalyst_must_be_carried():
    cfg = hm.tiny_config(H=5, W=5, n_agents=1)
    p = hm.tiny_params(cfg, comp=[[1, 1], [1, 0], [0, 1]], mu=[40, 10, 5],
                       reactions=[{"reactants": {1: 1, 2: 1}, "products": {0: 1}, "catalyst": -1},
                                  {"reactants": {0: 1}, "products": {1: 1, 2: 1}, "catalyst": 2}])
    for carry, expect in (({0: 1}, 0), ({0: 1, 2: 1}, 25)):
        s = hm.tiny_state(cfg, agents=[{"pos": (2, 2), "energy": 300, "carry": carry}])
        h, infos = run_ticks(cfg, p, s, [schema.a_react(cfg)])
        assert int(infos[0]["ep_net_chem"][0, 0]) == expect
        assert_no_mismatch(h)


def random_states_world(seed, cfg):
    p = gen.generate(cfg, seed)
    s = gen.initial_state(cfg, p, seed)
    g = np.random.default_rng(seed)
    s["agent_carry"][:] = g.integers(0, 3, s["agent_carry"].shape)
    s["agent_energy"][:] = g.choice([1, 2, 3, 40, 300, 1995], cfg.n_agents)
    return p, s


def test_attribution_agrees_with_ref_events_energy_and_carry_on_random_states():
    cfg = WorldConfig(height=12, width=12, n_agents=4, n_sources=3)
    react = schema.a_react(cfg)
    n_cmp = 0
    for seed in range(6):
        p, s = random_states_world(seed, cfg)
        g = np.random.default_rng(100 + seed)
        R = p["rx_reactants"].shape[0]
        for t in range(40):
            acts = np.where(g.random(cfg.n_agents) < 0.6, react, g.integers(0, schema.n_actions(cfg), cfg.n_agents))
            att = P.react_attribution(np, cfg, {k: np.asarray(v)[None] for k, v in p.items()},
                                      {k: np.asarray(v)[None] for k, v in s.items()}, acts[None])
            nxt, ev = ref.step(cfg, p, s, acts.astype(np.int32))
            counts = np.zeros(R, np.int64)
            for i in range(cfg.n_agents):
                if att["ok"][0, i]:
                    counts[att["r_star"][0, i]] += 1
            assert np.array_equal(counts, ev["rx_agent_count"])
            tried = att["tried"][0]
            assert np.array_equal(nxt["agent_last_denergy"][tried], att["expected_denergy"][0][tried])
            assert np.array_equal(ev["ok"][tried].astype(bool), att["ok"][0][tried])
            live = tried & (nxt["agent_alive"] == 1)
            assert np.array_equal((nxt["agent_carry"] - s["agent_carry"])[live], att["dcarry"][0][live])
            n_cmp += int(tried.sum())
            s = nxt
            if not s["agent_alive"].any():
                break
    assert n_cmp > 200


@pytest.fixture(scope="module")
def small_pool():
    cfg = WorldConfig(height=12, width=12, n_agents=3, n_sources=3, horizon=64)
    pool = WorldPool.build(cfg, [21, 22], workers=1)
    pool = copy.deepcopy(pool)
    g = np.random.default_rng(5)
    for st in pool.states:
        st["agent_carry"][:] = g.integers(0, 3, st["agent_carry"].shape)
        st["agent_energy"][:] = g.choice([20, 60, 300], cfg.n_agents)
    return cfg, pool


def test_jax_harness_equals_ref_harness_and_passes_the_l1_pipeline_through(small_pool):
    import jax
    import jax.numpy as jnp
    from crucible6.env.vecenv import make_functional as base_functional
    from crucible6.evalx.l1a2_policies import Schedule
    from crucible6.learn.train import make_evaluator
    cfg, pool = small_pool
    B, A, T = len(pool), cfg.n_agents, cfg.horizon
    g = np.random.default_rng(9)
    react = schema.a_react(cfg)
    table = np.where(g.random((T, B * A)) < 0.5, react, g.integers(0, schema.n_actions(cfg), (T, B * A))).astype(np.int32)
    L = Schedule(cfg, 0)
    fe = H.make_functional(cfg, pool, horizon=T)
    ev_j, ch_j = H.evaluate(H.make_scorer(fe, L), {"table": jnp.asarray(table)}, [jax.random.PRNGKey(0)])
    ev_r, ch_r = H.ref_first_episodes(H.RefHarness(cfg, pool, horizon=T), lambda t, h, o: table[t].reshape(B, A), T)
    assert ev_j["recorded"].all() and ev_r["recorded"].all()
    for k in ev_r:
        if k.startswith("ep_"):
            np.testing.assert_array_equal(np.asarray(ev_j[k], np.float64), np.asarray(ev_r[k], np.float64), err_msg=k)
    assert ch_j == ch_r and ch_j["energy_checked"] > 50
    assert all(v == 0 for k, v in ch_j.items() if k.endswith("mismatch"))
    assert np.abs(ev_j["ep_net_chem"]).sum() > 0                    # REACT outcomes were exercised
    base = make_evaluator(base_functional(cfg, pool, B, P.MODE, T, order="sequential"), L, T)
    out = jax.device_get(base({"table": jnp.asarray(table)}, jax.random.PRNGKey(0), jax.random.PRNGKey(0)))
    for k in ("ep_len", "ep_energy_in", "ep_energy_net", "ep_react_ok", "ep_return"):
        np.testing.assert_array_equal(np.asarray(out[k]), np.asarray(ev_j[k][0]), err_msg=k)
    np.testing.assert_array_equal(np.asarray(out["ep_react_ok"]), np.asarray(ev_j["ep_rx_ok"][0], np.float32))
