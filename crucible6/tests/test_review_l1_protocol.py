"""Independent review (workstream R, M1): the L1 protocol's metrics and controls (docs/reviews/M1_REVIEW.md).

* ep_energy_in (co-primary "energy acquired") is the sum of POSITIVE per-tick energy changes. A reversible reaction
  pair (A + B -> C exothermic, C -> A + B endothermic; reverse pairs are in every candidate set) lets an agent that
  merely spams REACT on two carried units accumulate a large ep_energy_in while acquiring no net energy at all and
  dying exactly as a non-acquiring agent does (finding R-L1-1; strict xfail on the property the registry claims).
* Survival is gained by inaction: WAIT-only lives exactly E0 / basal ticks, and every non-acquiring policy has the
  same undiscounted viability return -E0/16 (documented behaviour, passing tests).
* The frozen control has exactly the initial weights of the matched learner seed (claim verified, passing test).
* Pools written to a cache directory list their seeds in plaintext with default (group/world-readable) permissions;
  l1_run.py caches the SEALED evaluation pool that way (finding R-L1-3; strict xfail).
"""
from __future__ import annotations

import json
import os
import stat

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from crucible6 import schema  # noqa: E402
from crucible6.env.pool import WorldPool  # noqa: E402
from crucible6.env.vecenv import VecEnv  # noqa: E402
from crucible6.gen import handmade as hm  # noqa: E402


def cycle_world():
    """A + B -> C (delta_e +19) and its reverse C -> A + B (-19); one agent carrying one A and one B."""
    cfg = hm.tiny_config(H=5, W=5, n_agents=1, agent_energy_init=300)
    p = hm.tiny_params(cfg, comp=[[1, 0], [0, 1], [1, 1]], mu=[10, 10, 1],
                       reactions=[{"reactants": {0: 1, 1: 1}, "products": {2: 1}},
                                  {"reactants": {2: 1}, "products": {0: 1, 1: 1}}])
    s = hm.tiny_state(cfg, agents=[{"pos": (2, 2), "energy": 300, "carry": {0: 1, 1: 1}}])
    return cfg, p, s


def first_episode(cfg, p, s, policy, horizon=512):
    pool = WorldPool(cfg, [0], [p], [s], [{"seed_used": 0}])
    E = VecEnv(cfg, "ref", n_worlds=1, mode="viability", pool=pool, horizon=horizon, order="sequential")
    obs = E.reset(None)
    net_chem = 0
    state = E._impl.state[0]
    for t in range(horizon):
        a = policy(t)
        prev = state
        obs, r, done, info = E.step(np.full((1, cfg.n_agents), a, np.int32))
        nxt = E._impl.state[0] if not info["world_done"][0] else None
        if nxt is not None and prev["agent_alive"][0]:
            # net chemical energy the agent took out of its carried matter this tick (privileged, evaluator side)
            net_chem += int((prev["agent_carry"][0].astype(np.int64) - nxt["agent_carry"][0]) @ p["species_mu"])
        state = nxt
        if info["ep_done"][0, 0]:
            return {k: float(info[k][0, 0]) for k in ("ep_len", "ep_energy_in", "ep_energy_net", "ep_return",
                                                      "ep_react_ok")}, net_chem
    raise AssertionError("episode did not end")


def test_react_spam_on_a_reversible_pair_inflates_energy_in():
    cfg, p, s = cycle_world()
    react = schema.a_react(cfg)
    m, net_chem = first_episode(cfg, p, s, lambda t: react)
    assert m["ep_energy_net"] == -300 and m["ep_len"] < 300            # dies, faster than WAIT-only
    assert abs(net_chem) <= 19                                          # no net chemical energy acquired
    assert m["ep_energy_in"] > 1000                                     # yet "energy acquired" is huge
    assert m["ep_return"] == pytest.approx(-300 / 16)                   # the viability signal is not fooled


@pytest.mark.xfail(strict=True, reason="M1_REVIEW R-L1-1: ep_energy_in counts gross positive ticks, so reversible "
                                       "REACT cycles inflate it without any net energy acquisition")
def test_energy_acquired_metric_is_bounded_by_net_chemical_gain():
    cfg, p, s = cycle_world()
    m, net_chem = first_episode(cfg, p, s, lambda t: schema.a_react(cfg))
    assert m["ep_energy_in"] <= max(net_chem, 0) + 19


def test_survival_by_inaction_and_viability_return_is_survival_neutral():
    cfg, p, s = cycle_world()
    wait, _ = first_episode(cfg, p, s, lambda t: schema.A_WAIT)
    move, _ = first_episode(cfg, p, s, lambda t: schema.A_TURN_L)
    assert wait["ep_len"] == 300 and wait["ep_energy_in"] == 0          # E0 / basal ticks, zero acquisition
    assert move["ep_len"] == 150                                        # turning costs 1 more per tick
    # undiscounted viability return is -E0/16 for every non-acquiring policy, however long it survives
    assert wait["ep_return"] == move["ep_return"] == pytest.approx(-300 / 16)


def test_frozen_control_has_exactly_the_initial_weights():
    import jax
    from crucible6.config import WorldConfig
    from crucible6.learn import Frozen, PPOHParams, PPORNN
    cfg = WorldConfig()
    hp = PPOHParams(ent_coef=0.05, conv_channels=16, anneal_lr=True, anneal_updates=1220)
    for s in (0, 3):
        a = jax.tree_util.tree_leaves(PPORNN(cfg, s, hp=hp).init()["params"])
        b = jax.tree_util.tree_leaves(Frozen(cfg, s, hp=hp).init()["params"])
        assert len(a) == len(b) and all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a, b))
    c = jax.tree_util.tree_leaves(PPORNN(cfg, 1, hp=hp).init()["params"])
    assert not all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a, c))


@pytest.mark.xfail(strict=True, reason="M1_REVIEW R-L1-3: cached pool manifests hold the seed list in plaintext, "
                                       "group/world-readable; l1_run.py caches the sealed evaluation pool this way")
def test_cached_pool_does_not_publish_its_seeds(tmp_path):
    from crucible6.config import WorldConfig
    cfg = WorldConfig(height=12, width=12, n_agents=2)
    secret = [2 ** 31 + 12345]
    WorldPool.build(cfg, secret, workers=1, cache_dir=tmp_path)
    man = next(tmp_path.glob("pool-*.json"))
    text = man.read_text()
    mode = stat.S_IMODE(man.stat().st_mode)
    assert str(secret[0]) not in text or (mode & 0o077) == 0, (json.loads(text)["seeds_requested"], oct(mode))


def test_observe_reads_no_params_and_hidden_laws_do_not_reach_the_first_observation():
    """observe() output depends only on the state (+ the world-side solidity map): replacing the non-hidden maps that
    still sit in params_public (sun, sources) by garbage, or passing no params at all, changes nothing; two worlds
    that differ only in hidden laws give identical first observations through VecEnv."""
    from crucible6.env import observe, public_params, cell_solid
    cfg, p, s = cycle_world()
    solid = cell_solid(np, cfg, p, s)
    base = observe(np, cfg, None, s, solid=solid)
    junk = dict(public_params(p), sun=np.full_like(p["sun"], 7), src_y=np.zeros(0, np.int32))
    other = observe(np, cfg, junk, s, solid=solid)
    assert all(np.array_equal(base[k], other[k]) for k in base)
    with pytest.raises(ValueError):
        observe(np, cfg, p, s)                                          # hidden params are refused outright
    q = dict(p, species_mu=np.array([50, 3, 40], np.int32), rx_delta_e=-p["rx_delta_e"],
             rx_activation=np.array([7, 9], np.int32))
    pool = WorldPool(cfg, [0, 1], [p, q], [s, s], [{"seed_used": 0}, {"seed_used": 1}])
    E = VecEnv(cfg, "ref", n_worlds=2, mode="viability", pool=pool, horizon=10, order="sequential")
    o = E.reset(None)
    assert np.array_equal(o["grid"][0], o["grid"][1]) and np.array_equal(o["vec"][0], o["vec"][1])
