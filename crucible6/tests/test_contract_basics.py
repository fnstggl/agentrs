"""Contract smoke tests owned by the lead: schema/rng are self-consistent and identical across numpy and jax."""
import numpy as np
import pytest

from crucible6 import rng, schema
from crucible6.config import WorldConfig


def test_action_encoding_is_contiguous():
    cfg = WorldConfig()
    K, S = cfg.chemistry.n_species, cfg.n_symbols
    ids = [schema.A_WAIT, schema.A_MOVE, schema.A_TURN_L, schema.A_TURN_R]
    ids += [schema.a_grasp(cfg, k) for k in range(K)] + [schema.a_release(cfg, k) for k in range(K)]
    ids += [schema.a_react(cfg), schema.a_heat(cfg)] + [schema.a_emit(cfg, s) for s in range(S)]
    assert ids == list(range(schema.n_actions(cfg))) == list(range(cfg.n_actions))
    assert len(schema.action_cost_table(cfg)) == cfg.n_actions


def test_spec_hash_depends_on_config_and_seed():
    a, b = WorldConfig(), WorldConfig(height=40)
    assert a.spec_hash(1) == WorldConfig().spec_hash(1) != a.spec_hash(2)
    assert a.spec_hash(1) != b.spec_hash(1)


def test_hash_and_order_identical_on_numpy_and_jax():
    jnp = pytest.importorskip("jax.numpy")
    import jax
    # C6-TEST-1 root cause (WS-EL, D6-59): this flag is process-global; restore it so later tests in the same
    # xdist worker (e.g. test_learn_pop's learning check) do not silently train in x64
    prev = bool(jax.config.jax_enable_x64)
    jax.config.update("jax_enable_x64", True)
    try:
        for seed in (0, 1, 2**31 + 7):
            for tick in (0, 5, 2**33 + 3):
                idx = np.arange(64, dtype=np.uint32)
                h_np = rng.hash4(np, seed, np.int64(tick), rng.STREAM_ORDER, idx)
                h_j = rng.hash4(jnp, seed, jnp.int64(tick), rng.STREAM_ORDER, jnp.asarray(idx))
                assert np.array_equal(h_np, np.asarray(h_j))
                assert np.array_equal(rng.agent_order(np, seed, np.int64(tick), 16),
                                      np.asarray(rng.agent_order(jnp, seed, jnp.int64(tick), 16)))
    finally:
        jax.config.update("jax_enable_x64", prev)


def test_config_json_round_trip():
    from crucible6.config import ChemistryBudget
    c = WorldConfig(height=20, chemistry=ChemistryBudget(n_species=9), source_period_range=(3, 9))
    assert WorldConfig.from_json(c.to_json()) == c
    assert WorldConfig.from_json(c.to_json()).spec_hash(5) == c.spec_hash(5)


def test_v2_config_round_trips_through_store_and_pool_loaders():
    from crucible6.config import M2Config
    from crucible6.kernel.store import config_from_json
    from crucible6.env.pool import _cfg_from_json
    c = WorldConfig(m2=M2Config())
    assert config_from_json(c.to_json()) == c == _cfg_from_json(c.to_json())
    assert isinstance(config_from_json(c.to_json()).m2, M2Config)
    v1 = WorldConfig()
    assert config_from_json(v1.to_json()) == v1 == _cfg_from_json(v1.to_json())
