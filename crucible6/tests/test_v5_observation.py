"""Contract v5 section 2: the seven observation fields are an exact re-labelling of the env.observe v1 layout
(partition of the grid channels and vec entries, shapes from the WorldConfig, ABSENT where a configuration has no
channel), and split / merge round-trip bit for bit (numpy, jax, under jit)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from crucible6 import schema
from crucible6.config import M2Config, M3Config, M4Config, SensorProfile, WorldConfig
from crucible6.env import ladder
from crucible6.env.observation import (FIELDS, GRID_RULES, VEC_RULES, FieldValue, LayoutError, Observation,
                                       ObservationLayout, observe_v5)
from crucible6.learn.toy import bandit

CONFIGS = {
    "v1_default": WorldConfig(),
    "ladder_level0": ladder.level_cfg(0),
    "v1_silent": WorldConfig(n_symbols=0),
    "v2": WorldConfig(m2=M2Config()),
    "v3_parallel": WorldConfig(m2=M2Config(), m3=M3Config()),
    "v3_emit": WorldConfig(m2=M2Config(), m3=M3Config(channel="emit")),
    "v3_hear_far_assay": WorldConfig(m2=M2Config(), m3=M3Config(comm_range=-1, profiles=(
        SensorProfile(), SensorProfile(assay=True, compass=True)), agent_profile=(0, 1, 0, 1))),
    "v4": WorldConfig(m2=M2Config(), m3=M3Config(), m4=M4Config()),
}


def _rand_obs(shapes, lead, seed=0):
    r = np.random.default_rng(seed)
    return {k: r.standard_normal(lead + tuple(shapes[k])).astype(np.float32) for k in ("grid", "vec")}


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_fields_partition_the_v1_layout_with_config_shapes(name):
    cfg = CONFIGS[name]
    L = ObservationLayout(cfg)
    gnames, vnames = schema.obs_grid_channels(cfg), schema.obs_vec_fields(cfg)
    V = cfg.view
    gi = sorted(i for s in L.fields.values() for i in s.grid_index)
    vi = sorted(i for s in L.fields.values() for i in s.vec_index)
    assert gi == list(range(len(gnames))) and vi == list(range(len(vnames)))       # every channel exactly once
    for f, s in L.fields.items():
        assert [gnames[i] for i in s.grid_index] == list(s.grid_names)
        assert [vnames[i] for i in s.vec_index] == list(s.vec_names)
        if s.grid_index:
            assert s.grid_shape == (V, V, len(s.grid_index))
        if s.vec_index:
            assert s.vec_shape == (len(s.vec_index),)
        assert s.present == (f not in L.absent)
    d = L.describe()
    assert set(d) == set(FIELDS)
    # fixed v1 semantics in every configuration
    assert {"terrain_0", "matter_0", "heat", "blocked", "agent", "out_of_bounds"} <= set(L.fields["sensory_grid"].grid_names)
    assert L.fields["internal_state"].vec_names[:4] == ("energy", "denergy", "heat_here", "carry_total")
    assert L.fields["previous_action_success"].vec_names == ("last_ok",)
    assert L.fields["previous_action"].vec_names[:schema.n_actions(cfg)] == tuple(
        f"last_action_{a}" for a in range(schema.n_actions(cfg)))
    assert L.fields["sensory_grid"].grid_index and L.fields["internal_state"].vec_index


def test_absent_fields_follow_the_configuration():
    v1 = ObservationLayout(CONFIGS["v1_default"])
    assert set(v1.absent) == {"instrument_readings", "visible_artifact_state"}
    assert v1.fields["received_symbols"].grid_names == tuple(f"signal_{s}" for s in range(4))
    silent = ObservationLayout(CONFIGS["v1_silent"])
    assert set(silent.absent) == {"instrument_readings", "visible_artifact_state", "received_symbols"}
    v2 = ObservationLayout(CONFIGS["v2"])
    assert set(v2.absent) == {"instrument_readings"}
    assert v2.fields["visible_artifact_state"].grid_names == ("bond_fwd", "bond_right", "mark_1", "mark_2", "mark_3",
                                                              "mark_4")
    v3 = ObservationLayout(CONFIGS["v3_parallel"])
    assert not v3.absent
    assert v3.fields["instrument_readings"].grid_names == ("assay",)
    assert "assay" in v3.describe()["instrument_readings"]["constant_zero"]        # no assay profile: declared 0
    assert all(n.startswith(("signal_", "msg_")) for n in v3.fields["received_symbols"].grid_names)
    assert any(n.startswith("own_utter_") for n in v3.fields["previous_action"].vec_names)
    hf = ObservationLayout(CONFIGS["v3_hear_far_assay"])
    assert any(n.startswith("heard_") for n in hf.fields["received_symbols"].vec_names)
    assert "assay" not in hf.constant_zero and "compass_0" not in hf.constant_zero
    v4 = ObservationLayout(CONFIGS["v4"])
    assert v4.fields["instrument_readings"].vec_names[-1] == f"reading_bit_{schema.READING_BITS - 1}"
    assert "record" in v4.fields["visible_artifact_state"].grid_names
    assert v4.fields["visible_artifact_state"].vec_names[0] == "read_0_0"


def test_rules_are_disjoint_on_every_name():
    import re
    for cfg in CONFIGS.values():
        for names, rules in ((schema.obs_grid_channels(cfg), GRID_RULES), (schema.obs_vec_fields(cfg), VEC_RULES)):
            for n in names:
                assert sum(bool(re.fullmatch(p, n)) for p, _ in rules) == 1, n
    with pytest.raises(LayoutError):
        from crucible6.env.observation import _classify
        _classify("time_to_horizon", VEC_RULES)          # an unknown channel can never silently join a field


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_round_trip_numpy_and_jax_bit_exact(name):
    cfg = CONFIGS[name]
    L = ObservationLayout(cfg)
    o = _rand_obs(schema.obs_shapes(cfg), (2, 3))
    o5 = L.split(o)
    assert isinstance(o5, Observation)
    for f in FIELDS:
        v = getattr(o5, f)
        assert (v is None) == (f in L.absent)
    back = L.merge(o5)
    for k in o:
        assert back[k].dtype == o[k].dtype and np.array_equal(back[k], o[k])
    # jax arrays, inside jit, and split o merge o split
    oj = {k: jnp.asarray(v) for k, v in o.items()}
    back_j = jax.jit(lambda x: L.merge(L.split(x)))(oj)
    for k in o:
        assert np.array_equal(np.asarray(back_j[k]), o[k])
    o5b = L.split(L.merge(o5))
    for a, b in zip(jax.tree_util.tree_leaves(o5), jax.tree_util.tree_leaves(o5b)):
        assert np.array_equal(a, b)
    # values: each field part equals the named channels of the packed form
    gn = schema.obs_grid_channels(cfg)
    for f, s in L.fields.items():
        if s.grid_index:
            for j, i in enumerate(s.grid_index):
                assert np.array_equal(getattr(o5, f).grid[..., j], o["grid"][..., gn.index(s.grid_names[j])])


def test_split_and_merge_reject_anything_but_the_layout():
    cfg = CONFIGS["v1_default"]
    L = ObservationLayout(cfg)
    o = _rand_obs(schema.obs_shapes(cfg), (4,))
    for extra in ("params", "seed", "info", "state"):
        with pytest.raises(LayoutError):
            L.split(dict(o, **{extra: np.zeros(1)}))
    with pytest.raises(LayoutError):
        L.split({"grid": o["grid"][..., :-1], "vec": o["vec"]})
    o5 = L.split(o)
    with pytest.raises(LayoutError):                  # an ABSENT field cannot be supplied
        L.merge(o5._replace(instrument_readings=FieldValue(None, np.zeros((4, 1), np.float32))))
    with pytest.raises(LayoutError):
        L.merge(o5._replace(internal_state=None))


def test_non_world_spec_maps_whole_grid_and_vec():
    fe = bandit(n_worlds=2, n_agents=2, n_actions=3)
    L = ObservationLayout(fe)
    assert set(L.absent) == set(FIELDS) - {"sensory_grid", "internal_state"}
    o = _rand_obs(fe.obs_shapes, (5,))
    back = L.merge(L.split(o))
    assert all(np.array_equal(back[k], o[k]) for k in o)


@pytest.fixture(scope="module")
def tiny_pool():
    from crucible6.env.pool import WorldPool
    cfg = WorldConfig(height=12, width=12, n_agents=3, n_sources=3, horizon=10)
    return cfg, WorldPool.build(cfg, [11, 12, 13], workers=1)


def test_v5_observation_equals_what_vecenv_hands_out(tiny_pool):
    """The world-side helper and the jitted VecEnv produce the same packed observation; its v5 fields carry the
    world's agent values (energy / 1000, carry, last_ok) exactly where the contract says."""
    from crucible6.env import VecEnv
    cfg, pool = tiny_pool
    fe = VecEnv(cfg, "jax", n_worlds=3, mode="viability", pool=pool, order="sequential", horizon=10).functional()
    _, obs = fe.reset(jax.random.PRNGKey(0))
    L = ObservationLayout(cfg)
    for b in range(3):
        o5 = observe_v5(np, cfg, pool.params[b], pool.states[b])
        packed = L.merge(o5)
        np.testing.assert_allclose(np.asarray(obs["grid"][b]), packed["grid"], atol=1e-6)
        np.testing.assert_allclose(np.asarray(obs["vec"][b]), packed["vec"], atol=1e-6)
        st = pool.states[b]
        iv = L.fields["internal_state"].vec_names
        np.testing.assert_allclose(o5.internal_state.vec[:, iv.index("energy")], st["agent_energy"] / 1000.0, atol=1e-6)
        for k in range(cfg.chemistry.n_species):
            np.testing.assert_allclose(o5.internal_state.vec[:, iv.index(f"carry_{k}")],
                                       st["agent_carry"][:, k] / cfg.carry_cap, atol=1e-6)
        np.testing.assert_array_equal(o5.previous_action_success.vec[:, 0], st["agent_last_ok"].astype(np.float32))
