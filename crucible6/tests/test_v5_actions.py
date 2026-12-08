"""Contract v5 section 3: action ids and symbol bandwidth are resolved from the configuration (never a fixed count),
validation rejects anything outside them, sampling is uniform over exactly the valid ids, and the environment
accepts every validated action."""
import jax
import numpy as np
import pytest

from crucible6 import schema
from crucible6.config import M2Config, M3Config, M4Config, ChemistryBudget, WorldConfig
from crucible6.env import ladder
from crucible6.env.capabilities import (Action, InvalidAction, action_space, capability_table, channel_of,
                                        symbol_bandwidth)
from crucible6.learn.toy import bandit

CONFIGS = {
    "v1_default": WorldConfig(),
    "ladder_level0": ladder.level_cfg(0),
    "v1_k3_s2": WorldConfig(chemistry=ChemistryBudget(n_species=3), n_symbols=2),
    "v2": WorldConfig(m2=M2Config()),
    "v3_parallel": WorldConfig(m2=M2Config(), m3=M3Config()),
    "v3_emit": WorldConfig(m2=M2Config(), m3=M3Config(channel="emit")),
    "v4": WorldConfig(m2=M2Config(), m3=M3Config(), m4=M4Config()),
}


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_ids_names_and_bandwidth_come_from_the_configuration(name):
    cfg = CONFIGS[name]
    sp = action_space(cfg)
    assert sp.n_physical == schema.n_actions(cfg) == len(sp.names) == len(sp.kinds)
    assert list(sp.valid_ids()) == list(range(sp.n_physical))
    assert list(sp.kinds) == [schema.decode_action(cfg, a) for a in range(sp.n_physical)]
    K, S = cfg.chemistry.n_species, cfg.n_symbols
    assert sp.ids_of("GRASP") == [schema.a_grasp(cfg, k) for k in range(K)]
    assert sp.emit_ids() == [schema.a_emit(cfg, s) for s in range(S)]
    assert sp.communication_bandwidth == schema.utter_bandwidth(cfg)
    assert sp.action_costs == tuple(schema.action_cost_table(cfg))
    rows = capability_table(cfg)
    covered = sorted(a for r in rows for a in range(r["id_first"], r["id_last"] + 1))
    assert covered == list(range(sp.n_physical)) and sum(r["count"] for r in rows) == sp.n_physical
    bw = symbol_bandwidth(cfg)
    if name == "v3_parallel" or name == "v4":
        assert sp.channel == "parallel" and sp.communication_bandwidth == cfg.m3.bandwidth == bw["send_per_tick"]
    else:
        assert sp.channel == "emit" and sp.communication_bandwidth == 0 and bw["send_via"] == "EMIT(s) physical ids"


def test_known_counts():
    assert action_space(WorldConfig()).n_physical == 22                      # the M1 elementary interface
    assert action_space(ladder.level_cfg(0)).n_physical == 22
    assert action_space(CONFIGS["v1_k3_s2"]).n_physical == 6 + 2 * 3 + 2
    assert action_space(CONFIGS["v2"]).n_physical == 22 + 10 + 4
    assert action_space(CONFIGS["v3_parallel"]).n_physical == 36 + 6 + 1
    assert action_space(CONFIGS["v4"]).n_physical == 43 + 10 + 3
    assert channel_of(WorldConfig(n_symbols=0)) == "none"


@pytest.mark.parametrize("name", ["v1_default", "v3_parallel"])
def test_validation_rejects_out_of_configuration_actions(name):
    cfg = CONFIGS[name]
    sp = action_space(cfg)
    n, bw = sp.n_physical, sp.communication_bandwidth
    ok_sym = np.zeros((2, 3, bw), np.int32) if bw else None
    sp.validate(Action(np.arange(6, dtype=np.int32).reshape(2, 3) % n, ok_sym))
    for bad in (np.array([[0, 1, n]]), np.array([[-1, 0, 0]]), np.array([[0.0, 1.0, 2.0]])):
        with pytest.raises(InvalidAction):
            sp.validate(Action(bad, None if not bw else np.zeros(bad.shape + (bw,), np.int32)))
    a = np.zeros((2, 3), np.int32)
    if bw == 0:
        with pytest.raises(InvalidAction):
            sp.validate(Action(a, np.ones((2, 3, 1), np.int32)))          # no communication field in this config
    else:
        with pytest.raises(InvalidAction):
            sp.validate(Action(a, None))
        with pytest.raises(InvalidAction):
            sp.validate(Action(a, np.full((2, 3, bw), cfg.n_symbols + 1, np.int32)))
        with pytest.raises(InvalidAction):
            sp.validate(Action(a, np.zeros((2, 3, bw + 1), np.int32)))
        sp.validate(Action(a, np.full((2, 3, bw), cfg.n_symbols, np.int32)))


@pytest.mark.parametrize("name", ["ladder_level0", "v3_parallel"])
def test_sampling_is_uniform_over_exactly_the_valid_ids(name):
    sp = action_space(CONFIGS[name])
    act = sp.sample(jax.random.PRNGKey(0), (200, 64))
    sp.validate(Action(np.asarray(act.physical_action_id), None if act.communication_symbols is None
                       else np.asarray(act.communication_symbols)))
    counts = np.bincount(np.asarray(act.physical_action_id).ravel(), minlength=sp.n_physical)
    assert counts.size == sp.n_physical and counts.min() > 0
    expected = act.physical_action_id.size / sp.n_physical
    chi2 = float(((counts - expected) ** 2 / expected).sum())
    assert chi2 < sp.n_physical + 6 * np.sqrt(2 * sp.n_physical)              # ~6 sigma
    if sp.communication_bandwidth:
        s = np.asarray(act.communication_symbols)
        assert s.min() == 0 and s.max() == CONFIGS[name].n_symbols


def test_non_world_specs():
    fe = bandit(n_worlds=2, n_agents=2, n_actions=5)
    sp = action_space(fe)
    assert sp.n_physical == 5 and sp.communication_bandwidth == 0 and sp.channel == "none"
    with pytest.raises(InvalidAction):
        sp.validate(Action(np.array([5]), None))


def test_environment_accepts_validated_sampled_actions():
    from crucible6.env import VecEnv
    from crucible6.env.pool import WorldPool
    cfg = WorldConfig(height=12, width=12, n_agents=3, n_sources=3, horizon=10)
    pool = WorldPool.build(cfg, [11, 12, 13], workers=1)
    E = VecEnv(cfg, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10)
    sp = action_space(cfg)
    E.reset(jax.random.PRNGKey(0))
    key = jax.random.PRNGKey(1)
    seen = set()
    for _ in range(10):
        key, k = jax.random.split(key)
        a = sp.sample(k, (2, 3))
        sp.validate(Action(np.asarray(a.physical_action_id), None))
        obs, r, done, info = E.step(np.asarray(a.physical_action_id))
        seen |= set(np.asarray(a.physical_action_id).ravel().tolist())
        assert np.isfinite(np.asarray(r)).all()
    assert len(seen) > 5


def _doc_configs():
    from crucible6.evalx import worlds as EW
    from crucible6.gen import m3levels
    from crucible6.gen.families import family_config
    from crucible6.gen.families4 import family_config as fam4
    return {"v1-default": WorldConfig(), "v1-ladder-L0": ladder.level_cfg(0), "v1-ood-chem": EW.CONFIGS["ood_chem"],
            "v2-default": WorldConfig(m2=M2Config()), "v3-emit-v1base": WorldConfig(m3=M3Config.emit_control()),
            "v3-E7": WorldConfig(n_symbols=4, n_agents=6, m2=M2Config(), m3=M3Config()),
            "v3-F1": family_config("F1_scout_forager"), "v3-F2": family_config("F2_assay_novice"),
            "v3-F3": family_config("F3_joint_production"), "v3-F4": family_config("F4_complementary"),
            "v3-L1i": m3levels.l1i_cfg(), "v4-thermal": fam4("M4-thermal"), "v4-regulatory": fam4("M4-regulatory"),
            "v4-mixed": fam4("M4-mixed")}


def test_action_spaces_doc_matches_the_schema():
    """docs/ACTION_SPACES.md section 2: every configuration row (schema version, K, S, id count, channel, Bw,
    observation shapes) equals what the schema computes, so the report cannot drift from the code."""
    from pathlib import Path
    doc = (Path(__file__).resolve().parents[1] / "docs" / "ACTION_SPACES.md").read_text()
    rows = {}
    for line in doc.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 10 and cells[0] in ("key",) + tuple(_doc_configs()):
            rows[cells[0]] = cells
    cfgs = _doc_configs()
    assert set(rows) - {"key"} == set(cfgs)
    for key, cfg in cfgs.items():
        _, _, ver, K, S, n, ch, bw, _, shapes = rows[key]
        sp = action_space(cfg)
        sh = schema.obs_shapes(cfg)
        assert (ver, int(K), int(S), int(n), ch, int(bw)) == (f"v{cfg.schema_version}", cfg.chemistry.n_species,
                                                             cfg.n_symbols, sp.n_physical, sp.channel,
                                                             sp.communication_bandwidth), key
        assert shapes == f"{list(sh['grid'])}, {list(sh['vec'])}", key
