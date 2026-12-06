"""Generation of v3 worlds (INTERFACE_CONTRACTS_v3 sections 0, 2, 3.1, 3.2, 4.1, 5): staged config identity, schema
order, base identity, profile masks, boulders, split placement, hidden params, families."""
import numpy as np
import pytest

from crucible6 import gen, ref, schema
from crucible6.config import ChemistryBudget, M2Config, WorldConfig
from crucible6.gen import schema3
from crucible6.gen.families import FAMILIES, family_config
from crucible6.gen.schema3 import M3Config, SensorProfile, WorldConfigV3
from crucible6.schema import TERRAIN_ROCK


def test_config_identity_and_json():
    v12 = WorldConfigV3(m2=M2Config())
    assert v12.to_json() == WorldConfig(m2=M2Config()).to_json() and v12.spec_hash(4) == WorldConfig(m2=M2Config()).spec_hash(4)
    v3 = WorldConfigV3(m3=M3Config(profiles=(SensorProfile(), SensorProfile(radius=1, species_visible=(0, 2)))))
    assert v3.schema_version == 3 and v3.spec_hash(4) != WorldConfig().spec_hash(4)
    assert WorldConfigV3.from_json(v3.to_json()) == v3


@pytest.mark.parametrize("m2", [None, M2Config()], ids=["v1base", "v2base"])
def test_v3_world_keeps_the_base_world_and_appends_fields(m2):
    base = WorldConfig(height=14, width=14, n_agents=3, m2=m2)
    v3 = WorldConfigV3(height=14, width=14, n_agents=3, m2=m2, m3=M3Config())
    for seed in (0, 5):
        pb, p3 = gen.generate(base, seed), gen.generate(v3, seed)
        assert list(p3)[:len(pb)] == list(pb) and all(np.array_equal(pb[k], p3[k]) for k in pb)
        R, S = p3["rx_reactants"].shape[0], p3["src_species"].shape[0]
        for name, dt, shape in schema3.param_fields(v3, R, S):
            assert p3[name].dtype == np.dtype(dt) and p3[name].shape == tuple(shape), name
        sb, s3 = gen.initial_state(base, pb, seed), gen.initial_state(v3, p3, seed)
        assert all(np.array_equal(sb[k], s3[k]) for k in sb)
        assert list(s3) == [n for n, _, _ in schema3.state_fields(v3)]
        assert s3["agent_utter"].shape == (3, 2) and not s3["agent_utter"].any()
    assert schema3.n_actions(v3) == schema.n_actions(base) + base.chemistry.n_species + 1
    f = schema3.action_factors(v3)
    assert f[-1] == ("TRANSFER_E", 0) and f[-2] == ("TRANSFER_M", base.chemistry.n_species - 1)


def test_profile_species_masks():
    profiles = (SensorProfile(), SensorProfile(species_visible=(1, 3)), SensorProfile(species_visible="draw"))
    cfg = WorldConfigV3(m3=M3Config(profiles=profiles, profile_species_frac=0.5, agent_profile=(0, 1, 2, 2)))
    masks = []
    for seed in range(6):
        p = gen.generate(cfg, seed)
        m = p["profile_species_mask"]
        assert m[0].tolist() == [1] * 6 and m[1].tolist() == [0, 1, 0, 1, 0, 0] and int(m[2].sum()) == 3
        assert p["agent_profile"].tolist() == [0, 1, 2, 2]
        masks.append(tuple(m[2].tolist()))
        assert np.array_equal(m, gen.generate(cfg, seed)["profile_species_mask"])
    assert len(set(masks)) > 1                             # drawn per world
    pub = gen.public_params(p)
    assert "profile_species_mask" not in pub and "agent_profile" in pub


def test_boulders_are_heavy_loose_and_solid():
    cfg = WorldConfigV3(height=16, width=16, n_agents=2, m2=M2Config(), m3=M3Config(boulder_fraction=0.05))
    lo = cfg.m3.boulder_mass_range[0]
    p = gen.generate(cfg, 2)
    s = gen.initial_state(cfg, p, 2)
    base = gen.initial_state(WorldConfig(height=16, width=16, n_agents=2, m2=M2Config()), p, 2)
    added = s["cell_matter"].sum(-1) - base["cell_matter"].sum(-1)
    cells = np.argwhere(added > 0)
    free = int(((s["cell_terrain"] != TERRAIN_ROCK) & (base["cell_matter"].sum(-1) == 0)).sum())
    assert len(cells) == int(0.05 * free + 0.5)
    mass = s["cell_matter"].astype(np.int64) @ p["species_mass"].astype(np.int64)
    for y, x in cells:
        assert mass[y, x] >= lo and mass[y, x] >= cfg.solid_mass
    assert not s["cell_bond"].any()                        # loose
    for y, x in s["agent_pos"]:
        assert mass[y, x] < cfg.solid_mass


def test_split_placement_puts_profiles_in_disjoint_bands():
    cfg = WorldConfigV3(height=12, width=12, n_agents=4, m3=M3Config(
        placement="split", profiles=(SensorProfile(), SensorProfile(radius=1)), agent_profile=(0, 1, 0, 1)))
    for seed in range(5):
        p = gen.generate(cfg, seed)
        s = gen.initial_state(cfg, p, seed)
        xs = s["agent_pos"][:, 1]
        assert all(x < 6 for x in xs[[0, 2]]) and all(x >= 6 for x in xs[[1, 3]])
        assert len({tuple(c) for c in s["agent_pos"].tolist()}) == 4


@pytest.mark.parametrize("name", FAMILIES)
def test_families_are_generated_configurations(name):
    cfg = family_config(name)
    assert cfg.m3 is not None
    for seed in (0, 1):
        p = gen.generate(cfg, seed)
        s0 = gen.initial_state(cfg, p, seed)
        s = s0
        r = np.random.default_rng(seed)
        B = schema3.bandwidth(cfg)
        for _ in range(30):
            a = r.integers(0, schema3.n_actions(cfg), cfg.n_agents).astype(np.int32)
            u = r.integers(0, cfg.n_symbols + 1, (cfg.n_agents, B)).astype(np.int32)
            s, _ = ref.step(cfg, p, s, a, utter=u)
            assert ref.invariants(cfg, p, s0, s)["ok"]
    if name in ("F1_scout_forager", "F2_assay_novice"):
        assert len(cfg.m3.profiles) == 2 and cfg.m3.profiles[0] != cfg.m3.profiles[1]   # asymmetric bodies
    if name == "F4_complementary":                         # asymmetric bodies drawn per world
        masks = [gen.generate(cfg, s)["profile_species_mask"] for s in range(8)]
        assert all(int(m[0].sum()) == int(m[1].sum()) == 2 for m in masks)
        assert len({m.tobytes() for m in masks}) > 1 and sum(not np.array_equal(m[0], m[1]) for m in masks) >= 6
