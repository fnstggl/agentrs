"""World generator (INTERFACE_CONTRACTS section 2): determinism, schema conformance, chemistry constraints,
terrain/sun/sources/deposits, initial state."""
import dataclasses
import pathlib
import re
from itertools import product

import numpy as np
import pytest

from crucible6 import gen, schema
from crucible6.config import ChemistryBudget, WorldConfig
from crucible6.gen.chemistry import all_compositions, enumerate_candidates, generate_chemistry
from crucible6.schema import A_WAIT, TERRAIN_FLOOR, TERRAIN_ROCK, TERRAIN_SOIL


def budget(**kw):
    return WorldConfig(chemistry=dataclasses.replace(ChemistryBudget(), **kw))


CFGS = [WorldConfig(), WorldConfig(height=16, width=24, n_agents=8),
        budget(n_atoms=5, max_atoms_per_species=5, n_species=10), budget(n_species=10, n_reactions=12, max_coeff=1)]


def test_generate_is_deterministic_and_seed_dependent():
    cfg = WorldConfig()
    a, b, c = gen.generate(cfg, 42), gen.generate(cfg, 42), gen.generate(cfg, 43)
    assert list(a) == list(b)
    for k in a:
        assert np.array_equal(a[k], b[k]) and a[k].dtype == b[k].dtype
    assert any(not np.array_equal(a[k], c[k]) for k in a if a[k].shape == c[k].shape and k != "seed")
    s1, s2 = gen.initial_state(cfg, a, 42), gen.initial_state(cfg, b, 42)
    for k in s1:
        assert np.array_equal(s1[k], s2[k])


@pytest.mark.parametrize("cfg", CFGS, ids=["default", "16x24x8", "ood", "maxcoeff1"])
def test_params_and_state_follow_schema(cfg):
    for seed in (0, 1, 2):
        p = gen.generate(cfg, seed)
        R, S = p["rx_reactants"].shape[0], p["src_species"].shape[0]
        fields = schema.param_fields(cfg, R, S)
        assert list(p) == [f[0] for f in fields]
        for name, dt, shape in fields:
            assert p[name].dtype == np.dtype(dt) and p[name].shape == tuple(shape), name
        st = gen.initial_state(cfg, p, seed)
        fields = schema.state_fields(cfg)
        assert list(st) == [f[0] for f in fields]
        for name, dt, shape in fields:
            assert st[name].dtype == np.dtype(dt) and st[name].shape == tuple(shape), name
        assert int(p["seed"]) == seed


@pytest.mark.parametrize("cfg", CFGS, ids=["default", "16x24x8", "ood", "maxcoeff1"])
def test_chemistry_constraints(cfg):
    ch = cfg.chemistry
    for seed in range(40):
        c = generate_chemistry(cfg, seed)
        comp = c["species_comp"].astype(np.int64)
        sizes = comp.sum(axis=1)
        assert len({tuple(r) for r in comp}) == ch.n_species                 # distinct
        assert ((sizes >= 1) & (sizes <= ch.max_atoms_per_species)).all()    # nonzero, bounded
        atom_e, atom_m = c["atom_e"], c["atom_m"]
        assert ((atom_e >= 1) & (atom_e <= ch.atom_energy_max)).all() and ((atom_m >= 1) & (atom_m <= 10)).all()
        mu = c["species_mu"].astype(np.int64)
        assert mu.min() >= 1
        bond = mu - comp @ atom_e                                            # = drawn bond + common shift >= 0
        assert bond.max() - bond.min() <= 2 * ch.bond_energy_max
        if mu.min() > 1:                                                     # no shift was needed
            assert np.abs(bond).max() <= ch.bond_energy_max
        assert np.array_equal(c["species_mass"], comp @ atom_m)
        assert ((c["species_cond"] >= 0) & (c["species_cond"] <= 4)).all()
        assert set(c["species_mobility"].tolist()) <= {0, 1, 2}
        reac, prod = c["rx_reactants"].astype(np.int64), c["rx_products"].astype(np.int64)
        R = reac.shape[0]
        assert R == min(ch.n_reactions, c["n_candidates"])
        assert np.array_equal(reac @ comp, prod @ comp)                      # atoms conserved exactly
        pairs = {(tuple(reac[r]), tuple(prod[r])) for r in range(R)}
        assert len(pairs) == R                                               # drawn without replacement
        for r in range(R):
            assert not np.array_equal(reac[r], prod[r])
            assert 1 <= reac[r].sum() <= 2 and 1 <= prod[r].sum() <= 2
            assert reac[r].max() <= ch.max_coeff and prod[r].max() <= ch.max_coeff
            k = int(c["rx_catalyst"][r])
            assert k == -1 or (reac[r, k] == 0 and prod[r, k] == 0)
            assert 0 <= c["rx_activation"][r] <= ch.activation_max
        assert np.array_equal(c["rx_delta_e"], reac @ mu - prod @ mu)


def test_candidate_enumeration_is_exactly_the_atom_conserving_set():
    """Brute force over all count vectors (side sizes 1..2, coefficients <= max_coeff): the enumerated candidates are
    every atom-conserving rewrite with reactants != products, each once."""
    for cfg in (WorldConfig(), budget(n_species=8, max_coeff=1), budget(n_atoms=2, max_atoms_per_species=4)):
        for seed in range(15):
            comp = generate_chemistry(cfg, seed)["species_comp"].astype(np.int64)
            K = comp.shape[0]
            sides = [v for v in product(range(cfg.chemistry.max_coeff + 1), repeat=K) if 1 <= sum(v) <= 2]
            brute = {(a, b) for a in sides for b in sides
                     if a != b and np.array_equal(np.array(a) @ comp, np.array(b) @ comp)}
            got = [(tuple(np.bincount(r, minlength=K)), tuple(np.bincount(p, minlength=K)))
                   for r, p in enumerate_candidates(comp, cfg.chemistry.max_coeff)]
            assert len(got) == len(set(got)) and set(got) == brute


def test_composition_universe_and_impossible_budget():
    assert len(all_compositions(3, 3)) == 19                                 # C(6, 3) - 1
    with pytest.raises(ValueError):
        gen.generate(budget(n_atoms=1, max_atoms_per_species=2, n_species=3), 0)


def test_terrain_rock_fraction_and_kinds():
    cfg = WorldConfig()
    for seed in range(5):
        p = gen.generate(cfg, seed)
        t = gen.initial_state(cfg, p, seed)["cell_terrain"]
        n = cfg.height * cfg.width
        assert (t == TERRAIN_ROCK).sum() == int(cfg.rock_fraction * n + 0.5)
        assert set(np.unique(t).tolist()) == {TERRAIN_FLOOR, TERRAIN_ROCK, TERRAIN_SOIL}
        assert np.array_equal(p["terrain_cond"], [8, 1, 12])
        # value noise is spatially coherent: rock cells mostly have a rock neighbour
        rock = t == TERRAIN_ROCK
        nb = np.zeros_like(rock)
        nb[1:] |= rock[:-1]; nb[:-1] |= rock[1:]; nb[:, 1:] |= rock[:, :-1]; nb[:, :-1] |= rock[:, 1:]
        assert (rock & nb).sum() >= 0.7 * rock.sum()


def test_sun_band_is_smooth_with_a_gradient():
    cfg = WorldConfig()
    for seed in range(20):
        sun = gen.generate(cfg, seed)["sun"].astype(np.int64)
        assert (sun > 0).sum() == int(cfg.sun_fraction * cfg.height * cfg.width + 0.5)
        assert sun.min() == 0 and sun.max() == cfg.sun_max
        assert len(np.unique(sun[sun > 0])) == cfg.sun_max                   # every level 1..sun_max occurs
        assert np.abs(np.diff(sun, axis=0)).max() <= 1 and np.abs(np.diff(sun, axis=1)).max() <= 1


def test_sources_and_deposits():
    cfg = WorldConfig()
    lo, hi = cfg.source_period_range
    for seed in range(10):
        p = gen.generate(cfg, seed)
        st = gen.initial_state(cfg, p, seed)
        t = st["cell_terrain"]
        cells = list(zip(p["src_y"].tolist(), p["src_x"].tolist()))
        assert len(cells) == cfg.n_sources == len(set(cells))
        assert all(t[y, x] != TERRAIN_ROCK for y, x in cells)
        assert ((p["src_period"] >= lo) & (p["src_period"] <= hi)).all()
        assert ((p["src_phase"] >= 0) & (p["src_phase"] < p["src_period"])).all()
        assert ((p["src_species"] >= 0) & (p["src_species"] < cfg.chemistry.n_species)).all()
        m = st["cell_matter"]
        dep = m.sum(axis=-1) > 0
        assert dep.sum() == int(cfg.deposit_fraction * (t != TERRAIN_ROCK).sum() + 0.5)
        assert not (dep & (t == TERRAIN_ROCK)).any()
        assert ((m > 0).sum(axis=-1) <= 1).all()                             # one species per deposit
        assert m.max() <= cfg.deposit_max


def test_initial_state_agents_and_fields():
    cfg = WorldConfig(n_agents=16)
    for seed in range(5):
        p = gen.generate(cfg, seed)
        st = gen.initial_state(cfg, p, seed)
        cells = [tuple(c) for c in st["agent_pos"].tolist()]
        assert len(set(cells)) == cfg.n_agents
        mass = st["cell_matter"].astype(np.int64) @ p["species_mass"].astype(np.int64)
        for y, x in cells:
            assert st["cell_terrain"][y, x] != TERRAIN_ROCK and mass[y, x] < cfg.solid_mass
        assert set(st["agent_dir"].tolist()) <= {0, 1, 2, 3}
        assert (st["agent_energy"] == cfg.agent_energy_init).all() and (st["agent_alive"] == 1).all()
        assert not st["agent_carry"].any() and not st["cell_heat"].any()
        assert (st["agent_last_action"] == A_WAIT).all() and (st["agent_last_ok"] == 1).all()
        for k in ("agent_signal", "agent_last_denergy", "agent_age", "ledger_energy_in", "ledger_energy_out",
                  "ledger_atoms_in", "ledger_atoms_out"):
            assert not np.any(st[k]), k
        assert int(st["tick"]) == 0


def test_initial_state_seed_moves_agents_only():
    cfg = WorldConfig(n_agents=8)
    p = gen.generate(cfg, 9)
    a, b = gen.initial_state(cfg, p, 9), gen.initial_state(cfg, p, 10)
    assert np.array_equal(a["cell_terrain"], b["cell_terrain"]) and np.array_equal(a["cell_matter"], b["cell_matter"])
    assert not np.array_equal(a["agent_pos"], b["agent_pos"])


def test_public_params_drop_every_hidden_field():
    p = gen.generate(WorldConfig(), 0)
    pub = gen.public_params(p)
    assert not set(pub) & set(schema.HIDDEN_PARAMS)
    assert set(pub) | (set(schema.HIDDEN_PARAMS) & set(p)) == set(p)


def test_generator_uses_no_global_random_state():
    src = pathlib.Path(gen.__file__).parent
    for f in src.glob("*.py"):
        text = f.read_text()
        assert not re.search(r"np\.random\.\w|default_rng|^import random|^from random", text, re.M), f.name
